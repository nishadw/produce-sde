"""Tables and paired bootstrap tests for any study whose runs follow one of the two output layouts.

* ``seed_first``: ``<root>/seed<s>/<run>/`` (train.py studies)
* ``run_first``: ``<root>/<run>/seed<s>/`` (one_photo.py studies)

Runs are named ``<variant>__<split>``. Writes ``summary.md`` (mean ± std over seeds per split, every metric), and
``significance.md`` (paired fruit bootstrap for each ``--pair A:B`` on each split), and ``summary.json`` with the
seed means into ``--out``.

python scripts/analysis/study_summary.py --root outputs/2026-12-03_grid-filter --layout seed_first \
    --variants gf_base="grid filter" transformer=transformer --splits E1 T10 T20 Tamb \
    --pair gf_base:transformer --recal-splits E1 --out outputs/2026-12-03_grid-filter/tables
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_bootstrap import compare  # noqa: E402

COLS = [("crps", "CRPS"), ("nll", "log score"), ("mae", "MAE (d)"), ("coverage80", "80% cov."),
        ("width80", "80% width"), ("cindex", "C-index")]  # fmt: skip


def run_dirs(root: Path, run: str, layout: str) -> list[Path]:
    pat = f"seed*/{run}" if layout == "seed_first" else f"{run}/seed*"
    return sorted(d for d in root.glob(pat) if (d / "metrics_test.json").exists())


def seeds(root: Path, run: str, layout: str, recal: bool) -> list[dict]:
    name = "metrics_test_recal.json" if recal else "metrics_test.json"
    out = []
    for d in run_dirs(root, run, layout):
        f = d / name
        if f.exists():
            out.append(json.loads(f.read_text())["overall"])
    return out


def cell(vals: list[float]) -> str:
    v = np.array([x for x in vals if x == x], float)
    if len(v) == 0:
        return "—"
    return f"{v.mean():.3f}" if len(v) == 1 else f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


def as_seed_first(root: Path, runs: list[str], layout: str) -> tuple[Path, Path | None]:
    """paired_bootstrap expects ``<root>/seed<s>/<run>``; mirror a run-first layout with symlinks."""
    if layout == "seed_first":
        return root, None
    tmp = Path(tempfile.mkdtemp(prefix="study_summary_"))
    for run in runs:
        for d in run_dirs(root, run, layout):
            (tmp / d.name).mkdir(exist_ok=True)
            (tmp / d.name / run).symlink_to(d.resolve())
    return tmp, tmp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--layout", choices=["seed_first", "run_first"], default="seed_first")
    ap.add_argument("--variants", nargs="+", required=True, help="name=label, in table order")
    ap.add_argument("--splits", nargs="+", default=["E1", "T10", "T20", "Tamb"])
    ap.add_argument("--pair", nargs="*", default=[], help="A:B variant pairs for the paired bootstrap")
    ap.add_argument("--recal-splits", nargs="*", default=["E1"], help="splits also tabled after recalibration")
    ap.add_argument("--title", default="Results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    variants = [v.split("=", 1) if "=" in v else (v, v) for v in a.variants]
    lines = [f"# {a.title} (`{root}`)", "", "Mean ± sample std over seeds; every test prediction instance.", ""]
    means: dict = {}
    for s in a.splits:
        for recal in (False, True) if s in a.recal_splits else (False,):
            lines += [f"## {s}" + (" (recalibrated on validation)" if recal else ""), ""]
            lines += ["| Model | n | " + " | ".join(c for _, c in COLS) + " |", "|" + "---|" * (len(COLS) + 2)]
            for v, label in variants:
                ms = seeds(root, f"{v}__{s}", a.layout, recal)
                row = " | ".join(cell([m[k] for m in ms]) for k, _ in COLS)
                lines.append(f"| {label} | {len(ms)} | {row} |")
                means[f"{v}__{s}" + ("__recal" if recal else "")] = {
                    k: (float(np.mean([m[k] for m in ms])) if ms else None) for k, _ in COLS
                } | {"n_seeds": len(ms)}
            lines.append("")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(means, indent=2) + "\n")

    runs = [f"{v}__{s}" for v, _ in variants for s in a.splits]
    broot, tmp = as_seed_first(root, runs, a.layout)
    sig = ["# Paired fruit bootstrap (A − B; negative favours A; ✱ = 95 % interval excludes 0)", "",
           "Per instance CRPS and |median − truth| averaged over seeds; fruit resampled 5,000 times. Splits in "
           f"{a.recal_splits} use recalibrated forecasts.", "",
           "| Split | A | B | Δ CRPS [95 % CI] | Δ MAE (d) [95 % CI] | fruit |",
           "|---|---|---|---|---|---|"]  # fmt: skip
    res = {}
    try:
        for s in a.splits:
            for p in a.pair:
                x, y = p.split(":")
                try:
                    r = compare(broot, f"{x}__{s}", broot, f"{y}__{s}", s in a.recal_splits)
                except (FileNotFoundError, ValueError):
                    r = None
                res[f"{s}|{x}|{y}"] = r

                def f(k, r=r):
                    if r is None:
                        return "—"
                    m, lo, hi, _ = r[k]
                    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" ✱" if lo > 0 or hi < 0 else "")

                sig.append(f"| {s} | {x} | {y} | {f('crps')} | {f('mae')} | {r['n_fruit'] if r else '—'} |")
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    (out / "significance.md").write_text("\n".join(sig) + "\n")
    (out / "significance.json").write_text(json.dumps(res, indent=2) + "\n")
    print((out / "summary.md").read_text())
    print((out / "significance.md").read_text())


if __name__ == "__main__":
    main()
