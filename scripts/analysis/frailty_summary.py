"""Tables and verdict for experiments/2026-11-30_frailty-clock (see its plan.md).

Reads ``<root>/seed*/<variant>__<split>/`` (``metrics_test.json``, ``metrics_test_recal.json``, predictions), writes
``summary.md`` (mean ± std over seeds per split, raw and recalibrated), ``significance.md`` (paired fruit bootstrap)
and ``verdict.json`` into ``--out``.

python scripts/analysis/frailty_summary.py --root outputs/2026-11-30_frailty-clock \
    --out experiments/2026-11-30_frailty-clock/tables
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_bootstrap import compare  # noqa: E402

SPLITS = ["E1", "T10", "T20", "Tamb"]
SPLIT_NAME = {"E1": "in-distribution", "T10": "held-out T10 (cold)", "T20": "held-out T20", "Tamb": "held-out ambient"}
VARIANTS = [
    ("transformer", "transformer"),
    ("wiener", "Wiener process (reads stage labels)"),
    ("sde_base", "latent SDE, select on loss"),
    ("sde_crps", "+ select on val CRPS"),
    ("sde_frailty", "+ per-fruit clock"),
    ("sde_bayes", "+ Bayesian clock"),
    ("sde_full", "+ transformer encoder"),
]
COLS = [("crps", "CRPS"), ("mae", "MAE (d)"), ("coverage80", "80% cov."), ("width80", "80% width"),
        ("cindex", "C-index"), ("ece", "ECE")]  # fmt: skip
FRAILTY_VARIANTS = ["sde_frailty", "sde_bayes", "sde_full"]
ABLATION = [
    ("sde_crps", "sde_base"),
    ("sde_frailty", "sde_crps"),
    ("sde_bayes", "sde_frailty"),
    ("sde_full", "sde_bayes"),
]
T10_MAE, T10_COV = 3.0, 0.6  # success criterion 2 (plan.md)


def seeds_of(root: Path, run: str, recal: bool) -> list[dict]:
    name = "metrics_test_recal.json" if recal else "metrics_test.json"
    return [json.loads(p.read_text())["overall"] for p in sorted(root.glob(f"seed*/{run}/{name}"))]


def cell(vals: list[float]) -> str:
    v = np.array([x for x in vals if x == x], float)
    if len(v) == 0:
        return "—"
    return f"{v.mean():.3f}" if len(v) == 1 else f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


def table(root: Path, split: str, recal: bool) -> list[str]:
    head = "| Model | n seeds | " + " | ".join(c for _, c in COLS) + " |"
    lines = [head, "|" + "---|" * (len(COLS) + 2)]
    for v, label in VARIANTS:
        ms = seeds_of(root, f"{v}__{split}", recal)
        lines.append(f"| {label} | {len(ms)} | " + " | ".join(cell([m[k] for m in ms]) for k, _ in COLS) + " |")
    return lines


def mean_of(root: Path, run: str, key: str, recal: bool) -> float:
    ms = seeds_of(root, run, recal)
    return float(np.mean([m[key] for m in ms])) if ms else float("nan")


def fmt(r: dict | None, k: str) -> str:
    if r is None:
        return "—"
    m, lo, hi, _ = r[k]
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" ✱" if lo > 0 or hi < 0 else "")


def safe_compare(root: Path, a: str, b: str, recal: bool) -> dict | None:
    try:
        return compare(root, a, root, b, recal)
    except (FileNotFoundError, ValueError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/2026-11-30_frailty-clock")
    ap.add_argument("--out", default="experiments/2026-11-30_frailty-clock/tables")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    lines = [f"# Frailty clock: results (`{root}`)", "",
             "Mean ± sample std over seeds; every unspoiled prefix of every test fruit. In-distribution numbers are "
             "also given after post-hoc PIT recalibration (fit on validation); under transfer recalibration is fit "
             "on the training temperatures, so the raw numbers are the ones that count there. No model reads stage "
             "labels at test time except the Wiener process, whose only input is the stage history.", ""]  # fmt: skip
    for s in SPLITS:
        lines += [f"## {SPLIT_NAME[s]}", "", *table(root, s, recal=False), ""]
        if s == "E1":
            lines += ["Recalibrated:", "", *table(root, s, recal=True), ""]
    (out / "summary.md").write_text("\n".join(lines) + "\n")

    sig = ["# Paired fruit bootstrap (A − B; negative favours A; ✱ = 95 % interval excludes 0)", "",
           "Per prediction instance CRPS and |median − truth| are averaged over seeds, then fruit are resampled "
           "5,000 times. In-distribution rows are recalibrated; held-out rows are raw.", "",
           "| Split | A | B | Δ CRPS [95 % CI] | Δ MAE (d) [95 % CI] | fruit |",
           "|---|---|---|---|---|---|"]  # fmt: skip
    pairs = []
    for s in SPLITS:
        for v in ["sde_base", *FRAILTY_VARIANTS]:
            pairs += [(s, v, "transformer"), (s, v, "wiener")]
        pairs += [(s, x, y) for x, y in ABLATION]
    results = {}
    for s, x, y in pairs:
        r = safe_compare(root, f"{x}__{s}", f"{y}__{s}", recal=(s == "E1"))
        results[(s, x, y)] = r
        n = r["n_fruit"] if r else "—"
        sig.append(f"| {s} | {x} | {y} | {fmt(r, 'crps')} | {fmt(r, 'mae')} | {n} |")
    (out / "significance.md").write_text("\n".join(sig) + "\n")

    verdict = {}
    for v in FRAILTY_VARIANTS:
        r = results.get(("E1", v, "transformer"))
        c1 = None if r is None else bool(r["crps"][1] <= 0.0)  # CI lower end <= 0: not significantly worse
        mae, cov = mean_of(root, f"{v}__T10", "mae", False), mean_of(root, f"{v}__T10", "coverage80", False)
        c2 = None if mae != mae else bool(mae <= T10_MAE and cov >= T10_COV)
        verdict[v] = {"c1_not_worse_than_transformer_in_dist": c1,
                      "delta_crps_vs_transformer": None if r is None else r["crps"][:3],
                      "c2_t10": c2, "t10_mae": mae, "t10_cov80": cov}  # fmt: skip
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print((out / "summary.md").read_text())
    print((out / "significance.md").read_text())
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
