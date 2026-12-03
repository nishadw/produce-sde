"""Table for experiments/2026-12-03_temperature-inference: mean over seeds of every ``temperature.json``.

python scripts/analysis/temperature_summary.py --root outputs/2026-12-03_temperature-inference --out <dir>
Reads ``<root>/<variant>__<split>/seed<s>/temperature.json``; writes ``summary.md`` and ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    acc: dict = defaultdict(list)
    for f in sorted(root.glob("*/seed*/temperature.json")):
        run = f.parent.parent.name
        for key, r in json.loads(f.read_text())["results"].items():
            acc[(run, key)].append(r)
    lines = ["# Temperature from two photos", "",
             "Mean over seeds. T error = |E[T] − true T| in °C; cold call = P(T < 15 °C) > 0.5 matches the truth. "
             "CRPS of days left after the second photo, forecast with the true T, the inferred T (posterior mixture) "
             "and a fixed 20 °C.", "",
             "| Run | start | gap (d) | n | T error | cold call | true-T CRPS | inferred-T CRPS | 20 °C CRPS | "
             "inferred-T cov. | T̂ by true T |", "|" + "---|" * 11]  # fmt: skip
    summary = {}
    for (run, key), rs in sorted(acc.items(), key=lambda kv: (kv[0][0], kv[1][0]["start"], kv[1][0]["gap"])):

        def m(path, rs=rs):
            vals = [r[path[0]][path[1]] if len(path) == 2 else r[path[0]] for r in rs]
            return float(np.mean(vals))

        by_t = defaultdict(list)
        for r in rs:
            for t, v in r["t_hat_by_true"].items():
                by_t[t].append(v)
        t_hat = ", ".join(f"{t}→{np.mean(v):.1f}" for t, v in sorted(by_t.items(), key=lambda kv: float(kv[0])))
        row = {"start": rs[0]["start"], "gap": rs[0]["gap"], "n": rs[0]["n"], "seeds": len(rs),
               "t_abs_err": m(("t_abs_err",)), "cold_acc": m(("cold_acc",)),
               "crps_true": m(("true_T", "crps")), "crps_inferred": m(("inferred_T", "crps")),
               "crps_default": m(("default_20C", "crps")), "cov_inferred": m(("inferred_T", "coverage80"))}  # fmt: skip
        summary[f"{run}|{key}"] = row
        lines.append(f"| {run} | {row['start']:g} | {row['gap']:g} | {row['n']} | {row['t_abs_err']:.1f} | "
                     f"{row['cold_acc']:.2f} | {row['crps_true']:.2f} | {row['crps_inferred']:.2f} | "
                     f"{row['crps_default']:.2f} | {row['cov_inferred']:.2f} | {t_hat} |")  # fmt: skip
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
