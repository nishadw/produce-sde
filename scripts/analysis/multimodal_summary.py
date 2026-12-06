"""Tables for experiments/2026-12-05_multimodal-filter: <root>/seed*/<run>/metrics.json -> <out>/summary.md.

Scored exactly as the 2026-11-06 mango study (``ripen.eval.mango``, cut-day population Brier, lower is better); the
paired fruit bootstrap is that study's (``mango_summary.bootstrap``): negative = the first run is better.

python scripts/analysis/multimodal_summary.py --root outputs/2026-12-05_multimodal-filter --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mango_summary as ms  # noqa: E402

GF = "grid_filter_both_{}_hist"
RUNS = [
    ("age_clock", "known age + batch curve (reference)"),
    ("rgb_clock", "photo → age → batch curve"),
    ("both_clock", "photo + microwave → age → batch curve"),
    (GF.format("photo_only") + "_trmw0", "grid filter, photo only (train and test)"),
    (GF.format("mm_photo") + "_temw0_firm", "grid filter, trained multimodal, tested photo only"),
    (GF.format("mm_full") + "_firm", "grid filter, multimodal (photo + microwave series)"),
    (GF.format("mm_no_firm"), "grid filter, multimodal, no firmness in training"),
    ("transformer_rgb", "transformer, photo only (2026-11-06)"),
    ("transformer_samd", "transformer, SAMD-distilled photo student (2026-11-06)"),
    ("transformer_both", "transformer, photo + microwave (2026-11-06)"),
]
SNAP = "grid_filter_both_{}"
FOLLOWUP_RUNS = [  # experiments/2026-12-06_mango-followups
    ("age_clock", "known age + batch curve (reference; knows age)"),
    ("rgb_clock", "photo → age → batch curve (reference; age hidden)"),
    (GF.format("photo_only") + "_trmw0", "with age: photo only"),
    (GF.format("photo_firm") + "_trmw0_firm", "with age: trained photo + firmness, tested photo"),
    (GF.format("mm_photo") + "_temw0_firm", "with age: trained photo + microwave + firmness, tested photo"),
    (SNAP.format("photo_only") + "_trmw0", "age hidden: photo only"),
    (SNAP.format("photo_firm") + "_trmw0_firm", "age hidden: trained photo + firmness, tested photo"),
    (SNAP.format("mm_photo") + "_temw0_firm", "age hidden: trained photo + microwave + firmness, tested photo"),
    ("transformer_rgb", "age hidden: transformer, photo only (2026-11-06)"),
    ("transformer_samd", "age hidden: transformer, SAMD student (2026-11-06)"),
]
FOLLOWUP_PAIRS = [
    (GF.format("photo_firm") + "_trmw0_firm", GF.format("photo_only") + "_trmw0"),
    (GF.format("mm_photo") + "_temw0_firm", GF.format("photo_firm") + "_trmw0_firm"),
    (SNAP.format("photo_firm") + "_trmw0_firm", SNAP.format("photo_only") + "_trmw0"),
    (SNAP.format("mm_photo") + "_temw0_firm", SNAP.format("photo_only") + "_trmw0"),
    (SNAP.format("mm_photo") + "_temw0_firm", "rgb_clock"),
    (SNAP.format("mm_photo") + "_temw0_firm", "transformer_samd"),
]
PAIRS = [
    (GF.format("mm_photo") + "_temw0_firm", GF.format("photo_only") + "_trmw0"),
    (GF.format("mm_full") + "_firm", "age_clock"),
    (GF.format("mm_full") + "_firm", GF.format("mm_no_firm")),
    (GF.format("mm_photo") + "_temw0_firm", "transformer_samd"),
    (GF.format("mm_full") + "_firm", "transformer_both"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", choices=["main", "followups"], default="main")
    a = ap.parse_args()
    runs_spec, pairs_spec = (RUNS, PAIRS) if a.set == "main" else (FOLLOWUP_RUNS, FOLLOWUP_PAIRS)
    ms.ROOT = Path(a.root)
    runs = ms.load()
    lines = ["# Multimodal filter: mango results", "", "Cut-day scores, mean ± sd over seeds (6 folds by fruit). "
             "Population Brier: lower is better. Firmness ρ: Spearman of the forecast's expected days left with "
             "measured firmness (positive = firmer fruit forecast to last longer). Within-day ρ: the same among fruit "
             "cut on the same day.", "",
             "| Model | seeds | population Brier | firmness ρ | within-day ρ |", "|---|---|---|---|---|"]  # fmt: skip
    table = {}
    for run, label in runs_spec:
        m = [r["cutday"] for r in runs.get(run, [])]
        vals = {k: [x[k] for x in m] for k in ("pop_brier", "spearman_firmness", "spearman_within_day")}
        table[run] = {k: (float(np.mean(v)) if v else None) for k, v in vals.items()} | {"seeds": len(m)}
        rho_f = ms.ms(vals["spearman_firmness"], "{:+.2f}")
        rho_d = ms.ms(vals["spearman_within_day"], "{:+.2f}")
        lines.append(f"| {label} | {len(m)} | {ms.ms(vals['pop_brier'])} | {rho_f} | {rho_d} |")
    lines += ["", "## Paired fruit bootstrap (population Brier, A − B)", "", "| A | B | Δ [95 % CI] |", "|---|---|---|"]
    for x, y in pairs_spec:
        try:
            lines.append(f"| {x} | {y} | {ms.bootstrap(x, y)} |")
        except (KeyError, ValueError, FileNotFoundError, IndexError):
            lines.append(f"| {x} | {y} | — |")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(table, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
