"""Can a model tell apart fruit of the same age? C-index within (storage group, days since first photo).

Fruit photographed for the same number of days at the same temperature differ only in their own speed and state, so a
forecast that ranks them by when they actually spoil must read that from the photos. Pairs are formed only within a
(group, day) cell; concordance is pooled over cells (higher = better, 0.5 = chance). Score: earlier median spoilage
forecast = earlier event.

python scripts/analysis/same_age_cindex.py --root outputs/2026-12-06_rate-features --runs gf_resnet__E1 gf_pair__E1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ripen.eval.metrics import quantile_from_cdf


def same_age_c(F: np.ndarray, hi: np.ndarray, group: np.ndarray, t_now: np.ndarray) -> tuple[float, int]:
    unc = np.isfinite(hi)
    med = quantile_from_cdf(F, 0.5)
    conc, comp = 0.0, 0
    for g in np.unique(group):
        for d in np.unique(np.round(t_now)):
            m = unc & (group == g) & (np.round(t_now) == d)
            s, t = -med[m], hi[m]  # higher score = earlier spoilage
            for i in range(len(t)):
                later = t > t[i]
                comp += int(later.sum())
                conc += float(np.sum(s[i] > s[later]) + 0.5 * np.sum(s[i] == s[later]))
    return (conc / comp if comp else float("nan")), comp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {}
    for run in a.runs:
        cs = []
        for p in sorted(Path(a.root).glob(f"seed*/{run}/predictions_test.npz")):
            with np.load(p) as z:
                cs.append(same_age_c(z["F"], z["hi"], z["group"], z["t_now"])[0])
        res[run] = {"same_age_cindex": float(np.mean(cs)) if cs else None, "sd": float(np.std(cs)) if cs else None,
                    "seeds": len(cs)}  # fmt: skip
        print(f"{run}: {res[run]}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
