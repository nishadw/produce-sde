"""Do the mango photos carry a firmness signal at all? A model-free check for experiments/2026-12-03_mango-firmness.

Ridge regression of log firmness on the cut-day photo's ResNet-18 features (mean over views): leave-one-out within the
Fall batch, within the 12 Fall fruit cut on the same day (age constant), within Spring, and trained on Spring then
applied to Fall. Spearman ρ of prediction with truth (positive = the photo ranks fruit by firmness).

python scripts/analysis/mango_ridge.py --out outputs/2026-12-03_mango-firmness/tables
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

MAN, FEAT = Path("data/manifests"), Path("data/features")


def feat(paths, cache) -> np.ndarray:
    return np.mean([cache[Path(p).name] for p in paths if Path(p).name in cache], 0)


def ridge(x: np.ndarray, y: np.ndarray, lam: float):
    mu, sd = x.mean(0), x.std(0) + 1e-6
    z, ym = (x - mu) / sd, y.mean()
    w = np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ (y - ym))
    return lambda xn: ((xn - mu) / sd) @ w + ym


def loo(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    return np.array([ridge(np.delete(x, i, 0), np.delete(y, i), lam)(x[i : i + 1])[0] for i in range(len(y))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ff, fp = pd.read_csv(MAN / "mango_fall_fruit.csv"), pd.read_csv(MAN / "mango_fall_photos.csv")
    sf, sp = pd.read_csv(MAN / "mango_fruit.csv"), pd.read_csv(MAN / "mango_photos.csv")
    fc, sc = dict(np.load(FEAT / "mango_fall_resnet18.npz")), dict(np.load(FEAT / "mango_resnet18.npz"))
    xf = np.stack(
        [feat(fp[(fp.fruit == f) & (fp.day == d)].path, fc) for f, d in zip(ff.fruit, ff.cut_day, strict=True)]
    )
    xs = np.stack([feat(sp[sp.fruit == f].path, sc) for f in sf.fruit])
    yf, ys = np.log(ff.firmness.to_numpy()), np.log(sf.firmness_n.to_numpy())
    same = ff.cut_day.to_numpy() == ff.cut_day.max()
    res = {}
    for lam in (10.0, 100.0, 1000.0):
        res[f"lambda={lam:g}"] = {
            "fall, leave-one-out": float(spearmanr(loo(xf, yf, lam), yf).statistic),
            "fall, same cut day, leave-one-out": float(spearmanr(loo(xf[same], yf[same], lam), yf[same]).statistic),
            "spring, leave-one-out": float(spearmanr(loo(xs, ys, lam), ys).statistic),
            "spring -> fall": float(spearmanr(ridge(xs, ys, lam)(xf), yf).statistic),
        }
    lines = ["# Mango photos vs firmness: ridge check", "", "Spearman ρ of predicted with measured log firmness "
             "(positive = the photo ranks fruit by firmness).", "",
             "| Ridge λ | " + " | ".join(next(iter(res.values()))) + " |", "|---|" + "---|" * 4]  # fmt: skip
    for k, v in res.items():
        lines.append(f"| {k.split('=')[1]} | " + " | ".join(f"{x:+.2f}" for x in v.values()) + " |")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ridge.md").write_text("\n".join(lines) + "\n")
    (out / "ridge.json").write_text(json.dumps(res, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
