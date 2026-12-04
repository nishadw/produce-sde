"""Does the grid filter's learned ripeness track measured flesh firmness on mangoes?
(experiments/2026-12-03_mango-firmness)

Data (both from the University of Alabama lab, one storage room):

* **Spring 2026** (``data/manifests/mango_fruit.csv``, ``mango_photos.csv``): 48 fruit, each photographed once, on the
  day it was cut (days 0-14); ripeness class 1-5 from its firmness (5 = senescent, <= 1 N). A snapshot item: one photo
  at t = 0, its class as a training label (never an input), spoiled-now if senescent, else right-censored at 0.
* **Fall 2026** (``data/manifests/mango_fall_*.csv``): 24 fruit photographed from three views on day 0 and on their
  cut day (photo days 0-8), firmness / Brix / colour measured on a 7 x 7 flesh grid. No labels. A series item: every
  photo at its day (two photos, one if cut on day 0); known unspoiled when cut (all firmness >= 1.8 N), so
  right-censored at the cut day. The filter's marginal likelihood trains on these photo series without labels (the
  dynamics and the photo emission, HMM-style).

Firmness, Brix and colour are never used in training (Spring's classes are derived from firmness, so Spring results
are reported separately from Fall's, which are clean). Six folds over the Spring fruit; every Fall fruit is scored by
every fold's model (trained on Spring only: cross-batch transfer) and averaged. For every held-out fruit the
posterior mean ripeness ``E[r | photos]`` at its cut day, from

* ``series``: every photo up to the cut (Fall only), with real time gaps;
* ``photo``: the cut-day photo alone (no time).

compared with firmness (Spearman), against the age control (days since the first photo, Fall). Within one cut day
(Fall day 8, 12 fruit) age is constant, so only the photo can rank the fruit.

python scripts/run/mango_firmness.py --seed 1 --out outputs/2026-12-03_mango-firmness
python scripts/run/mango_firmness.py --summarize --out outputs/2026-12-03_mango-firmness
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ripen.data.collate import collate, dataset_info
from ripen.data.features import load_feature_cache
from ripen.data.schema import SPOILED_STAGE, Item, Visit
from ripen.models import build_model
from ripen.train import TrainConfig, train

MAN = Path("data/manifests")
TEMP_C = 25.0  # one storage room for both batches; the clock is irrelevant here
MODEL = {"name": "grid_filter", "horizon": 20, "use_images": True, "use_stages": False, "aux_stage_weight": 1.0,
         "clock": "arrhenius", "clock_kwargs": {"ea_j_mol": 50000.0, "rate_ref": 0.3, "t_ref_c": 25.0}}  # fmt: skip


def spring_items() -> list[Item]:
    fr = pd.read_csv(MAN / "mango_fruit.csv")
    ph = pd.read_csv(MAN / "mango_photos.csv")
    feats = load_feature_cache("data/features/mango_resnet18.npz")
    out = []
    for r in fr.itertuples(index=False):
        names = [Path(p).name for p in ph[ph.fruit == r.fruit].path]
        vecs = [feats[n] for n in names if n in feats]
        if not vecs:
            continue
        stage = int(r.stage)
        lo, hi = (0.0, 0.0) if stage >= SPOILED_STAGE else (0.0, math.inf)
        v = Visit(0.0, stage, features=np.stack(vecs).astype(np.float32))
        meta = {"batch": "spring", "fruit": int(r.fruit), "cut_day": float(r.cut_day), "firmness": float(r.firmness_n),
                "brix": float(r.brix), "hue": float(r.hue)}  # fmt: skip
        out.append(Item(f"spring{int(r.fruit):02d}", "mango", "room", TEMP_C, [v], lo, hi, meta=meta))
    return out


def fall_items() -> list[Item]:
    fr = pd.read_csv(MAN / "mango_fall_fruit.csv")
    ph = pd.read_csv(MAN / "mango_fall_photos.csv")
    feats = load_feature_cache("data/features/mango_fall_resnet18.npz")
    out = []
    for r in fr.itertuples(index=False):
        p = ph[(ph.fruit == r.fruit) & (ph.day <= r.cut_day)]
        visits = []
        for day, g in p.groupby("day"):
            vecs = [feats[Path(x).name] for x in g.path if Path(x).name in feats]
            if vecs:
                visits.append(Visit(float(day), None, features=np.stack(vecs).astype(np.float32)))
        if not visits:
            continue
        meta = {"batch": "fall", "fruit": int(r.fruit), "cut_day": float(r.cut_day), "firmness": float(r.firmness),
                "brix": float(r.brix), "a": float(r.a)}  # fmt: skip
        out.append(Item(f"fall{int(r.fruit):02d}", "mango", "room", TEMP_C, visits, float(r.cut_day), math.inf,
                        meta=meta))  # fmt: skip
    return out


def folds(items: list[Item], k: int = 6, seed: int = 0) -> list[int]:
    """Fold index per item, by fruit, stratified by batch."""
    rng = np.random.default_rng(seed)
    f = np.zeros(len(items), int)
    for batch in ("spring", "fall"):
        idx = [i for i, it in enumerate(items) if it.meta["batch"] == batch]
        idx = list(rng.permutation(idx))
        for j, i in enumerate(idx):
            f[i] = j % k
    return list(f)


def posterior_mean_r(model, items: list[Item], info) -> np.ndarray:
    """``E[r | visible photos]`` at each item's last photo, speed integrated out; no labels, no censoring."""
    r_grid, pows, _, _ = model.operators()
    ops = (r_grid, pows, model.stage_emission(r_grid))
    b = collate(items, info, n_obs="all")
    kappa = model.rate(b)
    far = jnp.full_like(kappa, 1e6)
    logz, live = model._filter_nodes(ops, kappa, jnp.zeros_like(b.stage), b, far, far, jnp.ones_like(kappa, bool))
    _, logw = model.frailty_nodes()
    post = jax.nn.softmax(logz + logw[:, None], axis=0)  # [J, B]
    return np.asarray(jnp.einsum("jb,jbn,n->b", post, live, r_grid))


def last_photo_only(it: Item) -> Item:
    v = it.visits[-1]
    return Item(it.item_id, it.produce, it.storage, it.temp_c, [Visit(0.0, None, features=v.features)], 0.0, math.inf,
                meta=it.meta)  # fmt: skip


def pca_items(items: list[Item], fit_on: list[Item], k: int) -> list[Item]:
    """Every photo's features projected on the top ``k`` principal components of the ``fit_on`` photos (standardised).
    The 512-d ResNet input with ~60 training fruit lets the photo emission overfit (a ridge on the same features
    transfers from Spring to Fall, the unreduced filter does not); this is the reduction the mango loader uses."""
    x = np.concatenate([v.features for it in fit_on for v in it.visits])
    mu, sd = x.mean(0), x.std(0) + 1e-6
    _, _, vt = np.linalg.svd((x - mu) / sd, full_matrices=False)
    comp = vt[:k]
    z_sd = (((x - mu) / sd) @ comp.T).std(0) + 1e-6

    def proj(f):
        return ((((f - mu) / sd) @ comp.T) / z_sd).astype(np.float32)

    return [replace(it, visits=[replace(v, features=proj(v.features)) for v in it.visits]) for it in items]


def run_seed(seed: int, out: Path, epochs: int = 150, pca: int = 8, train_fall: bool = False) -> None:
    """Folds over the Spring fruit. Each fold's model scores its held-out Spring fruit and, unless ``train_fall``,
    every Fall fruit (never trained on: cross-batch transfer); Fall ripeness is averaged over the folds' models.
    With ``train_fall`` the Fall fruit join the folds as unlabelled training series (the first design; it inverts
    the ripeness scale on Fall, see plan.md)."""
    spring, fall = spring_items(), fall_items()
    raw = spring + fall if train_fall else spring
    fold = folds(raw)
    rows, fall_r = [], []
    for k in sorted(set(fold)):
        fit_on = [it for it, f in zip(raw, fold, strict=True) if f != k]  # PCA on the training folds' photos only
        items = (
            pca_items(raw + ([] if train_fall else fall), fit_on, pca) if pca else raw + ([] if train_fall else fall)
        )
        info = dataset_info(items)
        test = [it for it, f in zip(items[: len(raw)], fold, strict=True) if f == k]
        rest = [it for it, f in zip(items[: len(raw)], fold, strict=True) if f != k]
        rng = np.random.default_rng(100 + k)
        val_ids = set(rng.choice([it.item_id for it in rest], size=max(4, len(rest) // 10), replace=False))
        tr = [it for it in rest if it.item_id not in val_ids]
        va = [it for it in rest if it.item_id in val_ids]
        key = jax.random.PRNGKey(seed * 100 + k)
        model = build_model(dict(MODEL), info, key)
        tc = TrainConfig(epochs=epochs, batch_size=8, lr=1e-2, patience=40, n_obs_mode="random", seed=seed)
        model, _ = train(model, tr, va, info, tc, jax.random.fold_in(key, 1), log=lambda *_: None)
        if not train_fall:  # every Fall fruit, by this fold's model
            ft = items[len(raw) :]
            fall_r.append(
                (posterior_mean_r(model, ft, info), posterior_mean_r(model, [last_photo_only(it) for it in ft], info))
            )
        r_series = posterior_mean_r(model, test, info)
        r_photo = posterior_mean_r(model, [last_photo_only(it) for it in test], info)
        for it, rs, rp in zip(test, r_series, r_photo, strict=True):
            rows.append({**it.meta, "fold": k, "n_photos": len(it.visits), "r_series": float(rs), "r_photo": float(rp)})
        print(f"seed {seed} fold {k}: {len(tr)}/{len(va)}/{len(test)} fruit", flush=True)
    if not train_fall:
        rs, rp = np.mean([a for a, _ in fall_r], 0), np.mean([b for _, b in fall_r], 0)
        for it, a, b in zip(fall, rs, rp, strict=True):
            rows.append({**it.meta, "fold": -1, "n_photos": len(it.visits), "r_series": float(a), "r_photo": float(b)})
    d = out / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "heldout.csv", index=False)


def rho(x, y) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[ok], y[ok]).statistic) if ok.sum() >= 4 else float("nan")


def summarize(out: Path) -> None:
    res: dict = {}
    for f in sorted(out.glob("seed*/heldout.csv")):
        df = pd.read_csv(f)
        fall, spring = df[df.batch == "fall"], df[df.batch == "spring"]
        day8 = fall[fall.cut_day == fall.cut_day.max()]
        vals = {
            "fall: firmness ~ ripeness (photo series)": rho(fall.r_series.values, fall.firmness.values),
            "fall: firmness ~ ripeness (cut-day photo)": rho(fall.r_photo.values, fall.firmness.values),
            "fall: firmness ~ age (days since first photo)": rho(fall.cut_day.values, fall.firmness.values),
            "fall, same day: firmness ~ ripeness (series)": rho(day8.r_series.values, day8.firmness.values),
            "fall, same day: firmness ~ ripeness (photo)": rho(day8.r_photo.values, day8.firmness.values),
            "fall: Brix ~ ripeness (series)": rho(fall.r_series.values, fall.brix.values),
            "fall: flesh a* ~ ripeness (series)": rho(fall.r_series.values, fall.a.values),
            "spring: firmness ~ ripeness (photo)": rho(spring.r_photo.values, spring.firmness.values),
            "spring: firmness ~ age (cut day)": rho(spring.cut_day.values, spring.firmness.values),
        }
        for k, v in vals.items():
            res.setdefault(k, []).append(v)
    lines = ["# Mango: learned ripeness vs measured flesh", "",
             "Spearman correlation on held-out fruit (6 folds by fruit), mean ± sd over seeds. Ripeness rises as the "
             "fruit ripens and firmness falls, so a model that tracks firmness has a strongly negative correlation. "
             "Firmness, Brix and colour were never used in training; Spring's classes are derived from firmness, Fall "
             "had no labels.", "", "| Comparison | Spearman ρ | seeds |", "|---|---|---|"]  # fmt: skip
    for k, v in res.items():
        a = np.array(v, float)
        lines.append(f"| {k} | {np.nanmean(a):+.2f} ± {np.nanstd(a):.2f} | {np.isfinite(a).sum()} |")
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "tables" / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "tables" / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/2026-12-03_mango-firmness"))
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--pca", type=int, default=8, help="principal components of the photo features (0: raw 512-d)")
    ap.add_argument("--train-fall", action="store_true", help="Fall fruit as unlabelled training series (first design)")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.out)
    else:
        run_seed(a.seed, a.out, a.epochs, a.pca, a.train_fall)


if __name__ == "__main__":
    main()
