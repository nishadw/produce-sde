"""Infer a fruit's storage temperature from two photos (experiments/2026-12-03_temperature-inference).

For a trained grid-filter run (``model.eqx`` + ``config.yaml``), every test fruit, start day ``s`` and gap ``g``: keep
only the photos taken on days ``s`` and ``s + g`` (time re-zeroed at ``s``), and compute the photo evidence
``log p(photos | kappa(T))`` on a temperature grid with the fruit's speed integrated out (``GridFilter.log_evidence``).
The clock is the Arrhenius curve with no storage-group offset, so the group cannot leak in. With a flat prior on the
grid the posterior over T is a softmax of the evidence. Reported per (s, g):

* temperature error ``|E[T] - T_true|`` and the cold call ``P(T < 15 C) > 0.5`` against ``T_true < 15 C``;
* the forecast of days left after the second photo under the true T, the posterior over T (a mixture of forecasts)
  and the app's default of 20 C: CRPS, MAE, 80 % coverage.

python scripts/run/infer_temperature.py outputs/2026-12-03_grid-filter/seed1/gf_full__E1 --out outputs/.../temp
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from omegaconf import DictConfig, OmegaConf

from ripen.data.collate import DatasetInfo, collate
from ripen.data.schema import Item
from ripen.eval.metrics import compute_metrics
from ripen.models import build_model
from ripen.models.clock import R_GAS
from ripen.pipeline import load_items, run_feature_transform, select, splits_for
from ripen.train import load_model

COLD_C = 15.0


def curve_rate(model, temp_k: Array) -> Array:
    """Clock rate at ``temp_k`` from the Arrhenius curve alone (posterior mean, no group offset)."""
    c = model.clock
    if hasattr(c, "dcp_mean"):
        return c._kappa(c.ea_log_mean, c.dcp_mean, jnp.zeros(()), temp_k)
    if hasattr(c, "ea_log_mean"):
        return c._kappa(c.ea_log_mean, jnp.zeros(()), temp_k)
    if hasattr(c, "t_min_mean"):
        return c._kappa(c.t_min_mean, temp_k)
    log_rate_ref = c.log_rate_ref
    return jnp.exp(log_rate_ref) * jnp.exp(-jnp.exp(c.log_ea) / R_GAS * (1.0 / temp_k - 1.0 / c.t_ref_k))


def two_photo(it: Item, s: float, g: float) -> Item | None:
    """The fruit seen only on days ``s`` and ``s + g`` (both unspoiled), time re-zeroed at ``s``."""
    vs = {round(v.t, 3): v for v in it.visits}
    a, b = vs.get(round(s, 3)), vs.get(round(s + g, 3))
    if a is None or b is None or s + g > it.spoil_lo + 1e-9 or a.features is None or b.features is None:
        return None
    visits = [replace(a, t=0.0, stage=None), replace(b, t=g, stage=None)]
    return replace(it, item_id=f"{it.item_id}@{s:g}+{g:g}", visits=visits, spoil_lo=it.spoil_lo - s,
                   spoil_hi=it.spoil_hi - s, meta={**it.meta, "fruit": it.item_id})  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--gaps", type=float, nargs="+", default=[2, 4, 8])
    ap.add_argument("--starts", type=float, nargs="+", default=[0, 2, 4])
    ap.add_argument("--tmin", type=float, default=2.0)
    ap.add_argument("--tmax", type=float, default=30.0)
    ap.add_argument("--default-c", type=float, default=20.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg: DictConfig = OmegaConf.load(a.run / "config.yaml")  # type: ignore[assignment]
    info = DatasetInfo.from_dict(json.loads((a.run / "info.json").read_text()))
    mcfg: dict = OmegaConf.to_container(cfg.model, resolve=True)  # type: ignore[assignment]
    if mcfg.get("clock_kl_scale") == "auto":
        mcfg["clock_kl_scale"] = 0.003
    model = load_model(build_model(mcfg, info, jax.random.PRNGKey(0)), a.run / "model.eqx")
    items = load_items(cfg.data)
    items = run_feature_transform(a.run, items)  # the run's photo PCA, if it has one
    test = select(items, splits_for(cfg, items)["test"])
    temps_c = np.arange(a.tmin, a.tmax + 1e-9, 1.0)
    kap_grid = curve_rate(model, jnp.asarray(temps_c + 273.15, jnp.float32))  # [G]
    r_grid, pows, S, _ = model.operators()
    ops = model.filter_ops(r_grid, pows)

    @jax.jit
    def evidence(batch):  # [G, B]
        return jax.lax.map(lambda k: model.log_evidence(batch, jnp.full((batch.batch_size,), k)), kap_grid)

    @jax.jit
    def forecast(batch, kappa):  # [B, H+1] for per-item rates
        return model._forecast_one_clock(ops, S, kappa, batch, jnp.zeros_like(batch.stage))

    @jax.jit
    def forecast_grid(batch):  # [G, B, H+1]
        return jax.lax.map(lambda k: forecast(batch, jnp.full((batch.batch_size,), k)), kap_grid)

    rows, results = [], {}
    for s in a.starts:
        for g in a.gaps:
            its = [x for x in (two_photo(it, s, g) for it in test) if x is not None]
            if not its:
                continue
            b = collate(its, info, n_obs="all")
            t_true = np.array([it.temp_c for it in its])
            ev = np.asarray(evidence(b))  # [G, B]
            post = np.exp(ev - ev.max(0)) / np.exp(ev - ev.max(0)).sum(0)
            t_hat = (post * temps_c[:, None]).sum(0)
            p_cold = post[temps_c < COLD_C].sum(0)
            Fg = np.asarray(forecast_grid(b))  # [G, B, H+1]
            F_post = np.einsum("gb,gbh->bh", post, Fg)
            F_true = np.asarray(forecast(b, curve_rate(model, jnp.asarray(t_true + 273.15, jnp.float32))))
            F_def = Fg[int(np.argmin(np.abs(temps_c - a.default_c)))]
            lo, hi = np.asarray(b.lo_rel), np.where(np.asarray(b.right_censored), np.inf, np.asarray(b.hi_rel))
            res = {"start": s, "gap": g, "n": len(its), "n_fruit": len({it.meta["fruit"] for it in its}),
                   "t_abs_err": float(np.mean(np.abs(t_hat - t_true))),
                   "cold_acc": float(np.mean((p_cold > 0.5) == (t_true < COLD_C))),
                   "t_hat_by_true": {f"{t:g}": float(t_hat[t_true == t].mean())
                                     for t in np.unique(t_true)}}  # fmt: skip
            for name, F in (("true_T", F_true), ("inferred_T", F_post), ("default_20C", F_def)):
                m = compute_metrics(F, lo, hi)
                res[name] = {"crps": m.crps, "mae": m.mae, "coverage80": m.coverage80, "nll": m.nll}
            results[f"s{s:g}_g{g:g}"] = res
            rows.append(res)
            print(json.dumps(res), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "temperature.json").write_text(json.dumps({"run": str(a.run), "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
