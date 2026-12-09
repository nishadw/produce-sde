"""Gradient cost against how long a fruit is watched: exact grid filter vs the ELBO latent SDE (idea B).

The same 16 fruit (6 photos each, 8 PCA-like features) are spread over a span of 8 ... 256 days. For each span,
compile the gradient of each model's training loss and record XLA's temporary-buffer size and the median wall time
of 3 calls. The grid filter applies elapsed time through a fixed set of matrix powers, so its cost should not grow
with the span; the latent SDE steps a solver through every day.

python scripts/analysis/gradient_cost.py --out experiments/2026-12-08_filter-adjoint/tables/gradient_cost.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import equinox as eqx
import jax
import numpy as np

from ripen.data import collate
from ripen.data.collate import DatasetInfo
from ripen.data.schema import Item, Visit
from ripen.models import build_model

D, N_ITEMS, N_VISITS = 8, 16, 6


def items(span: float) -> list[Item]:
    rng = np.random.default_rng(0)
    out = []
    for i in range(N_ITEMS):
        ts = np.linspace(0.0, span * 0.6, N_VISITS)
        vs = [Visit(float(t), None, features=rng.normal(size=(1, D)).astype(np.float32)) for t in ts]
        out.append(Item(f"i{i}", "avocado", "T20", 20.0, vs, span * 0.8, span * 0.85))
    return out


MODELS = {
    "grid_filter": {
        "name": "grid_filter",
        "emission": "generative",
        "aux_stage_weight": 0.0,
        "clock": "bayes_arrhenius",
    },
    "latent_sde": {"name": "latent_sde", "clock": "bayes_arrhenius"},
}


def cost(name: str, span: float) -> dict:
    its = items(span)
    info = DatasetInfo(groups=("T20",), produce=("avocado",), feat_dim=D, max_visits=N_VISITS, t_max=span,
                       median_event_time=span * 0.85)  # fmt: skip
    m = build_model({**MODELS[name], "horizon": 45}, info, jax.random.PRNGKey(0))
    b = collate(its, info, n_obs="all")
    params, static = eqx.partition(m, eqx.is_inexact_array)
    f = jax.jit(jax.grad(lambda p: eqx.combine(p, static).loss(b, jax.random.PRNGKey(1))))
    comp = f.lower(params).compile()
    mem = comp.memory_analysis()
    jax.block_until_ready(comp(params))
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        jax.block_until_ready(comp(params))
        ts.append(time.perf_counter() - t0)
    return {"span_days": span, "temp_mb": (mem.temp_size_in_bytes if mem else float("nan")) / 2**20,
            "seconds": float(np.median(ts))}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spans", type=float, nargs="+", default=[8, 16, 32, 64, 128, 256])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = {k: [] for k in MODELS}
    for span in a.spans:
        for k in MODELS:
            r = cost(k, span)
            res[k].append(r)
            print(f"{k:12s} span {span:5.0f} d  temp {r['temp_mb']:9.2f} MB  {r['seconds']:.3f} s", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
