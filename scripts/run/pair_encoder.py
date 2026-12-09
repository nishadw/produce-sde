"""Photo features that see rate, not just stage (experiments/2026-12-06_rate-features).

Self-supervised: an encoder ``g`` maps a photo's ResNet-18 features to a 16-d embedding, and a linear read-out of the
difference ``w . (g(x_j) - g(x_i))`` predicts the time between two photos of the same fruit. The target is that time
in physiological days, ``(t_j - t_i) kappa(T) / kappa(20 C)`` with the prior Arrhenius clock (Ea = 50 kJ/mol), so the
embedding learns ripening progress rather than calendar time. Pairs come only from the split's training fruit (both
photos unspoiled); the split's validation fruit pick the epoch. No stage labels are used.

Writes a feature cache with the same keys as the input cache: every photo's embedding (``g`` frozen), for the grid
filter to use as its photo features (``data.features_file=...``).

python scripts/run/pair_encoder.py --split E1 --out data/features/avocado_pair_E1.npz
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from hydra import compose, initialize_config_dir

from ripen.data.features import load_feature_cache, save_feature_cache
from ripen.pipeline import load_items, select, splits_for

ROOT = Path(__file__).resolve().parents[2]
EA, R, T_REF = 50_000.0, 8.314, 293.15


def pairs(items, max_gap: float = 8.0):
    """``(x_i, x_j, physiological gap)`` for every pair of unspoiled photos of a fruit up to ``max_gap`` days apart."""
    xi, xj, ds = [], [], []
    for it in items:
        f = math.exp(-EA / R * (1.0 / (it.temp_c + 273.15) - 1.0 / T_REF))  # kappa(T) / kappa(20 C)
        vs = [v for v in it.visits if v.feature_vector is not None and v.t <= it.spoil_lo + 1e-9]
        for a in range(len(vs)):
            for b in range(a + 1, len(vs)):
                if vs[b].t - vs[a].t <= max_gap:
                    xi.append(vs[a].feature_vector)
                    xj.append(vs[b].feature_vector)
                    ds.append((vs[b].t - vs[a].t) * f)
    return np.stack(xi).astype(np.float32), np.stack(xj).astype(np.float32), np.asarray(ds, np.float32)


class PairNet(eqx.Module):
    g: eqx.nn.MLP
    w: jax.Array

    def __init__(self, d_in: int, d_out: int = 16, *, key):
        self.g = eqx.nn.MLP(d_in, d_out, 128, 2, activation=jax.nn.gelu, key=key)
        self.w = jnp.ones(d_out) / d_out

    def gap(self, xi, xj):
        return (jax.vmap(self.g)(xj) - jax.vmap(self.g)(xi)) @ self.w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="E1", choices=["E1", "T10", "T20", "Tamb"])
    ap.add_argument("--features", default="data/features/avocado_resnet18.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.split == "E1":
        over = ["splits.file=configs/splits/avocado_random_seed0.json"]
    else:
        over = [
            "splits.mode=logo",
            f"splits.held_out={a.split}",
            f"splits.file=configs/splits/avocado_logo_{a.split}.json",
        ]
    with initialize_config_dir(str(ROOT / "configs"), version_base="1.3"):
        cfg = compose("config", overrides=["data=avocado", f"data.features_file={a.features}", *over])
    items = load_items(cfg.data)
    sp = splits_for(cfg, items)
    tr, va = pairs(select(items, sp["train"])), pairs(select(items, sp["val"]))
    print(f"{a.split}: {len(tr[2])} training pairs, {len(va[2])} validation pairs", flush=True)
    mu, sd = tr[0].mean(0), tr[0].std(0) + 1e-6
    norm = lambda x: (x - mu) / sd  # noqa: E731
    key = jax.random.PRNGKey(a.seed)
    net = PairNet(tr[0].shape[1], key=key)
    opt = optax.adamw(1e-3, weight_decay=1e-4)
    st = opt.init(eqx.filter(net, eqx.is_inexact_array))

    def loss_fn(m, xi, xj, d):
        return jnp.mean(optax.huber_loss(m.gap(xi, xj), d, delta=1.0))

    @eqx.filter_jit
    def step(m, st, xi, xj, d):
        loss, g = eqx.filter_value_and_grad(loss_fn)(m, xi, xj, d)
        u, st = opt.update(g, st, eqx.filter(m, eqx.is_inexact_array))
        return eqx.apply_updates(m, u), st, loss

    val_loss = eqx.filter_jit(loss_fn)
    rng = np.random.default_rng(a.seed)
    best, best_v = net, math.inf
    xv = (jnp.asarray(norm(va[0])), jnp.asarray(norm(va[1])), jnp.asarray(va[2]))
    for ep in range(a.epochs):
        order = rng.permutation(len(tr[2]))
        for s in range(0, len(order), 512):
            idx = order[s : s + 512]
            net, st, _ = step(net, st, norm(tr[0][idx]), norm(tr[1][idx]), tr[2][idx])
        v = float(val_loss(net, *xv))
        if v < best_v:
            best, best_v = net, v
        print(f"epoch {ep:2d}  val huber {v:.4f}", flush=True)
    pred = np.asarray(best.gap(*xv[:2]))
    corr = float(np.corrcoef(pred, va[2])[0, 1])
    print(f"best val huber {best_v:.4f}; val corr(predicted gap, physiological gap) {corr:.3f}", flush=True)
    cache = load_feature_cache(a.features)
    keys = list(cache)
    x = np.stack([cache[k] for k in keys]).astype(np.float32)
    emb = np.asarray(jax.vmap(best.g)(jnp.asarray(norm(x))))
    emb = (emb - emb.mean(0)) / (emb.std(0) + 1e-6)
    save_feature_cache(a.out, {k: emb[i] for i, k in enumerate(keys)})
    print(f"wrote {a.out}: {len(keys)} photos x {emb.shape[1]}", flush=True)


if __name__ == "__main__":
    main()
