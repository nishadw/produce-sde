"""When to take the next photo (idea F, study 2026-12-09_active-sensing).

With a generative photo emission the filter can *simulate* the photos it has not seen: sample the fruit's speed node
and ripeness from the current belief, draw the photo features from ``p(x | R)``, and update. Averaging the variance
of the days-left forecast at a decision time over such simulated photos gives the expected value of a photo plan
before taking it. :func:`plan_scores` scores candidate photo days; the lowest expected forecast variance wins.

Why the per-fruit speed matters: with one Markov state and no unknown speed, a later photo always tells more about
the future than an earlier one, and the best plan is trivially "as late as possible". With an unknown speed, photos
spread apart measure the speed, so the choice becomes a real trade-off. Works with ``GridFilter(emission=
"generative")``; uses the posterior-mean clock.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from .data.collate import Batch
from .models.grid_filter import GridFilter, propagate_time


def beliefs(model: GridFilter, batch: Batch) -> dict:
    """Belief at each fruit's last visible photo: speed nodes, their posterior and the live ripeness density."""
    r_grid, pows, S, _ = model.operators()
    ops = model.filter_ops(r_grid, pows)
    kappa = model.rate(batch)
    far = jnp.full_like(kappa, 1e6)
    logz, live = model._filter_nodes(
        ops, kappa, jnp.zeros_like(batch.stage), batch, batch.t_now, far, jnp.ones_like(kappa, bool)
    )
    rho, logw = model.frailty_nodes()
    return {"r": r_grid, "pows": pows, "S": S, "mean": ops[3], "kappa": kappa, "rho": rho,
            "w": jax.nn.softmax(logz + logw[:, None], axis=0), "q": live}  # fmt: skip


def _forecast_var(model: GridFilter, bel: dict, kap: Array, q: Array, logw: Array) -> Array:
    """Variance (days^2) of the days-left forecast from per-node live densities ``q [J, N]`` and log weights."""
    S = bel["S"]
    h = jnp.arange(model.horizon + 1, dtype=jnp.float32)
    x = jnp.clip(kap[:, None] * h / model.pde_ds, 0.0, S.shape[0] - 1.0)
    k0 = jnp.floor(x).astype(jnp.int32)
    k1 = jnp.minimum(k0 + 1, S.shape[0] - 1)
    w = x - k0
    rows = (1.0 - w)[..., None] * S[k0] + w[..., None] * S[k1]  # [J, H+1, N]
    surv = jnp.einsum("jhn,jn->jh", rows, q)
    F = 1.0 - jnp.einsum("j,jh->h", jax.nn.softmax(logw), surv)
    pmf = jnp.diff(jnp.concatenate([jnp.zeros(1), F]))
    pmf = pmf.at[-1].add(1.0 - F[-1])  # mass beyond the horizon sits at the horizon
    mean = jnp.sum(pmf * h)
    return jnp.sum(pmf * (h - mean) ** 2)


def simulated_variance(model: GridFilter, bel: dict, i: int, t_now: float, days: Array, t_decide: float, key: Array,
                       n_mc: int = 32) -> Array:  # fmt: skip
    """Expected forecast variance at ``t_decide`` if fruit ``i`` is photographed at ``days`` (sorted, > t_now),
    averaged over ``n_mc`` photo sequences simulated from the model."""
    r, pows = bel["r"], bel["pows"]
    n = r.shape[0]
    live = jnp.ones(n).at[-1].set(0.0)
    kap = jnp.clip(bel["kappa"][i] * jnp.exp(bel["rho"]), 1e-3, model.kappa_max)
    sd = model.photo_sd()

    def advance(q, logw, dt):
        q = jax.vmap(lambda qj, kj: propagate_time(pows, qj, kj * dt / model.ds))(q, kap)
        s = jnp.maximum(jnp.sum(q * live, -1), 1e-30)  # condition on still unspoiled
        return q * live / s[:, None], logw + jnp.log(s)

    def one(key):
        q, logw, t_prev = bel["q"][:, i], jnp.log(jnp.maximum(bel["w"][:, i], 1e-30)), jnp.asarray(t_now)
        for k in range(days.shape[0]):
            q, logw = advance(q, logw, days[k] - t_prev)
            key, k1, k2, k3 = jax.random.split(key, 4)
            j = jax.random.categorical(k1, logw)
            ri = jax.random.categorical(k2, jnp.log(jnp.maximum(q[j], 1e-30)))
            x = model.photo_mean(r[ri][None])[0] + sd * jax.random.normal(k3, sd.shape)
            lp = model.photo_logpdf(x, r, bel["mean"])
            e = jnp.exp(lp - jnp.max(lp)) * live
            z = jnp.maximum(jnp.sum(q * e[None], -1), 1e-30)
            q, logw, t_prev = q * e[None] / z[:, None], logw + jnp.log(z), days[k]
        q, logw = advance(q, logw, t_decide - t_prev)
        return _forecast_var(model, bel, kap, q, logw)

    return jnp.mean(jax.vmap(one)(jax.random.split(key, n_mc)))


def plan_scores(model: GridFilter, bel: dict, i: int, t_now: float, plans: Array, t_decide: float, key: Array,
                n_mc: int = 32) -> Array:  # fmt: skip
    """``[P]`` expected forecast variance for each candidate plan ``plans[p]`` (photo days); lower is better."""
    return jax.vmap(lambda d: simulated_variance(model, bel, i, t_now, d, t_decide, key, n_mc))(plans)
