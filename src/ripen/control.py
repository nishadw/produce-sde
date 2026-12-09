"""Storage-schedule planning by gradient through the two-process filter (idea E, study 2026-12-09_storage-planning).

Given a fruit's photos so far, choose a daily storage temperature for the next ``D`` days so that on delivery day it
is ready to eat (colour ``C >= c_ready``) and not spoiled, at a small cost for every degree of cooling below 20 C.
The forecast is differentiable in the temperatures (through the clocks), so the schedule is optimised by Adam.

What the model can and cannot say: each ripening process only accumulates physiological time ``sum_d k(T_d)``, so
the order of the days never matters, and with one process (or two with the same activation energy) only the total
matters: any schedule with the same softening "degree-days" is equivalent. A schedule can only do something a
constant temperature cannot when colour and softening respond differently to temperature (``dEa != 0``). The data
(three constant temperatures) cannot validate a schedule; this is a model-based plan, not a tested intervention.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax
from jax import Array

from .models.grid_filter_2d import GridFilter2D


def plan_outcome(model: GridFilter2D, state: tuple, i: int, temps_c: Array, group: Array, c_ready: float):
    """``(P(ready and unspoiled at the end), P(spoiled by the end))`` for fruit ``i`` of a filtered ``state``
    (:meth:`GridFilter2D.filtered_state`) stored at ``temps_c[d]`` on day ``d``."""
    ops, rho, post, joint = state
    temp_k = temps_c + 273.15
    k_s = jnp.clip(model.clock(temp_k, jnp.full(temp_k.shape, group, jnp.int32)), 1e-3, model.kappa_max)
    k_s, k_c = model.clock_pair(k_s, temp_k)
    ready_c = (ops["c"] >= c_ready).astype(jnp.float32)[:, None]

    def one_node(r, p):
        def day(p, ks_kc):
            ks, kc = ks_kc
            a = jnp.clip(ks * jnp.exp(r), 1e-3, model.kappa_max)
            b = jnp.clip(kc * jnp.exp(r), 1e-3, model.kappa_max)
            return model.propagate(ops, p, b, a), None

        p, _ = jax.lax.scan(day, p, (k_s, k_c))
        live = p.at[:, -1].set(0.0)
        return jnp.sum(live * ready_c), jnp.sum(p[:, -1])

    ready, spoiled = jax.vmap(one_node)(rho, joint[:, i])
    return jnp.sum(post[:, i] * ready), jnp.sum(post[:, i] * spoiled)


def optimise_schedule(model: GridFilter2D, state: tuple, i: int, group: int, days: int, c_ready: float,
                      t_lo: float = 4.0, t_hi: float = 25.0, cool_cost: float = 0.02, steps: int = 150,
                      lr: float = 0.1, init_c: float = 20.0):  # fmt: skip
    """Adam on ``T_d = t_lo + (t_hi - t_lo) sigmoid(u_d)``, minimising ``-log P(ready) + cool_cost * sum (20 - T)_+``.
    Returns ``(temps [days], P(ready), P(spoiled), objective trace)``."""
    g = jnp.asarray(group)

    def temps(u):
        return t_lo + (t_hi - t_lo) * jax.nn.sigmoid(u)

    def objective(u):
        t = temps(u)
        ready, _ = plan_outcome(model, state, i, t, g, c_ready)
        return -jnp.log(jnp.maximum(ready, 1e-9)) + cool_cost * jnp.sum(jnp.maximum(20.0 - t, 0.0))

    x0 = (init_c - t_lo) / (t_hi - t_lo)
    u = jnp.full(days, jnp.log(x0 / (1 - x0)))
    opt = optax.adam(lr)
    st = opt.init(u)
    step = jax.jit(jax.value_and_grad(objective))
    trace = []
    for _ in range(steps):
        v, gr = step(u)
        upd, st = opt.update(gr, st)
        u = optax.apply_updates(u, upd)
        trace.append(float(v))
    ready, spoiled = plan_outcome(model, state, i, temps(u), g, c_ready)
    return temps(u), float(ready), float(spoiled), trace
