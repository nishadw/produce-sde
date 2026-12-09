"""The adjoint of the grid filter is the backward Kolmogorov equation (idea B, study 2026-12-09_filter-adjoint).

The filter's likelihood is linear in the initial density: ``L = g_0 . p_0``, where ``g_0`` comes from running the
*transposed* propagator (the backward Kolmogorov operator) from the end of the record back to the first visit,
multiplying in each visit's emission on the way (the continuous-state backward message of forward-backward). So the
reverse-mode gradient of ``log L`` with respect to ``p_0`` must equal ``g_0 / L``: reverse-mode AD through the
forward Fokker-Planck filter *is* the backward Kolmogorov solve. And because any elapsed time is applied through a
fixed set of matrix powers, the memory of that gradient does not grow with how long the fruit is watched, unlike
backprop through a time-stepping SDE solver.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ripen.data import collate
from ripen.data.collate import DatasetInfo
from ripen.data.schema import Item, Visit
from ripen.models import build_model
from ripen.models.grid_filter import propagate_time

jax.config.update("jax_enable_x64", False)
K = 2


def _info(t_max):
    return DatasetInfo(groups=("T20",), produce=("avocado",), feat_dim=K, max_visits=4, t_max=t_max,
                       median_event_time=t_max)  # fmt: skip


def _item(scale=1.0, censored=False):
    vs = [Visit(scale * t, None, features=np.asarray([[0.4 + 0.3 * t, -0.2 + 0.1 * t]], np.float32)) for t in range(4)]
    hi = float("inf") if censored else scale * 6.5
    return Item("a", "avocado", "T20", 20.0, vs, scale * 5.0, hi)


def _model(t_max=4.0):
    cfg = {"name": "grid_filter", "horizon": 10, "emission": "generative", "aux_stage_weight": 0.0, "n_grid": 60}
    return build_model(cfg, _info(t_max), jax.random.PRNGKey(0))


def _backward_message(m, ops, kappa, it, b):
    """``g_0``: the backward Kolmogorov recursion run from the censoring observation back to the first visit."""
    r_grid, pows, _, gen_mean = ops
    pt = jnp.transpose(pows, (0, 2, 1))  # the backward (adjoint) operator: P^T
    n = r_grid.shape[0]
    live = jnp.ones(n).at[-1].set(0.0)
    t = np.asarray(b.t[0])
    t_last, lo, hi = float(t[-1]), it.spoil_lo, it.spoil_hi
    if np.isinf(hi):  # survive to lo:  g = P(lo - t_K)^T 1_live
        g = propagate_time(pt, live, jnp.asarray(kappa * (lo - t_last) / m.ds))
    else:  # alive at lo, dead by hi:  g = P(lo - t_K)^T D_live P(hi - lo)^T e_cemetery
        g = propagate_time(pt, jnp.zeros(n).at[-1].set(1.0), jnp.asarray(kappa * (hi - lo) / m.ds)) * live
        g = propagate_time(pt, g, jnp.asarray(kappa * (lo - t_last) / m.ds))
    for k in range(len(t) - 1, -1, -1):
        x = b.feat[0, k]
        lp = m.photo_logpdf(x, r_grid, gen_mean).at[-1].set(-jnp.inf)
        c = jnp.max(lp)  # the filter's noise floor is relative to the visit's largest emission
        g = (jnp.exp(lp - c) + m.emission_floor) * live * jnp.exp(c) * g
        if k > 0:
            g = propagate_time(pt, g, jnp.asarray(kappa * (t[k] - t[k - 1]) / m.ds))
    return g


def _loglik(m, ops, kappa, b, p0):
    return m._filter(*ops, jnp.asarray(kappa), b.t[0], jnp.zeros_like(b.stage[0]), b.feat[0], b.visible[0],
                     b.spoil_lo[0], b.spoil_hi[0], b.right_censored[0], p0=p0)[0]  # fmt: skip


def test_reverse_mode_gradient_is_the_backward_kolmogorov_message():
    for censored in (False, True):
        it = _item(censored=censored)
        m = _model()
        b = collate([it], _info(4.0), n_obs="all")
        r_grid, pows, _, _ = m.operators()
        ops = m.filter_ops(r_grid, pows)
        kappa = 0.4
        p0 = m.initial_density(r_grid)
        grad = jax.grad(lambda p, m=m, ops=ops, b=b, kappa=kappa: _loglik(m, ops, kappa, b, p))(p0)
        g0 = _backward_message(m, ops, kappa, it, b)
        L = float(jnp.dot(g0, p0))
        assert np.isclose(np.log(L), float(_loglik(m, ops, kappa, b, p0)), rtol=1e-4, atol=1e-4)  # L = g_0 . p_0
        live = np.asarray(p0) > 1e-12
        assert np.allclose(np.asarray(grad)[live], np.asarray(g0 / L)[live], rtol=2e-3, atol=1e-5)


def test_gradient_memory_does_not_grow_with_elapsed_time():
    """Watch the same fruit 1x or 16x as long (visits spread out): the compiled gradient's temporary memory is the
    same, because elapsed time enters only as which precomputed matrix powers are applied."""

    def temp_bytes(scale):
        it = _item(scale)
        m = _model(4.0 * scale)
        b = collate([it], _info(4.0 * scale), n_obs="all")
        params, static = eqx.partition(m, eqx.is_inexact_array)
        f = jax.jit(jax.grad(lambda p: eqx.combine(p, static).loss(b, jax.random.PRNGKey(0))))
        mem = f.lower(params).compile().memory_analysis()
        assert mem is not None
        return mem.temp_size_in_bytes

    small, large = temp_bytes(1.0), temp_bytes(16.0)
    assert large <= 1.05 * small
