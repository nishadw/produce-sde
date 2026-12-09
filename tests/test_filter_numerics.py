"""Numerics of the grid filter's gradient (2026-12-08 generative-emission runs died with NaN gradients).

Hidden visits (after the visible prefix) are still stepped through by the filter's scan and then discarded with
``where(visible, ...)``. In a discarded step the density can be almost all spoiled (normaliser z ~ 1e-19), and the
backward pass of ``p / z`` then has a factor 1/z^2 that overflows float32: 0 * inf = NaN, although the likelihood is
finite and its true gradient small (float64: max |grad| ~ 0.5 on the recorded case)."""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ripen.data import collate
from ripen.data.collate import DatasetInfo
from ripen.data.schema import Item, Visit
from ripen.models import build_model

CASE = Path(__file__).parent / "data" / "nan_gradient_case.npz"


def _model(k=8):
    info = DatasetInfo(groups=("a",), produce=("avocado",), feat_dim=k, max_visits=26, t_max=20.0,
                       median_event_time=10.0)  # fmt: skip
    cfg = {"name": "grid_filter", "horizon": 45, "emission": "generative", "aux_stage_weight": 0.0, "frailty": True}
    return build_model(cfg, info, jax.random.PRNGKey(0)), info


def test_recorded_case_has_a_finite_gradient():
    """The fruit and speed node that killed training: finite log-likelihood, and now a finite gradient."""
    z = np.load(CASE)
    m, _ = _model()
    m = eqx.tree_at(lambda mm: mm.gen_logsd, m, jnp.asarray(z["logsd"]))
    pows = [jnp.asarray(z["pow0"])]
    for _ in range(m.n_pow - 1):
        pows.append(pows[-1] @ pows[-1])
    pows = jnp.stack(pows)
    t, feat, vis = jnp.asarray(z["t"]), jnp.asarray(z["feat"]), jnp.asarray(z["vis"])

    def ll(gm, p0):
        return m._filter(jnp.asarray(z["r_grid"]), pows, jnp.asarray(z["e_stage"]), gm, jnp.asarray(z["ka"]), t,
                         jnp.zeros(t.shape, jnp.int32), feat, vis, jnp.asarray(z["lo"]), jnp.asarray(z["hi"]),
                         jnp.asarray(False), p0=p0)[0]  # fmt: skip

    gm, p0 = jnp.asarray(z["gen_mean"]), jnp.asarray(z["p0"])
    assert np.isclose(float(ll(gm, p0)), -130.58, atol=0.05)
    g_gm, g_p0 = jax.grad(ll, argnums=(0, 1))(gm, p0)
    assert bool(jnp.all(jnp.isfinite(g_gm))) and bool(jnp.all(jnp.isfinite(g_p0)))
    assert float(jnp.max(jnp.abs(g_gm))) < 10.0  # float64 reference: 0.49


def test_hidden_visits_change_neither_likelihood_nor_gradient():
    """Appending hidden visits (any times, any features) leaves the likelihood and its gradient unchanged."""
    rng = np.random.default_rng(0)
    vs = [Visit(float(t), None, features=rng.normal(size=(1, 8)).astype(np.float32)) for t in range(21)]
    it = Item("a", "avocado", "a", 20.0, vs, 19.0, 20.0)
    m, info = _model()
    b_short = collate([Item("a", "avocado", "a", 20.0, vs[:8], 19.0, 20.0)], info, n_obs="all")
    b_long = collate([it], info, n_obs=8)  # same 8 visible photos, 13 hidden ones after them
    key = jax.random.PRNGKey(0)
    params, static = eqx.partition(m, eqx.is_inexact_array)

    def loss(p, b):
        return eqx.combine(p, static).loss(b, key)

    (l1, g1), (l2, g2) = (jax.value_and_grad(loss)(params, b) for b in (b_short, b_long))
    assert np.isclose(float(l1), float(l2), rtol=1e-5)
    for a, c in zip(jax.tree.leaves(g1), jax.tree.leaves(g2), strict=True):
        assert np.allclose(np.asarray(a), np.asarray(c), rtol=1e-4, atol=1e-6)
