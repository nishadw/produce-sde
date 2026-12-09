"""Choosing photo days by simulated photos (idea F)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ripen.data import collate
from ripen.data.collate import DatasetInfo
from ripen.data.schema import Item, Visit
from ripen.sensing import beliefs, plan_scores

K = 2


def _setup(slope):
    info = DatasetInfo(groups=("T20",), produce=("avocado",), feat_dim=K, max_visits=1, t_max=8.0,
                       median_event_time=9.0)  # fmt: skip
    from ripen.models import build_model

    m = build_model({"name": "grid_filter", "horizon": 20, "emission": "generative", "aux_stage_weight": 0.0,
                     "frailty": True, "frailty_sd": 0.4, "n_grid": 80}, info, jax.random.PRNGKey(0))  # fmt: skip
    m = eqx.tree_at(lambda mm: mm.gen_ab, m, jnp.stack([jnp.zeros(K), jnp.full(K, slope)]))
    m = eqx.tree_at(lambda mm: mm.gen_net.layers[-1].weight, m, jnp.zeros_like(m.gen_net.layers[-1].weight))
    m = eqx.tree_at(lambda mm: mm.gen_logsd, m, jnp.full(K, jnp.log(0.2)))
    x0 = np.full((1, K), 1.5 * slope + 0.1, np.float32)  # never exactly 0 (0 means "no photo")
    it = Item("a", "avocado", "T20", 20.0, [Visit(0.0, None, features=x0)], 0.0, float("inf"))
    b = collate([it], info, n_obs="all")
    return m, beliefs(m, b)


def test_informative_photos_shrink_the_forecast():
    plans = jnp.asarray([[3.0, 6.0]])
    key = jax.random.PRNGKey(0)
    m1, b1 = _setup(slope=1.0)
    m0, b0 = _setup(slope=0.0)  # photos say nothing about ripeness
    v_info = float(plan_scores(m1, b1, 0, 0.0, plans, 8.0, key)[0])
    v_none = float(plan_scores(m0, b0, 0, 0.0, plans, 8.0, key)[0])
    assert np.isfinite(v_info) and v_info < v_none


def test_scores_one_per_plan_and_reproducible():
    m, b = _setup(slope=1.0)
    plans = jnp.asarray([[1.0, 2.0], [3.0, 6.0], [6.0, 7.0]])
    s1 = np.asarray(plan_scores(m, b, 0, 0.0, plans, 8.0, jax.random.PRNGKey(1)))
    s2 = np.asarray(plan_scores(m, b, 0, 0.0, plans, 8.0, jax.random.PRNGKey(1)))
    assert s1.shape == (3,) and np.allclose(s1, s2) and np.all(s1 > 0)
