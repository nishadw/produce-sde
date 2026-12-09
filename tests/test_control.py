"""Storage-schedule planning through the two-process filter (idea E)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ripen.control import optimise_schedule, plan_outcome
from ripen.data import collate
from ripen.data.collate import DatasetInfo
from ripen.data.schema import Item, Visit
from ripen.models import build_model

K = 2


def _setup(d_ea=0.0):
    info = DatasetInfo(groups=("T20",), produce=("avocado",), feat_dim=K, max_visits=3, t_max=4.0,
                       median_event_time=9.0)  # fmt: skip
    m = build_model({"name": "grid_filter_2d", "horizon": 15, "n_c": 20, "n_s": 40, "frailty": True,
                     "clock": "arrhenius"}, info, jax.random.PRNGKey(0))  # fmt: skip
    m = eqx.tree_at(lambda mm: mm.d_ea, m, jnp.asarray(d_ea))
    vs = [Visit(float(2 * t), None, features=np.asarray([[0.5 + 0.2 * t, 0.3]], np.float32)) for t in range(3)]
    b = collate([Item("a", "avocado", "T20", 20.0, vs, 4.0, float("inf"))], info, n_obs="all")
    return m, m.filtered_state(b)


def _equal_softening_schedule(m, t_mix=10.0, t_const=15.0, days=4):
    """``[t_mix]*2 + [x]*2`` with the same total softening rate as ``[t_const]*days`` (bisection on x)."""

    def ks(t):
        return float(m.clock(jnp.asarray([t + 273.15]), jnp.asarray([0]))[0])

    target = days * ks(t_const) - 2 * ks(t_mix)
    lo, hi = t_const, 30.0
    mid = lo
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if 2 * ks(mid) < target else (lo, mid)
    return jnp.asarray([t_mix, t_mix, mid, mid]), jnp.full(days, t_const)


def test_day_order_does_not_matter():
    m, st = _setup(d_ea=15_000.0)
    t = jnp.asarray([8.0, 20.0, 12.0, 18.0])
    a = plan_outcome(m, st, 0, t, jnp.asarray(0), 2.0)
    b = plan_outcome(m, st, 0, t[::-1], jnp.asarray(0), 2.0)
    assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-5)


def test_schedule_only_matters_when_colour_and_softening_respond_differently():
    m0, st0 = _setup(d_ea=0.0)
    mixed, const = _equal_softening_schedule(m0)
    r_mixed, s_mixed = plan_outcome(m0, st0, 0, mixed, jnp.asarray(0), 2.0)
    r_const, s_const = plan_outcome(m0, st0, 0, const, jnp.asarray(0), 2.0)
    assert np.isclose(float(s_mixed), float(s_const), atol=1e-4)  # same softening degree-days
    assert np.isclose(float(r_mixed), float(r_const), atol=1e-4)  # and, with dEa = 0, the same colour too
    m1, st1 = _setup(d_ea=40_000.0)
    r_mixed, s_mixed = plan_outcome(m1, st1, 0, mixed, jnp.asarray(0), 2.0)
    r_const, s_const = plan_outcome(m1, st1, 0, const, jnp.asarray(0), 2.0)
    assert np.isclose(float(s_mixed), float(s_const), atol=1e-4)
    assert abs(float(r_mixed) - float(r_const)) > 1e-3


def test_optimiser_improves_the_plan():
    m, st = _setup(d_ea=20_000.0)
    temps, ready, spoiled, trace = optimise_schedule(m, st, 0, 0, days=5, c_ready=2.0, steps=60)
    assert trace[-1] < trace[0] - 1e-3
    assert temps.shape == (5,) and bool(jnp.all((temps >= 4.0) & (temps <= 25.0)))
    assert 0.0 <= ready <= 1.0 and 0.0 <= spoiled <= 1.0
