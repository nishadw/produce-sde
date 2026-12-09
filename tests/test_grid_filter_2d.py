"""Two-dimensional ripening (study 2026-12-08_two-process, idea D).

Colour C and softening S are separate ripening processes, each a monotone diffusion on its own grid and its own clock
(colour has an activation-energy difference ``dEa`` from softening). Photos are a generative density of both;
spoilage is S crossing its boundary. The fruit's own speed ``e^rho`` is shared, so watching the colour change tells
the filter how fast this fruit softens. Separable dynamics: the joint density propagates as ``Pc P Ps^T``.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ripen.data import collate
from ripen.data.collate import DatasetInfo
from ripen.data.schema import Item, Visit
from ripen.models import build_model
from ripen.models.fpt_pde import reflecting_generator
from ripen.models.grid_filter import forward_propagator_powers, propagate_time

K = 2


def _info(k=K):
    return DatasetInfo(
        groups=("T20",), produce=("avocado",), feat_dim=k, max_visits=5, t_max=8.0, median_event_time=9.0
    )


def _model(**kw):
    cfg = {"name": "grid_filter_2d", "horizon": 15, "n_c": 24, "n_s": 48, "frailty": True, "frailty_sd": 0.5, **kw}
    return build_model(cfg, _info(), jax.random.PRNGKey(0))


def _fruit(name, colour_rate, k=K):
    vs = []
    for t in range(5):
        x = np.zeros((1, k), np.float32)
        x[0, 0] = 0.5 + colour_rate * 2 * t  # feature 0 = colour; never exactly 0 (0 means "no photo")
        x[0, 1] = 0.3
        vs.append(Visit(float(2 * t), None, features=x))
    return Item(name, "avocado", "T20", 20.0, vs, 12.0, 13.0)


def test_reflecting_generator_keeps_mass():
    L, r, _ = reflecting_generator(lambda x: 0.5 * jnp.ones_like(x), lambda x: 0.3 * jnp.ones_like(x), -1.0, 6.0, 60)
    assert np.allclose(np.asarray(L.sum(1)), 0.0, atol=1e-5)  # rows sum to zero: the forward operator keeps mass
    pows = forward_propagator_powers(L, 0.02, 10)
    p = jnp.exp(-0.5 * ((r - 0.0) / 0.3) ** 2)
    p = p / p.sum()
    q = propagate_time(pows, p, jnp.asarray(200.0))  # 4 time units: drift 0.5 moves the mean by ~2
    assert abs(float(q.sum()) - 1.0) < 1e-3
    assert 1.5 < float((q * r).sum()) < 2.5


def test_joint_propagation_keeps_mass_and_kills_only_through_softening():
    m = _model(frailty=False)
    ops = m.operators()
    p0 = m.initial_density(ops["c"], ops["s"])
    assert np.isclose(float(p0.sum()), 1.0) and float(p0[:, -1].sum()) == 0.0
    p1 = m.propagate(ops, p0, jnp.asarray(3.0), jnp.asarray(3.0))
    assert abs(float(p1.sum()) - 1.0) < 1e-3
    assert float(p1[:, -1].sum()) > 0.0  # some fruit spoiled (cemetery column of S)


def test_fast_colour_means_sooner_spoilage():
    """Same photos except how fast the colour moves: the shared per-fruit speed makes the fast one spoil sooner."""
    m = _model()
    m = eqx.tree_at(lambda mm: mm.gen_w, m, jnp.asarray([[1.0, 0.0], [0.0, 0.0]]))  # feature 0 reads C only
    m = eqx.tree_at(lambda mm: mm.gen_net.layers[-1].weight, m, jnp.zeros_like(m.gen_net.layers[-1].weight))
    m = eqx.tree_at(lambda mm: mm.gen_net.layers[-1].bias, m, jnp.zeros_like(m.gen_net.layers[-1].bias))
    b = collate([_fruit("fast", 0.25), _fruit("slow", 0.03)], _info(), n_obs=4)
    F = np.asarray(m.predict_cdf(b, jax.random.PRNGKey(0)))
    assert F.shape == (2, 16) and (np.diff(F, axis=1) >= -1e-6).all()
    assert F[0, 4] > F[1, 4] + 0.02


def test_two_process_filter_trains_and_never_peeks():
    m = _model()
    items = [_fruit(f"f{i}", 0.05 + 0.05 * i) for i in range(4)]
    b = collate(items, _info(), n_obs="all")
    loss, g = eqx.filter_value_and_grad(lambda mm: mm.loss(b, jax.random.PRNGKey(1)))(m)
    assert np.isfinite(float(loss))
    assert bool(jnp.any(g.gen_w != 0)) and float(jnp.abs(g.log_c_ratio)) > 0
    b2 = collate(items, _info(), n_obs=2)
    b3 = eqx.tree_at(lambda bb: bb.feat, b2, b2.feat.at[:, 2:].set(99.0))
    F2, F3 = (np.asarray(m.predict_cdf(bb, jax.random.PRNGKey(0))) for bb in (b2, b3))
    assert np.allclose(F2, F3)


def test_colour_clock_differs_from_softening_clock():
    """dEa != 0: colour and softening slow down by different factors in the cold (what makes a storage schedule
    matter, idea E)."""
    m = _model(frailty=False)
    m = eqx.tree_at(lambda mm: mm.d_ea, m, jnp.asarray(20_000.0))
    temps = jnp.asarray([283.15, 293.15])
    ks, kc = m.clock_pair(m.clock(temps, jnp.zeros(2, jnp.int32)), temps)
    ratio = np.asarray(kc / ks)
    assert ratio[0] < ratio[1]  # colour slows more than softening when cold (dEa > 0)
