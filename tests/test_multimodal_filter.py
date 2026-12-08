"""Grid filter with continuous emissions and several modalities (experiments/2026-12-05_multimodal-filter).

Every modality is a likelihood on the one ripeness R. A ``net`` block maps its features to (mu, sigma) and emits
exp(-(R - mu)^2 / 2 sigma^2); a ``scalar`` block is a measured quantity (firmness) with log x ~ N(a - b R, s^2);
``skip`` columns are ignored. A block whose features are all zero is absent at that visit: its factor is 1."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ripen.data import collate
from ripen.data.collate import DatasetInfo
from ripen.data.schema import Item, Visit
from ripen.models import build_model

LAYOUT = [["net", 3], ["skip", 1], ["net", 4], ["scalar", 1]]  # photo | flag | microwave | firmness
D = 9


def _items(rng, n=6):
    out = []
    for i in range(n):
        vs = []
        for t in range(4):
            x = np.zeros(D, np.float32)
            x[4:8] = rng.normal(size=4)  # microwave every visit
            if t == 3:
                x[0:3], x[3], x[8] = rng.normal(size=3), 1.0, 10.0 * np.exp(-0.3 * i)  # photo + firmness at the cut
            vs.append(Visit(float(2 * t), 3 if t == 3 else None, features=x[None]))
        out.append(Item(f"m{i}", "mango", "room", 25.0, vs, 6.0, float("inf") if i % 2 else 8.0))
    return out


def _model(**kw):
    info = DatasetInfo(groups=("room",), produce=("mango",), feat_dim=D, max_visits=4, t_max=6.0, median_event_time=8.0)
    cfg = {"name": "grid_filter", "horizon": 10, "emission": "continuous", "modalities": LAYOUT, **kw}
    return build_model(cfg, info, jax.random.PRNGKey(0)), info


def test_continuous_multimodal_trains():
    m, info = _model()
    b = collate(_items(np.random.default_rng(0)), info, n_obs="all")
    loss, g = eqx.filter_value_and_grad(lambda mm: mm.loss(b, jax.random.PRNGKey(1)))(m)
    assert np.isfinite(float(loss))
    for net in g.mod_nets:  # both networks learn
        assert bool(jnp.any(net.layers[-1].weight != 0))
    assert bool(jnp.any(g.mod_scalar != 0))  # the firmness curve learns
    F = np.asarray(m.predict_cdf(b, jax.random.PRNGKey(2)))
    assert F.shape == (6, 11) and (np.diff(F, axis=1) >= -1e-6).all()


def test_absent_block_does_not_matter():
    """Zero the microwave block: the forecast no longer depends on the microwave network's weights."""
    m, info = _model()
    its = _items(np.random.default_rng(1))
    b = collate(its, info, n_obs="all")
    b0 = eqx.tree_at(lambda bb: bb.feat, b, b.feat.at[..., 4:8].set(0.0))
    m2 = eqx.tree_at(lambda mm: mm.mod_nets[1].layers[-1].bias, m, m.mod_nets[1].layers[-1].bias + 3.0)
    F, F2 = (np.asarray(x.predict_cdf(b0, jax.random.PRNGKey(0))) for x in (m, m2))
    assert np.allclose(F, F2)
    G, G2 = (np.asarray(x.predict_cdf(b, jax.random.PRNGKey(0))) for x in (m, m2))
    assert not np.allclose(G, G2)


def test_firmer_fruit_read_as_less_ripe():
    m, _ = _model()
    r = jnp.linspace(-1.0, 5.0, 200)
    soft = m.scalar_emission(0, jnp.asarray(30.0), r)
    hard = m.scalar_emission(0, jnp.asarray(2.0), r)
    assert float(r[jnp.argmax(soft)]) < float(r[jnp.argmax(hard)])


def test_legacy_photo_only_continuous(synthetic_items, synthetic_info):
    """No layout: the whole feature vector is one photo block, always present."""
    b1 = collate(synthetic_items[:4], synthetic_info, n_obs=2)
    b2 = eqx.tree_at(lambda b: b.feat, b1, b1.feat.at[:, 2:].set(99.0))  # hidden visits never leak
    m = build_model({"name": "grid_filter", "horizon": 12, "emission": "continuous"}, synthetic_info,
                    jax.random.PRNGKey(0))  # fmt: skip
    assert np.allclose(np.asarray(m.predict_cdf(b1, jax.random.PRNGKey(0))),
                       np.asarray(m.predict_cdf(b2, jax.random.PRNGKey(0))))  # fmt: skip
    loss = m.loss(collate(synthetic_items[:6], synthetic_info, n_obs="random", rng=np.random.default_rng(0)),
                  jax.random.PRNGKey(1))  # fmt: skip
    assert np.isfinite(float(loss))


def test_emission_sd_cap():
    """emission_sd_max bounds how vague a photo may be about ripeness: with the cap the emission spread stays in
    (0.05, cap] whatever the network outputs (without it the filter learned to make photos uninformative)."""
    m, _ = _model(emission_sd_max=1.0)
    big = eqx.tree_at(lambda mm: mm.mod_nets[0].layers[-1].bias, m, m.mod_nets[0].layers[-1].bias + 50.0)
    _, sd = big.net_params(0, jnp.ones(3))
    assert 0.05 < float(sd) <= 1.0 + 1e-6
