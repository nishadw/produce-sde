"""The exact grid filter (restored from fa8c547^ and extended): mass conservation, transport, the inverse-Gaussian
law, no leakage of labels or censoring into forecasts, exact integration over each fruit's speed, the Bayesian
clock, and the photo evidence used to infer temperature."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ripen.data import SyntheticConfig, collate, dataset_info, make_splits, select, simulate
from ripen.data.schema import Item, Visit
from ripen.models import build_model
from ripen.models.fpt import inverse_gaussian_cdf
from ripen.models.fpt_pde import generator_matrix
from ripen.models.grid_filter import forward_propagator_powers, propagate, propagate_time
from ripen.train import TrainConfig, train

V, SIG, B, RMIN = 0.473, 0.25, 5.0, -1.0


@pytest.fixture(scope="module")
def ops():
    L, r, h = generator_matrix(lambda r: jnp.asarray(1.0), lambda r: jnp.asarray(SIG), jnp.asarray(B), RMIN, 160)
    return L, r, forward_propagator_powers(L, 0.02, 13)


def test_mass_conservation_and_cemetery(ops):
    L, r, pows = ops
    p0 = jnp.exp(-0.5 * ((r - 1.2) / 0.15) ** 2).at[-1].set(0.0)
    p0 = p0 / p0.sum()
    for n in (1, 10, 100, 500):
        q = propagate(pows, p0, jnp.asarray(n))
        assert abs(float(q.sum()) - 1.0) < 1e-4
        ig = float(inverse_gaussian_cdf(np.array([n * 0.02]), B - 1.2, 1.0, SIG)[0])
        assert abs(float(q[-1]) - ig) < 0.02, (n, float(q[-1]), ig)


def test_transport_mean_and_variance(ops):
    L, r, pows = ops
    p0 = jnp.exp(-0.5 * ((r - 0.5) / 0.1) ** 2).at[-1].set(0.0)
    p0 = p0 / p0.sum()
    q = propagate_time(pows, p0, jnp.asarray(1.0 / 0.02))
    live = q[:-1] / q[:-1].sum()
    mean = float((r[:-1] * live).sum())
    var = float(((r[:-1] - mean) ** 2 * live).sum())
    assert abs(mean - 1.5) < 0.02 and abs(var - (0.01 + SIG**2)) < 0.01


def _label_model(info, **kw):
    cfg = {"name": "grid_filter", "horizon": 15, "use_images": False, "use_stages": True, "stages_at_test": True,
           "drift_kind": "linear", "sigma_kind": "const", "fixed_thresholds": True, "clock": "group",
           "link_scale": 0.1, "learn_link_scale": False, "init_sigma": 0.25, **kw}  # fmt: skip
    return build_model(cfg, info, jax.random.PRNGKey(0))


def test_zero_width_interval_and_first_visit_spoiled():
    it = Item("x", "synthetic", "T20", 20.0, [Visit(0.0, 5)], 0.0, 0.0)
    info = dataset_info(simulate(SyntheticConfig(n_items=6, t_max=10.0)) + [it])
    m = _label_model(info)
    b = collate([it], info, n_obs="all")
    val, grads = eqx.filter_value_and_grad(lambda mm: mm.loss(b, jax.random.PRNGKey(0)))(m)
    assert np.isfinite(float(val)) and float(val) < 40.0
    leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_inexact_array))
    assert all(bool(jnp.isfinite(x).all()) for x in leaves) and any(bool(jnp.any(x != 0)) for x in leaves)


def test_forecast_matches_the_law_and_ignores_censoring():
    items = simulate(SyntheticConfig(n_items=30, t_max=20.0, seed=4))
    info = dataset_info(items)
    m = _label_model(info)
    m = eqx.tree_at(lambda mm: mm.clock.log_rates, m, jnp.log(jnp.array([0.228, 0.473, 0.518])))
    m = eqx.tree_at(lambda mm: mm.z0_mean, m, jnp.asarray(1.2))
    m = eqx.tree_at(lambda mm: mm.z0_logstd, m, jnp.log(jnp.asarray(0.15)))
    fresh = [it.prefix(1) for it in items if it.storage == "T20"]
    b = collate(fresh, info, n_obs=1)
    F = np.asarray(m.predict_cdf(b, jax.random.PRNGKey(0)))
    assert (np.diff(F, axis=1) >= -1e-6).all()
    b2 = eqx.tree_at(lambda bb: bb.spoil_hi, b, b.spoil_hi + 3.0)
    assert np.allclose(F, np.asarray(m.predict_cdf(b2, jax.random.PRNGKey(0))))  # censoring never leaks
    h = np.arange(16.0)
    truth = np.mean([inverse_gaussian_cdf(h, 5 - it.meta["z0"], 0.473, 0.25 * np.sqrt(0.473)) for it in fresh], axis=0)
    assert np.max(np.abs(F.mean(0) - truth)) < 0.05


PHOTO = {"name": "grid_filter", "horizon": 12, "n_clock_samples": 2}


def test_forecast_never_sees_labels_by_default(synthetic_items, synthetic_info):
    b1 = collate(synthetic_items[:5], synthetic_info, n_obs=3)
    b2 = eqx.tree_at(lambda b: b.stage, b1, jnp.where(b1.stage > 0, 5, b1.stage))
    for kw in ({}, {"use_stages": True}):  # stages_at_test defaults to False either way
        m = build_model({**PHOTO, **kw}, synthetic_info, jax.random.PRNGKey(0))
        assert np.allclose(np.asarray(m.predict_cdf(b1, jax.random.PRNGKey(0))),
                           np.asarray(m.predict_cdf(b2, jax.random.PRNGKey(0))))  # fmt: skip


def test_hidden_visits_never_leak(synthetic_items, synthetic_info):
    b1 = collate(synthetic_items[:4], synthetic_info, n_obs=2)
    b2 = eqx.tree_at(lambda b: b.feat, b1, b1.feat.at[:, 2:].set(99.0))
    m = build_model({**PHOTO, "frailty": True}, synthetic_info, jax.random.PRNGKey(0))
    assert np.allclose(np.asarray(m.predict_cdf(b1, jax.random.PRNGKey(0))),
                       np.asarray(m.predict_cdf(b2, jax.random.PRNGKey(0))))  # fmt: skip


def test_frailty_with_tiny_spread_is_the_plain_filter(synthetic_items, synthetic_info):
    b = collate(synthetic_items[:6], synthetic_info, n_obs="random", rng=np.random.default_rng(0))
    plain = build_model(PHOTO, synthetic_info, jax.random.PRNGKey(0))
    frail = build_model({**PHOTO, "frailty": True, "frailty_sd": 1e-4}, synthetic_info, jax.random.PRNGKey(0))
    assert abs(float(plain.loss(b, jax.random.PRNGKey(1))) - float(frail.loss(b, jax.random.PRNGKey(1)))) < 1e-3
    F1, F2 = plain.predict_cdf(b, jax.random.PRNGKey(2)), frail.predict_cdf(b, jax.random.PRNGKey(2))
    assert np.allclose(np.asarray(F1), np.asarray(F2), atol=1e-4)


def test_frailty_and_bayes_clock_train(synthetic_items, synthetic_info):
    b = collate(synthetic_items[:6], synthetic_info, n_obs="random", rng=np.random.default_rng(0))
    cfg = {**PHOTO, "frailty": True, "frailty_sd": 0.4, "clock": "bayes_arrhenius", "clock_kl_scale": 0.01}
    m = build_model(cfg, synthetic_info, jax.random.PRNGKey(0))
    loss, g = eqx.filter_value_and_grad(lambda mm: mm.loss(b, jax.random.PRNGKey(1)))(m)
    assert np.isfinite(float(loss))
    assert float(jnp.abs(g.log_frailty_sd)) > 0 and float(jnp.abs(g.clock.ea_log_sd_q)) > 0
    assert bool(jnp.any(g.emission.layers[-1].weight != 0))
    F = np.asarray(m.predict_cdf(b, jax.random.PRNGKey(2)))
    assert F.shape == (6, 13) and (np.diff(F, axis=1) >= -1e-6).all()


@pytest.mark.slow
def test_photo_evidence_recovers_the_clock_rate():
    """Train on photos of two groups; for held-out fruit of each group, the clock rate that maximises
    log p(first 10 photos | kappa) is within 30 % of the model's own fitted rate for that group (the latent's units are
    learned, so the simulator's rates are not the target), and the cold group's is the lower."""
    rates = {"T10": 0.228, "T20": 0.473}
    items = simulate(SyntheticConfig(n_items=160, rates=rates, temps={"T10": 10.0, "T20": 20.0}, t_max=20.0,
                                     feat_noise=0.2, seed=5))  # fmt: skip
    sp = make_splits(items, seed=0)
    tr, va, te = (select(items, sp[k]) for k in ("train", "val", "test"))
    info = dataset_info(items)
    cfg = {**PHOTO, "horizon": 20, "drift_kind": "linear", "sigma_kind": "const"}
    m = build_model(cfg, info, jax.random.PRNGKey(0))
    m, _ = train(m, tr, va, info, TrainConfig(epochs=30, batch_size=16, lr=3e-3, patience=30), jax.random.PRNGKey(1),
                 log=lambda *_: None)  # fmt: skip
    grid = jnp.exp(jnp.linspace(jnp.log(0.02), jnp.log(2.0), 61))
    best = {}
    for g in rates:
        b = collate([it for it in te if it.storage == g], info, n_obs=10)
        fitted = float(m.rate(b)[0])
        ev = jax.vmap(lambda k, b=b: jnp.sum(m.log_evidence(b, jnp.full((b.batch_size,), k))))(grid)
        i = int(jnp.argmax(ev))
        best[g] = float(grid[i])
        assert 0 < i < len(grid) - 1, (g, best[g], "evidence peaks at the grid edge")
        assert abs(best[g] - fitted) / fitted < 0.3, (g, best[g], fitted)
    assert best["T10"] < best["T20"]


def test_evidence_and_speed_posterior_ignore_far_censoring(synthetic_items, synthetic_info):
    """log_evidence and the forecast's posterior over fruit speed condition only on "unspoiled at the last photo".
    They used to add log P(no spoilage for 10^6 days), clipped at log 1e-20 = -46, which swamped the photos (every
    fruit got the same inferred temperature) and pushed the speed posterior to the slowest node (2026-12-06)."""
    b = collate(synthetic_items[:6], synthetic_info, n_obs=3)
    m = build_model({**PHOTO, "frailty": True, "frailty_sd": 0.5}, synthetic_info, jax.random.PRNGKey(0))
    ev = np.asarray(m.log_evidence(b, m.rate(b)))
    assert (ev > -30).all(), ev  # three photos, not a million days of survival
    b0 = eqx.tree_at(lambda x: x.feat, b, jnp.zeros_like(b.feat))
    assert not np.allclose(ev, np.asarray(m.log_evidence(b0, m.rate(b0))))  # the photos matter
