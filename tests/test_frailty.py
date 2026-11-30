"""Per-fruit random clock (frailty): kappa_i = kappa(T) * exp(rho_i), rho_i ~ N(0, s^2), q(rho | history) from the
encoder. Because the clock multiplies the whole generator, one survival table still serves every fruit:
P(tau - t > h) = S(kappa(T) e^rho h | r_now)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import spearmanr

from ripen.data import SyntheticConfig, collate, dataset_info, make_splits, select, simulate
from ripen.models import build_model
from ripen.train import TrainConfig, train

FRAIL = {"name": "latent_sde", "horizon": 12, "n_samples": 16, "n_train_samples": 2, "n_sub": 1, "frailty": True}


def test_synthetic_frailty_scales_each_fruits_rate():
    base = SyntheticConfig(n_items=60, seed=3)
    plain, frail = simulate(base), simulate(SyntheticConfig(n_items=60, seed=3, frailty_sd=0.5))
    rho = np.array([it.meta["frailty"] for it in frail])
    assert 0.35 < rho.std() < 0.65
    for it in frail:
        assert np.isclose(it.meta["rate"], base.rates[it.storage] * np.exp(it.meta["frailty"]))
    # frailty_sd = 0 (the default) draws nothing extra, so existing synthetic data is unchanged
    assert all(it.meta["frailty"] == 0.0 for it in plain)
    assert [it.spoil_hi for it in plain] == [it.spoil_hi for it in simulate(SyntheticConfig(n_items=60, seed=3))]


def _set_frailty(model, mean, logvar=-12.0):
    """Make q(rho | history) = N(mean, e^logvar) for every item."""
    head = model.frailty_head
    head = eqx.tree_at(lambda h: h.weight, head, jnp.zeros_like(head.weight))
    head = eqx.tree_at(lambda h: h.bias, head, jnp.asarray([mean, logvar], jnp.float32))
    return eqx.tree_at(lambda m: m.frailty_head, model, head)


def test_faster_fruit_spoil_sooner(synthetic_items, synthetic_info):
    b = collate(synthetic_items[:6], synthetic_info, n_obs=3)
    model = build_model(FRAIL, synthetic_info, jax.random.PRNGKey(0))
    F_fast = np.asarray(_set_frailty(model, +1.0).predict_cdf(b, jax.random.PRNGKey(5)))
    F_slow = np.asarray(_set_frailty(model, -1.0).predict_cdf(b, jax.random.PRNGKey(5)))
    assert (F_fast >= F_slow - 1e-6).all()
    assert (F_fast - F_slow).max() > 0.05


def test_frailty_loss_and_gradients(synthetic_items, synthetic_info):
    b = collate(synthetic_items[:6], synthetic_info, n_obs="random", rng=np.random.default_rng(0))
    # q starts at the prior, where the KL is flat in the prior scale; move it off so every part gets a gradient
    model = _set_frailty(build_model(FRAIL, synthetic_info, jax.random.PRNGKey(0)), 0.5, -3.0)
    loss, g = eqx.filter_value_and_grad(lambda m: m.loss(b, jax.random.PRNGKey(1)))(model)
    assert np.isfinite(float(loss))
    assert bool(jnp.any(g.frailty_head.weight != 0)), "q(rho) gets no gradient"
    assert float(jnp.abs(g.log_frailty_sd)) > 0, "the frailty prior scale gets no gradient"
    for leaf in jax.tree.leaves(eqx.filter(g, eqx.is_inexact_array)):
        assert bool(jnp.all(jnp.isfinite(leaf)))


def test_frailty_ignores_hidden_visits(synthetic_items, synthetic_info):
    b1 = collate(synthetic_items[:4], synthetic_info, n_obs=2)
    b2 = eqx.tree_at(lambda b: b.feat, b1, b1.feat.at[:, 2:].set(99.0))
    for enc in ("gru", "transformer"):
        model = build_model({**FRAIL, "encoder": enc, "use_stages": False}, synthetic_info, jax.random.PRNGKey(0))
        F1, F2 = model.predict_cdf(b1, jax.random.PRNGKey(0)), model.predict_cdf(b2, jax.random.PRNGKey(0))
        assert np.allclose(np.asarray(F1), np.asarray(F2)), enc


@pytest.mark.slow
def test_frailty_posterior_tracks_true_fruit_speed():
    """One storage group, per-fruit speeds spread by e^{N(0, 0.4^2)}: after training, the posterior mean of rho
    from a fruit's first 6 visits ranks the fruit by their true speed."""
    scfg = SyntheticConfig(n_items=150, rates={"T20": 0.473}, temps={"T20": 20.0}, t_max=20.0, frailty_sd=0.4, seed=7)
    items = simulate(scfg)
    sp = make_splits(items, seed=0)
    tr, va = select(items, sp["train"]), select(items, sp["val"])
    info = dataset_info(items)
    cfg = {**FRAIL, "horizon": 20, "n_sub": 2, "drift_kind": "linear", "sigma_kind": "const"}
    model = build_model(cfg, info, jax.random.PRNGKey(0))
    model, _ = train(model, tr, va, info, TrainConfig(epochs=25, batch_size=16, lr=3e-3, patience=25),
                     jax.random.PRNGKey(1), log=lambda *_: None)  # fmt: skip
    b = collate(items, info, n_obs=6)
    rho_hat = np.asarray(model.frailty_posterior(b)[0])
    rho = np.array([it.meta["frailty"] for it in items])
    assert spearmanr(rho_hat, rho).statistic > 0.5
