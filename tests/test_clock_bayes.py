"""Bayesian Arrhenius clock: a variational posterior over log Ea and per-group log-rate offsets, with priors, so that
the clock's uncertainty widens forecasts at temperatures the data barely pins down."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from ripen.models.clock import ArrheniusClock, BayesArrheniusClock, make_clock

T10, T20 = 283.15, 293.15


def test_kl_is_zero_at_the_prior():
    c = BayesArrheniusClock(n_groups=3, ea_j_mol=50_000.0, ea_log_sd=0.35, group_sd=0.3)
    assert abs(float(c.kl())) < 1e-6


def test_mean_matches_plain_arrhenius():
    c = BayesArrheniusClock(n_groups=3, ea_j_mol=60_000.0, rate_ref=0.4)
    a = ArrheniusClock(ea_j_mol=60_000.0, rate_ref=0.4)
    temps, groups = jnp.asarray([T10, T20, 291.85]), jnp.asarray([0, 1, 2])
    assert np.allclose(np.asarray(c(temps, groups)), np.asarray(a(temps, groups)), rtol=1e-5)


def test_ea_uncertainty_grows_away_from_the_reference_temperature():
    c = BayesArrheniusClock(n_groups=1, ea_j_mol=50_000.0, ea_log_sd=0.35, group_sd=1e-4)
    k = c.sample(jax.random.PRNGKey(0), 4000, jnp.asarray([T10, T20]), jnp.asarray([0, 0]))  # [n, 2]
    sd_log = np.asarray(jnp.std(jnp.log(k), axis=0))
    assert sd_log[1] < 0.01  # at T_ref = 20 C the activation energy does not matter
    assert sd_log[0] > 0.15  # 10 C below it, it does


def test_unseen_group_offset_returns_to_the_prior():
    """A group with no data only feels the KL, so its posterior goes back to the prior N(0, group_sd^2)."""
    c = BayesArrheniusClock(n_groups=2, group_sd=0.3)
    c = eqx.tree_at(lambda m: (m.group_mean, m.group_log_sd), c, (jnp.asarray([0.8, -0.5]), jnp.log(jnp.full(2, 0.05))))
    opt = optax.adam(5e-2)
    st = opt.init(eqx.filter(c, eqx.is_inexact_array))

    @eqx.filter_jit
    def step(c, st):
        g = eqx.filter_grad(lambda m: m.kl())(c)
        u, st = opt.update(g, st)
        return eqx.apply_updates(c, u), st

    for _ in range(600):
        c, st = step(c, st)
    assert np.allclose(np.asarray(c.group_mean), 0.0, atol=0.02)
    assert np.allclose(np.exp(np.asarray(c.group_log_sd)), 0.3, rtol=0.05)


def test_make_clock_builds_it():
    assert isinstance(make_clock("bayes_arrhenius", 3, ea_j_mol=50_000.0), BayesArrheniusClock)


def test_latent_sde_with_bayes_clock(synthetic_items, synthetic_info):
    from ripen.data import collate
    from ripen.models import build_model

    b = collate(synthetic_items[:6], synthetic_info, n_obs="random", rng=np.random.default_rng(0))
    cfg = {"name": "latent_sde", "horizon": 12, "n_samples": 8, "n_train_samples": 2, "n_sub": 1,
           "frailty": True, "clock": "bayes_arrhenius", "clock_kl_scale": 0.01}  # fmt: skip
    model = build_model(cfg, synthetic_info, jax.random.PRNGKey(0))
    loss, g = eqx.filter_value_and_grad(lambda m: m.loss(b, jax.random.PRNGKey(1)))(model)
    assert np.isfinite(float(loss))
    assert float(jnp.abs(g.clock.ea_log_sd_q)) > 0
    F = np.asarray(model.predict_cdf(b, jax.random.PRNGKey(2)))
    assert (np.diff(F, axis=1) >= -1e-6).all()
