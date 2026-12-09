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


def test_ratkowsky_clock():
    """Square-root law sqrt(rate) = b (T - T_min): the reference rate at T_ref, slower when colder, a floor below
    T_min, uncertainty only in T_min (none at T_ref), and a KL that is zero at the prior."""
    from ripen.models.clock import BayesRatkowskyClock

    c = BayesRatkowskyClock(n_groups=3, rate_ref=0.4, t_ref_c=20.0, t_min_c=2.0, t_min_sd=4.0)
    assert abs(float(c.kl())) < 1e-6
    k = np.asarray(c(jnp.asarray([T10, T20, 274.15]), jnp.asarray([0, 1, 2])))
    assert np.isclose(k[1], 0.4, rtol=1e-4)
    assert np.isclose(k[0], 0.4 * ((10 - 2) / (20 - 2)) ** 2, rtol=1e-3)  # (T - Tmin)^2 scaling
    assert 0 < k[2] < 0.01  # at 1 C, below T_min: a small floor, not zero or negative
    s = np.log(np.asarray(c.sample(jax.random.PRNGKey(0), 4000, jnp.asarray([T10, T20]), jnp.asarray([0, 0]))))
    assert s[:, 1].std() < 1e-3 and s[:, 0].std() > 0.1
    assert isinstance(make_clock("bayes_ratkowsky", 3), BayesRatkowskyClock)


def test_mmrt_clock():
    """Macromolecular rate theory (Hobbs et al. 2013): Eyring with an activation heat capacity dCp curves the
    Arrhenius plot, ln k = ln k_ref + ln(T/T0) - Ea/R (1/T - 1/T0) + dCp/R (ln(T/T0) + T0/T - 1). With dCp = 0 it is
    the Eyring-Arrhenius clock; a negative dCp slows the rate at both colder and warmer temperatures than T0."""
    from ripen.models.clock import BayesMMRTClock

    c = BayesMMRTClock(n_groups=2, ea_j_mol=50_000.0, rate_ref=0.4, dcp_sd=4000.0, group_sd=1e-4)
    assert abs(float(c.kl())) < 1e-6
    temps, g = jnp.asarray([T10, T20, 303.15]), jnp.asarray([0, 0, 0])
    k0 = np.asarray(c(temps, g))
    assert np.isclose(k0[1], 0.4, rtol=1e-5)  # the reference rate at T_ref
    assert k0[0] < k0[1] < k0[2]
    eyring = 0.4 * (np.asarray(temps) / T20) * np.exp(-50_000.0 / 8.314462618 * (1 / np.asarray(temps) - 1 / T20))
    assert np.allclose(k0, eyring, rtol=1e-4)
    curved = eqx.tree_at(lambda m: m.dcp_mean, c, jnp.asarray(-5000.0))
    k1 = np.asarray(curved(temps, g))
    assert k1[0] < k0[0] and k1[2] < k0[2] and np.isclose(k1[1], 0.4, rtol=1e-5)
    s = np.asarray(c.sample(jax.random.PRNGKey(0), 2000, temps, g))  # dCp uncertainty widens away from T_ref
    sd = np.std(np.log(s), axis=0)
    assert sd[1] < 1e-3 and sd[0] > 0.1
    assert isinstance(make_clock("bayes_mmrt", 2, ea_j_mol=50_000.0), BayesMMRTClock)


def test_grid_filter_with_mmrt_clock(synthetic_items, synthetic_info):
    from ripen.data import collate
    from ripen.models import build_model

    b = collate(synthetic_items[:6], synthetic_info, n_obs="all")
    cfg = {"name": "grid_filter", "horizon": 12, "clock": "bayes_mmrt", "clock_kl_scale": 0.01}
    model = build_model(cfg, synthetic_info, jax.random.PRNGKey(0))
    loss, g = eqx.filter_value_and_grad(lambda m: m.loss(b, jax.random.PRNGKey(1)))(model)
    assert np.isfinite(float(loss)) and float(jnp.abs(g.clock.dcp_mean)) > 0
    F = np.asarray(model.predict_cdf(b, jax.random.PRNGKey(2)))
    assert (np.diff(F, axis=1) >= -1e-6).all()
