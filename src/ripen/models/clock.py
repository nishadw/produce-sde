"""Temperature clocks: how fast ripening runs as a function of storage.

``ArrheniusClock`` is the food-science prior (Van Boekel 2008; Taoukis &
Labuza 1989): rate ``kappa(T) = kappa_ref * exp(-Ea/R (1/T - 1/T_ref))``.
``GroupClock`` learns one rate per storage group and is the escape hatch for
the avocado data, where Tamb (mean 18.7 C) ripened faster than T20 (20 C) so
a mean-temperature Arrhenius law cannot fit all three groups.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

R_GAS = 8.314  # J / (mol K)


class ArrheniusClock(eqx.Module):
    log_ea: Array  # log of activation energy in J/mol
    log_rate_ref: Array
    t_ref_k: float = eqx.field(static=True)
    learn_rate_ref: bool = eqx.field(static=True)

    def __init__(self, ea_j_mol: float = 50_000.0, rate_ref: float = 0.473, t_ref_c: float = 20.0, learn_rate_ref=True):
        self.log_ea = jnp.log(jnp.asarray(ea_j_mol, jnp.float32))
        self.log_rate_ref = jnp.log(jnp.asarray(rate_ref, jnp.float32))
        self.t_ref_k = t_ref_c + 273.15
        self.learn_rate_ref = learn_rate_ref

    @property
    def ea(self) -> Array:
        return jnp.exp(self.log_ea)

    def q10(self, t_c: float = 15.0) -> Array:
        """Rate ratio for a 10 C rise around ``t_c``."""
        return self.__call__(jnp.asarray(t_c + 10 + 273.15)) / self.__call__(jnp.asarray(t_c + 273.15))

    def __call__(self, temp_k: Array, group: Array | None = None) -> Array:
        log_rate_ref = self.log_rate_ref if self.learn_rate_ref else jax.lax.stop_gradient(self.log_rate_ref)
        return jnp.exp(log_rate_ref) * jnp.exp(-self.ea / R_GAS * (1.0 / temp_k - 1.0 / self.t_ref_k))


class GroupClock(eqx.Module):
    log_rates: Array

    def __init__(self, n_groups: int, init_rate: float = 0.4):
        self.log_rates = jnp.full((n_groups,), jnp.log(init_rate), jnp.float32)

    def rates(self) -> Array:
        return jnp.exp(self.log_rates)

    def __call__(self, temp_k: Array, group: Array) -> Array:
        return jnp.exp(self.log_rates)[group]


class FixedClock(eqx.Module):
    """``kappa == 1``: the drift network carries all the speed (no temperature information)."""

    def __call__(self, temp_k: Array, group: Array | None = None) -> Array:
        return jnp.ones_like(temp_k)


class BayesArrheniusClock(eqx.Module):
    """Arrhenius clock with uncertainty: ``kappa = rate_ref * exp(-Ea/R (1/T - 1/T_ref)) * exp(delta_g)``.

    * ``log Ea ~ N(log ea_j_mol, ea_log_sd^2)``: a log-normal prior over the food-kinetics range (Van Boekel 2008;
      the default 0.35 puts 95 % of the mass on roughly 25-100 kJ/mol).
    * ``delta_g ~ N(0, group_sd^2)``: a per-storage-group log-rate offset, shrunk toward the Arrhenius curve. It absorbs
      what one mean temperature cannot (ambient storage at 18.7 C ripens faster than 20 C).

    Both have Gaussian variational posteriors (``*_mean``, ``*_log_sd*``). :meth:`sample` draws clocks for Monte Carlo
    forecasts, so an Ea the data barely pin down (two training temperatures 1.3 C apart) widens the forecast at a
    third. A group with no training data feels only the KL and returns to its prior, so an unseen storage group is
    forecast with ``delta ~ N(0, group_sd^2)``. :meth:`kl` is the KL of these global parameters; the model scales it
    by about 1 / (training items), since its loss is a per-item mean. ``__call__`` is the posterior-mean clock.
    """

    ea_log_mean: Array  # q(log Ea) mean
    ea_log_sd_q: Array  # log of q(log Ea) sd
    group_mean: Array  # q(delta_g) means
    group_log_sd: Array  # log of q(delta_g) sds
    log_rate_ref: Array
    prior_log_ea: float = eqx.field(static=True)
    prior_ea_sd: float = eqx.field(static=True)
    group_sd: float = eqx.field(static=True)
    t_ref_k: float = eqx.field(static=True)

    def __init__(
        self,
        n_groups: int,
        ea_j_mol: float = 50_000.0,
        rate_ref: float = 0.473,
        t_ref_c: float = 20.0,
        ea_log_sd: float = 0.35,
        group_sd: float = 0.3,
    ):
        self.prior_log_ea, self.prior_ea_sd, self.group_sd = float(jnp.log(ea_j_mol)), float(ea_log_sd), float(group_sd)
        self.ea_log_mean = jnp.asarray(self.prior_log_ea, jnp.float32)
        self.ea_log_sd_q = jnp.log(jnp.asarray(ea_log_sd, jnp.float32))
        self.group_mean = jnp.zeros((n_groups,), jnp.float32)
        self.group_log_sd = jnp.full((n_groups,), jnp.log(group_sd), jnp.float32)
        self.log_rate_ref = jnp.log(jnp.asarray(rate_ref, jnp.float32))
        self.t_ref_k = t_ref_c + 273.15

    def _kappa(self, log_ea: Array, delta: Array, temp_k: Array) -> Array:
        return jnp.exp(self.log_rate_ref - jnp.exp(log_ea) / R_GAS * (1.0 / temp_k - 1.0 / self.t_ref_k) + delta)

    def __call__(self, temp_k: Array, group: Array) -> Array:
        return self._kappa(self.ea_log_mean, self.group_mean[group], temp_k)

    def sample(self, key: Array, n: int, temp_k: Array, group: Array) -> Array:
        """``[n, *temp_k.shape]`` clocks, one (Ea, offsets) draw per row shared by every item in the row."""
        k1, k2 = jax.random.split(key)
        log_ea = self.ea_log_mean + jnp.exp(self.ea_log_sd_q) * jax.random.normal(k1, (n,))
        delta = self.group_mean + jnp.exp(self.group_log_sd) * jax.random.normal(k2, (n, self.group_mean.shape[0]))
        return jax.vmap(lambda le, d: self._kappa(le, d[group], temp_k))(log_ea, delta)

    def kl(self) -> Array:
        def kl_normal(m, log_s, m0, s0):
            return jnp.sum(jnp.log(s0) - log_s + (jnp.exp(2 * log_s) + (m - m0) ** 2) / (2 * s0**2) - 0.5)

        return kl_normal(self.ea_log_mean, self.ea_log_sd_q, self.prior_log_ea, self.prior_ea_sd) + kl_normal(
            self.group_mean, self.group_log_sd, 0.0, self.group_sd
        )


class BayesRatkowskyClock(eqx.Module):
    """Square-root (Ratkowsky) law from predictive microbiology: ``sqrt(rate) = b (T - T_min)``, written relative to
    the reference temperature so that ``rate(T_ref) = rate_ref``:

        rate(T) = rate_ref * (d(T) / d(T_ref))^2,   d(T) = softplus((T - T_min) / w) * w   (w = 0.5 C)

    ``d`` equals ``T - T_min`` above ``T_min`` and decays smoothly below it, so the rate has a small positive floor
    instead of turning negative. ``T_min`` has a Gaussian variational posterior with a prior ``N(t_min_c, t_min_sd^2)``;
    no per-group offsets, so with two training temperatures there are two free clock quantities (``rate_ref``,
    ``T_min``) instead of the Bayesian Arrhenius clock's curve plus one offset per group. ``sample`` draws ``T_min``.
    """

    t_min_mean: Array  # q(T_min) mean, Celsius
    t_min_log_sd: Array
    log_rate_ref: Array
    prior_t_min: float = eqx.field(static=True)
    prior_t_min_sd: float = eqx.field(static=True)
    t_ref_c: float = eqx.field(static=True)

    def __init__(self, n_groups: int, rate_ref: float = 0.473, t_ref_c: float = 20.0, t_min_c: float = 2.0,
                 t_min_sd: float = 4.0, **_ignored):  # fmt: skip
        self.prior_t_min, self.prior_t_min_sd, self.t_ref_c = float(t_min_c), float(t_min_sd), float(t_ref_c)
        self.t_min_mean = jnp.asarray(t_min_c, jnp.float32)
        self.t_min_log_sd = jnp.log(jnp.asarray(t_min_sd, jnp.float32))
        self.log_rate_ref = jnp.log(jnp.asarray(rate_ref, jnp.float32))

    def _kappa(self, t_min: Array, temp_k: Array) -> Array:
        t_min = jnp.minimum(t_min, self.t_ref_c - 1.0)
        w = 0.5

        def d(t_c):
            return jax.nn.softplus((t_c - t_min) / w) * w

        return jnp.exp(self.log_rate_ref) * (d(temp_k - 273.15) / d(self.t_ref_c)) ** 2

    def __call__(self, temp_k: Array, group: Array | None = None) -> Array:
        return self._kappa(self.t_min_mean, temp_k)

    def sample(self, key: Array, n: int, temp_k: Array, group: Array | None = None) -> Array:
        t_min = self.t_min_mean + jnp.exp(self.t_min_log_sd) * jax.random.normal(key, (n,))
        return jax.vmap(lambda tm: self._kappa(tm, temp_k))(t_min)

    def kl(self) -> Array:
        s0, s = self.prior_t_min_sd, jnp.exp(self.t_min_log_sd)
        return jnp.log(s0) - self.t_min_log_sd + (s**2 + (self.t_min_mean - self.prior_t_min) ** 2) / (2 * s0**2) - 0.5


class BayesMMRTClock(eqx.Module):
    """Curved Arrhenius plot from macromolecular rate theory (MMRT; Hobbs et al. 2013): transition-state (Eyring)
    kinetics with an activation heat capacity ``dCp``, so activation enthalpy and entropy change with temperature:

        ln k(T) = ln k_ref + ln(T/T0) - Ea/R (1/T - 1/T0) + dCp/R (ln(T/T0) + T0/T - 1) + delta_g

    The ``dCp`` term is ``~ dCp/R (dT/T0)^2 / 2`` near ``T0``: one physically meaningful curvature parameter. Enzyme
    rates have ``dCp < 0`` (an optimum temperature). ``log Ea``, ``dCp`` and the group offsets ``delta_g`` have Gaussian
    variational posteriors with priors as for :class:`BayesArrheniusClock` plus ``dCp ~ N(dcp_j_mol_k, dcp_sd^2)``.
    """

    ea_log_mean: Array
    ea_log_sd_q: Array
    dcp_mean: Array  # q(dCp) mean, J/mol/K
    dcp_log_sd: Array
    group_mean: Array
    group_log_sd: Array
    log_rate_ref: Array
    prior_log_ea: float = eqx.field(static=True)
    prior_ea_sd: float = eqx.field(static=True)
    prior_dcp: float = eqx.field(static=True)
    prior_dcp_sd: float = eqx.field(static=True)
    group_sd: float = eqx.field(static=True)
    t_ref_k: float = eqx.field(static=True)

    def __init__(
        self,
        n_groups: int,
        ea_j_mol: float = 50_000.0,
        rate_ref: float = 0.473,
        t_ref_c: float = 20.0,
        ea_log_sd: float = 0.35,
        group_sd: float = 0.3,
        dcp_j_mol_k: float = 0.0,
        dcp_sd: float = 4000.0,
    ):
        self.prior_log_ea, self.prior_ea_sd, self.group_sd = float(jnp.log(ea_j_mol)), float(ea_log_sd), float(group_sd)
        self.prior_dcp, self.prior_dcp_sd = float(dcp_j_mol_k), float(dcp_sd)
        self.ea_log_mean = jnp.asarray(self.prior_log_ea, jnp.float32)
        self.ea_log_sd_q = jnp.log(jnp.asarray(ea_log_sd, jnp.float32))
        self.dcp_mean = jnp.asarray(dcp_j_mol_k, jnp.float32)
        self.dcp_log_sd = jnp.log(jnp.asarray(dcp_sd, jnp.float32))
        self.group_mean = jnp.zeros((n_groups,), jnp.float32)
        self.group_log_sd = jnp.full((n_groups,), jnp.log(group_sd), jnp.float32)
        self.log_rate_ref = jnp.log(jnp.asarray(rate_ref, jnp.float32))
        self.t_ref_k = t_ref_c + 273.15

    def _kappa(self, log_ea: Array, dcp: Array, delta: Array, temp_k: Array) -> Array:
        t0, t = self.t_ref_k, temp_k
        log_k = (
            self.log_rate_ref
            + jnp.log(t / t0)
            - jnp.exp(log_ea) / R_GAS * (1.0 / t - 1.0 / t0)
            + dcp / R_GAS * (jnp.log(t / t0) + t0 / t - 1.0)
            + delta
        )
        return jnp.exp(log_k)

    def __call__(self, temp_k: Array, group: Array) -> Array:
        return self._kappa(self.ea_log_mean, self.dcp_mean, self.group_mean[group], temp_k)

    def sample(self, key: Array, n: int, temp_k: Array, group: Array) -> Array:
        k1, k2, k3 = jax.random.split(key, 3)
        log_ea = self.ea_log_mean + jnp.exp(self.ea_log_sd_q) * jax.random.normal(k1, (n,))
        dcp = self.dcp_mean + jnp.exp(self.dcp_log_sd) * jax.random.normal(k3, (n,))
        delta = self.group_mean + jnp.exp(self.group_log_sd) * jax.random.normal(k2, (n, self.group_mean.shape[0]))
        return jax.vmap(lambda le, c, d: self._kappa(le, c, d[group], temp_k))(log_ea, dcp, delta)

    def kl(self) -> Array:
        def kl_normal(m, log_s, m0, s0):
            return jnp.sum(jnp.log(s0) - log_s + (jnp.exp(2 * log_s) + (m - m0) ** 2) / (2 * s0**2) - 0.5)

        return (
            kl_normal(self.ea_log_mean, self.ea_log_sd_q, self.prior_log_ea, self.prior_ea_sd)
            + kl_normal(self.dcp_mean, self.dcp_log_sd, self.prior_dcp, self.prior_dcp_sd)
            + kl_normal(self.group_mean, self.group_log_sd, 0.0, self.group_sd)
        )


def make_clock(kind: str, n_groups: int, **kw):
    if kind == "bayes_ratkowsky":
        return BayesRatkowskyClock(n_groups, **{k: v for k, v in kw.items() if k not in ("ea_j_mol", "learn_rate_ref")})
    if kind == "arrhenius":
        return ArrheniusClock(**kw)
    if kind == "bayes_mmrt":
        return BayesMMRTClock(n_groups, **{k: v for k, v in kw.items() if k != "learn_rate_ref"})
    if kind == "bayes_arrhenius":
        return BayesArrheniusClock(n_groups, **{k: v for k, v in kw.items() if k != "learn_rate_ref"})
    if kind == "group":  # clock_kwargs are written for the Arrhenius clock; only init_rate applies here
        return GroupClock(n_groups, **{k: v for k, v in kw.items() if k == "init_rate"})
    if kind == "fixed":
        return FixedClock()
    raise ValueError(f"unknown clock {kind!r}")
