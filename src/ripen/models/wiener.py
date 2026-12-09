"""Wiener degradation process: the classical accelerated-degradation baseline (restored from commit fa8c547^).

``X(t) = X0 + mu * L(t) + sigma * B(L(t))`` on the **stage history** (the labelled ripeness stage at each visible visit)
with a per-fruit random drift ``mu ~ N(m, s^2)``, observed with Gaussian error, and ``L(t) = kappa(T) t`` an Arrhenius
clock (Whitmore & Schenkelberg 1997; Si et al. 2011). A Kalman filter gives the posterior of ``(X_now, mu)``; the
remaining life is the inverse-Gaussian first passage of ``X`` over the threshold ``w``, averaged over that posterior
with Gauss-Hermite quadrature and conditioned on no crossing yet. It reads stage labels at test time (its only health
indicator), unlike the photo-only neural models; it has no photo input. Fitted by maximising the likelihood of each
item's spoilage interval given its visible history plus the Kalman likelihood of the visible stages.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import log_ndtr, ndtr

from ..data.collate import Batch
from ..data.schema import N_STAGES
from .base import horizon_grid
from .clock import make_clock

_GH_N = 8
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(_GH_N)  # probabilists' Hermite: E[f(Z)], Z ~ N(0, 1)
_GH_W = _GH_W / _GH_W.sum()


def _observed(batch: Batch) -> Array:
    """``[B, V]`` mask of visible visits that carry a stage label."""
    return batch.visible & (batch.stage > 0)


def _interval_prob(F_lo: Array, F_hi: Array, right_censored: Array) -> Array:
    p = jnp.where(right_censored, 1.0 - F_lo, F_hi - F_lo)
    return jnp.log(jnp.clip(p, 1e-8, 1.0))


def _rel_bounds(batch: Batch) -> tuple[Array, Array]:
    lo = jnp.clip(batch.lo_rel, 0.0, None)
    hi = jnp.where(batch.right_censored, lo + 1.0, batch.hi_rel)
    # a zero-width interval (spoiled at the very first visit) means "within the day before"
    lo = jnp.where(hi - lo < 1e-6, jnp.clip(hi - 1.0, 0.0, None), lo)
    return lo, hi


def inverse_gaussian_cdf(u: Array, d: Array, mu: Array, sigma: Array) -> Array:
    """P(first passage of ``mu t + sigma B_t`` over level ``d`` happens by clock time ``u``). ``d <= 0`` -> 1."""
    u = jnp.clip(u, 1e-6, None)
    dpos = jnp.clip(d, 1e-6, None)
    s = sigma * jnp.sqrt(u)
    a = ndtr((mu * u - dpos) / s)
    log_b = 2.0 * mu * dpos / sigma**2 + log_ndtr(-(mu * u + dpos) / s)
    F = a + jnp.exp(jnp.clip(log_b, None, 0.0))
    return jnp.where(d <= 0.0, 1.0, jnp.clip(F, 0.0, 1.0))


class WienerDegradation(eqx.Module):
    x0: Array
    log_p0: Array
    m: Array
    log_s: Array
    log_sigma: Array
    log_tau: Array
    w: Array
    clock: eqx.Module
    horizon: int = eqx.field(static=True)
    obs_weight: float = eqx.field(static=True)

    def __init__(
        self,
        n_groups: int,
        horizon: int,
        clock: str = "arrhenius",
        clock_kwargs: dict | None = None,
        obs_weight: float = 1.0,
        *,
        key=None,
    ):
        self.x0, self.log_p0 = jnp.asarray(1.5), jnp.log(jnp.asarray(0.5))
        self.m, self.log_s = jnp.asarray(1.0), jnp.log(jnp.asarray(0.3))
        self.log_sigma, self.log_tau = jnp.log(jnp.asarray(0.4)), jnp.log(jnp.asarray(0.3))
        self.w = jnp.asarray(N_STAGES - 0.5)
        self.clock = make_clock(clock, n_groups, **(clock_kwargs or {}))
        self.horizon, self.obs_weight = horizon, float(obs_weight)

    def _filter(self, t: Array, y: Array, obs: Array, kappa: Array) -> tuple[Array, Array, Array]:
        """Kalman filter on ``(X, mu)`` over one item's visits -> (mean at last obs, cov, time of last obs, log-lik)."""
        sig2, tau2 = jnp.exp(2 * self.log_sigma), jnp.exp(2 * self.log_tau)
        mean0 = jnp.stack([self.x0, self.m])
        cov0 = jnp.diag(jnp.stack([jnp.exp(2 * self.log_p0), jnp.exp(2 * self.log_s)]))

        def step(carry, inp):
            mean, cov, t_prev, ll = carry
            tk, yk, ok = inp
            dl = kappa * jnp.clip(tk - t_prev, 0.0, None)
            F = jnp.array([[1.0, 0.0], [0.0, 1.0]]).at[0, 1].set(dl)
            mp = F @ mean
            Pp = F @ cov @ F.T + jnp.diag(jnp.stack([sig2 * dl, 0.0]))
            S = Pp[0, 0] + tau2
            K = Pp[:, 0] / S
            r = yk - mp[0]
            mu_new = mp + K * r
            P_new = Pp - jnp.outer(K, Pp[0, :])
            ll_k = -0.5 * (jnp.log(2 * jnp.pi * S) + r**2 / S)
            mean = jnp.where(ok, mu_new, mean)
            cov = jnp.where(ok, P_new, cov)
            t_prev = jnp.where(ok, tk, t_prev)
            return (mean, cov, t_prev, ll + jnp.where(ok, ll_k, 0.0)), None

        (mean, cov, t_last, ll), _ = jax.lax.scan(step, (mean0, cov0, jnp.asarray(0.0), jnp.asarray(0.0)), (t, y, obs))
        return mean, cov, t_last, ll

    def _cdf_at(self, mean: Array, cov: Array, kappa: Array, gap: Array, h: Array) -> Array:
        """CDF of days-left at ``h`` (any shape) for one item; ``gap`` = time from the last labelled visit to now."""
        L = jnp.linalg.cholesky(cov + 1e-6 * jnp.eye(2))
        z = jnp.stack(jnp.meshgrid(jnp.asarray(_GH_X), jnp.asarray(_GH_X), indexing="ij"), -1).reshape(-1, 2)
        wts = jnp.outer(jnp.asarray(_GH_W), jnp.asarray(_GH_W)).reshape(-1)
        nodes = mean[None, :] + z @ L.T  # [N, 2]: (X at last obs, mu)
        sigma = jnp.exp(self.log_sigma)
        u = kappa * (gap + h[..., None])  # clock time since the last labelled visit
        F = inverse_gaussian_cdf(u, self.w - nodes[:, 0], nodes[:, 1], sigma)
        # passage before "now" is impossible (the item was unspoiled at its last visit): condition on it
        F_now = inverse_gaussian_cdf(kappa * gap + 0.0 * h[..., None], self.w - nodes[:, 0], nodes[:, 1], sigma)
        Fc = (F - F_now) / jnp.clip(1.0 - F_now, 1e-6, None)
        return jnp.sum(wts * jnp.clip(Fc, 0.0, 1.0), axis=-1)

    def _per_item(self, batch: Batch):
        kappa = self.clock(batch.temp_k, batch.group)
        y = batch.stage.astype(jnp.float32)
        obs = _observed(batch)
        mean, cov, t_last, ll = jax.vmap(self._filter)(batch.t, y, obs, kappa)
        gap = jnp.clip(batch.t_now - t_last, 0.0, None)
        return kappa, mean, cov, gap, ll

    def loss(self, batch: Batch, key: Array) -> Array:
        kappa, mean, cov, gap, ll = self._per_item(batch)
        lo, hi = _rel_bounds(batch)
        F = jax.vmap(self._cdf_at)(mean, cov, kappa, gap, jnp.stack([lo, hi], -1))
        ev = _interval_prob(F[:, 0], F[:, 1], batch.right_censored)
        return -jnp.mean(ev + self.obs_weight * ll)

    def predict_cdf(self, batch: Batch, key: Array) -> Array:
        kappa, mean, cov, gap, _ = self._per_item(batch)
        h = jnp.broadcast_to(horizon_grid(self.horizon), (batch.batch_size, self.horizon + 1))
        return jax.lax.cummax(jax.vmap(self._cdf_at)(mean, cov, kappa, gap, h), axis=1)
