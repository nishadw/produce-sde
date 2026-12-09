"""Two-process ripening filter (idea D, study 2026-12-08_two-process).

Colour ``C`` and softening ``S`` are separate monotone diffusions, each on its own grid and its own clock:

    dS = k_S e^rho mu_S(S) dt + sqrt(k_S e^rho) sigma_S(S) dW_1      (killed at S = b: spoilage)
    dC = k_C e^rho mu_C(C) dt + sqrt(k_C e^rho) sigma_C(C) dW_2      (reflecting: colour never ends the fruit)

``k_S`` is the (Bayesian) Arrhenius clock; ``k_C = k_S * exp(log_c_ratio - dEa/R (1/T - 1/T_ref))``, so the two
processes can slow by different factors in the cold. The fruit's own speed ``e^rho`` is shared and integrated out
exactly by Gauss-Hermite quadrature: a fruit whose colour moves fast is likely to soften fast. The initial state is a
correlated 2-D Gaussian. Photos are a generative density ``x ~ N(a + W [C, S] + f(C, S), diag s^2)`` of whitened
PCA features (as the 1-D generative emission); labels are never used.

Dynamics are separable, so the joint density ``P[c, s]`` propagates as ``Pc(k_C dt) P Ps(k_S dt)^T``: two small
matrix products instead of one large 2-D operator. Spoilage only depends on ``S``; forecasts push the filtered
``S`` marginal through the 1-D backward-Kolmogorov survival table of ``S``.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..data.collate import Batch
from .clock import R_GAS, make_clock
from .fpt_pde import generator_matrix, reflecting_generator, survival_table
from .grid_filter import _GH_W, _GH_X, Z_MIN, forward_propagator_powers, propagate_time


class GridFilter2D(eqx.Module):
    mu_s_net: eqx.nn.MLP
    sig_s_net: eqx.nn.MLP
    mu_c_net: eqx.nn.MLP
    sig_c_net: eqx.nn.MLP
    clock: Any  # a clock from ripen.models.clock (callable; Bayesian ones have sample / kl)
    log_c_ratio: Array  # colour speed / softening speed at T_ref (log)
    d_ea: Array  # colour activation energy minus softening activation energy, J/mol
    z0: Array  # [5]: mean C, mean S, log sd C, log sd S, atanh corr
    gen_a: Array  # [D]
    gen_w: Array  # [D, 2]: linear read-out of (C, S)
    gen_net: eqx.nn.MLP  # f(C, S): 2 -> D
    gen_logsd: Array  # [D]
    log_frailty_sd: Array
    horizon: int = eqx.field(static=True)
    n_c: int = eqx.field(static=True)
    n_s: int = eqx.field(static=True)
    c_min: float = eqx.field(static=True)
    c_max: float = eqx.field(static=True)
    s_min: float = eqx.field(static=True)
    boundary: float = eqx.field(static=True)
    ds: float = eqx.field(static=True)
    n_pow: int = eqx.field(static=True)
    pde_ds: float = eqx.field(static=True)
    pde_steps: int = eqx.field(static=True)
    mu_max: float = eqx.field(static=True)
    min_sigma: float = eqx.field(static=True)
    sigma_max: float = eqx.field(static=True)
    kappa_max: float = eqx.field(static=True)
    emission_floor: float = eqx.field(static=True)
    frailty: bool = eqx.field(static=True)
    n_frailty_nodes: int = eqx.field(static=True)
    n_clock_samples: int = eqx.field(static=True)
    clock_kl_scale: float = eqx.field(static=True)
    d_ea_sd: float = eqx.field(static=True)
    t_ref_k: float = eqx.field(static=True)

    def __init__(
        self,
        feat_dim: int,
        n_groups: int,
        horizon: int,
        *,
        key,
        width: int = 32,
        clock: str = "bayes_arrhenius",
        clock_kwargs: dict | None = None,
        n_c: int = 24,
        n_s: int = 48,
        c_min: float = -1.0,
        c_max: float = 7.0,
        s_min: float = -1.0,
        boundary: float = 4.0,
        ds: float = 0.02,
        n_pow: int = 11,
        pde_ds: float = 0.02,
        pde_steps: int = 2500,
        mu_max: float = 2.0,
        min_sigma: float = 1e-3,
        sigma_max: float = 1.0,
        kappa_max: float = 2.0,
        emission_floor: float = 1e-4,
        frailty: bool = True,
        frailty_sd: float = 0.2,
        n_frailty_nodes: int = 5,
        n_clock_samples: int = 8,
        clock_kl_scale: float = 1.0 / 300,
        d_ea_sd: float = 20_000.0,
        t_ref_c: float = 20.0,
        **_ignored,
    ):
        ks = jax.random.split(key, 6)
        tanh = jax.nn.tanh
        self.mu_s_net = eqx.nn.MLP(1, "scalar", width, 2, activation=tanh, key=ks[0])
        self.sig_s_net = eqx.nn.MLP(1, "scalar", width, 1, activation=tanh, key=ks[1])
        self.mu_c_net = eqx.nn.MLP(1, "scalar", width, 2, activation=tanh, key=ks[2])
        self.sig_c_net = eqx.nn.MLP(1, "scalar", width, 1, activation=tanh, key=ks[3])
        self.clock = make_clock(clock, n_groups, **(clock_kwargs or {}))
        self.log_c_ratio = jnp.zeros(())
        self.d_ea = jnp.zeros(())
        self.z0 = jnp.asarray([1.0, 1.5, jnp.log(0.5), jnp.log(0.5), 0.3], jnp.float32)
        self.gen_a = jnp.zeros(feat_dim)
        self.gen_w = 0.1 * jax.random.normal(ks[4], (feat_dim, 2))
        net = eqx.nn.MLP(2, feat_dim, width, 1, activation=tanh, key=ks[5])
        self.gen_net = eqx.tree_at(lambda m: m.layers[-1].weight, net, 0.1 * net.layers[-1].weight)
        self.gen_logsd = jnp.zeros(feat_dim)
        self.log_frailty_sd = jnp.log(jnp.asarray(frailty_sd, jnp.float32))
        self.horizon, self.n_c, self.n_s = horizon, int(n_c), int(n_s)
        self.c_min, self.c_max, self.s_min, self.boundary = float(c_min), float(c_max), float(s_min), float(boundary)
        self.ds, self.n_pow, self.pde_ds, self.pde_steps = float(ds), int(n_pow), float(pde_ds), int(pde_steps)
        self.mu_max, self.min_sigma, self.sigma_max, self.kappa_max = mu_max, min_sigma, sigma_max, kappa_max
        self.emission_floor = float(emission_floor)
        self.frailty, self.n_frailty_nodes = bool(frailty), int(n_frailty_nodes)
        self.n_clock_samples, self.clock_kl_scale = int(n_clock_samples), float(clock_kl_scale)
        self.d_ea_sd, self.t_ref_k = float(d_ea_sd), float(t_ref_c) + 273.15

    # ----- dynamics --------------------------------------------------------------------------------------------
    def _mu(self, net, r):
        return self.mu_max * jax.nn.sigmoid(net(jnp.atleast_1d(r)))

    def _sig(self, net, r):
        return self.min_sigma + (self.sigma_max - self.min_sigma) * jax.nn.sigmoid(net(jnp.atleast_1d(r)))

    def clock_pair(self, k_s: Array, temp_k: Array) -> tuple[Array, Array]:
        """``(k_S, k_C)``: softening rate from the clock, colour rate with its own activation energy."""
        k_c = k_s * jnp.exp(self.log_c_ratio - self.d_ea / R_GAS * (1.0 / temp_k - 1.0 / self.t_ref_k))
        return k_s, k_c

    def frailty_nodes(self) -> tuple[Array, Array]:
        if not self.frailty:
            return jnp.zeros(1), jnp.zeros(1)
        x, w = np.polynomial.hermite_e.hermegauss(self.n_frailty_nodes) if self.n_frailty_nodes < len(_GH_X) else (
            _GH_X, _GH_W)  # fmt: skip
        w = w / w.sum()
        return jnp.exp(self.log_frailty_sd) * jnp.asarray(x, jnp.float32), jnp.log(jnp.asarray(w, jnp.float32))

    def operators(self) -> dict:
        mus = lambda r: self._mu(self.mu_s_net, r)  # noqa: E731
        sigs = lambda r: self._sig(self.sig_s_net, r)  # noqa: E731
        mc = lambda r: self._mu(self.mu_c_net, r)  # noqa: E731
        sc = lambda r: self._sig(self.sig_c_net, r)  # noqa: E731
        bnd = jnp.asarray(self.boundary)
        Ls, s_grid, _ = generator_matrix(mus, sigs, bnd, self.s_min, self.n_s)
        Lc, c_grid, _ = reflecting_generator(mc, sc, self.c_min, self.c_max, self.n_c)
        S, _ = survival_table(mus, sigs, bnd, self.s_min, self.n_s, self.pde_ds, self.pde_steps)
        cc, ss = jnp.meshgrid(c_grid, s_grid, indexing="ij")
        f = jax.vmap(jax.vmap(lambda c, s: self.gen_net(jnp.stack([c, s]))))(cc, ss)  # [Nc, Ns, D]
        mean = self.gen_a + cc[..., None] * self.gen_w[:, 0] + ss[..., None] * self.gen_w[:, 1] + f
        mean = mean.at[:, -1].set(mean[:, -2])  # the cemetery looks like the boundary
        return {
            "c": c_grid,
            "s": s_grid,
            "pc": forward_propagator_powers(Lc, self.ds, self.n_pow),
            "ps": forward_propagator_powers(Ls, self.ds, self.n_pow),
            "S": S,
            "mean": mean,
        }

    def initial_density(self, c_grid: Array, s_grid: Array) -> Array:
        mc, ms, lsc, lss, araw = self.z0
        rho = jnp.tanh(araw)
        zc = (c_grid[:, None] - mc) / jnp.exp(lsc)
        zs = (s_grid[None, :] - ms) / jnp.exp(lss)
        p = jnp.exp(-0.5 * (zc**2 - 2 * rho * zc * zs + zs**2) / (1 - rho**2))
        p = p.at[:, -1].set(0.0)
        return p / jnp.sum(p)

    def propagate(self, ops: dict, p: Array, s_c: Array, s_s: Array) -> Array:
        """Joint density after physiological durations ``s_c`` (colour) and ``s_s`` (softening)."""
        q = propagate_time(ops["pc"], p, s_c / self.ds)  # columns of P: colour
        return propagate_time(ops["ps"], q.T, s_s / self.ds).T  # rows of P: softening (cemetery = last column)

    def photo_logpdf(self, x: Array, mean: Array) -> Array:
        sd = 0.05 + jnp.exp(self.gen_logsd)
        z = (x - mean) / sd
        return -0.5 * jnp.sum(z**2, -1) - jnp.sum(jnp.log(sd)) - 0.5 * x.shape[-1] * jnp.log(2 * jnp.pi)

    # ----- one item, one clock, one speed -----------------------------------------------------------------------
    def _filter(self, ops, k_s, k_c, t, feat, visible, spoil_lo, spoil_hi, right_censored):
        p0 = self.initial_density(ops["c"], ops["s"])
        live_col = jnp.ones(self.n_s).at[-1].set(0.0)
        cem_col = 1.0 - live_col

        def step(carry, inp):
            p, logz, t_prev = carry
            tk, fk, vis = inp
            dead = (~right_censored) & (tk >= spoil_hi - 1e-6)
            alive = (tk <= spoil_lo + 1e-6) & ~dead
            dt = jnp.clip(tk - t_prev, 0.0, None)
            s_step = jnp.where(dead & (k_s * dt / self.ds < 1.0), self.ds, k_s * dt)
            p_prop = self.propagate(ops, p, k_c * dt, s_step)
            present = jnp.any(fk != 0)
            lp = self.photo_logpdf(fk, ops["mean"])
            c = jnp.max(lp)
            e = jnp.where(present, jnp.exp(lp - c), 1.0) + self.emission_floor
            e = jnp.where(alive, e * live_col[None], e)
            e = jnp.where(dead, e * cem_col[None], e)
            p_new = p_prop * e
            z = jnp.sum(p_new)
            ok = vis & (z > Z_MIN)  # hidden steps divide by 1 (see GridFilter._filter: 1/z^2 overflow -> NaN)
            p_new = jnp.where(ok, p_new / jnp.where(ok, z, 1.0), p_prop)
            dz = jnp.log(jnp.where(ok, z, Z_MIN)) + jnp.where(present, c, 0.0)
            return (jnp.where(vis, p_new, p), jnp.where(vis, logz + dz, logz), jnp.where(vis, tk, t_prev)), None

        # recompute each step on the backward pass: storing every matrix-power intermediate of every visit, fruit and
        # speed node took ~30 GB and 300 s per step on CPU (40 x 80 grid)
        (p, logz, t_last), _ = jax.lax.scan(jax.checkpoint(step), (p0, jnp.zeros(()), t[0]), (t, feat, visible))
        ms = jnp.sum(p, axis=0)  # softening marginal; spoilage only depends on S
        ps = ops["ps"]
        m_lo = propagate_time(ps, ms, k_s * jnp.clip(spoil_lo - t_last, 0.0, None) / self.ds)
        s_lo = jnp.sum(m_lo[:-1])
        x_hi = jnp.where(spoil_hi - spoil_lo < 1e-6, 1.0, k_s * jnp.clip(spoil_hi - spoil_lo, 0.0, None) / self.ds)
        killed = propagate_time(ps, m_lo.at[-1].set(0.0), x_hi)[-1]
        consumed_dead = (~right_censored) & (t_last >= spoil_hi - 1e-6)
        term = jnp.where(right_censored, jnp.log(jnp.maximum(s_lo, 1e-20)), jnp.log(jnp.maximum(killed, 1e-20)))
        logz = logz + jnp.where(consumed_dead, 0.0, term)
        live = ms.at[-1].set(0.0)
        joint = p.at[:, -1].set(0.0)
        return logz, live / jnp.maximum(jnp.sum(live), 1e-20), joint / jnp.maximum(jnp.sum(joint), 1e-20)

    def _filter_nodes(self, ops, kappa, batch, lo, hi, rc):
        rho, _ = self.frailty_nodes()
        k_s, k_c = self.clock_pair(kappa, batch.temp_k)

        def one_node(r):
            a = jnp.clip(k_s * jnp.exp(r), 1e-3, self.kappa_max)
            b = jnp.clip(k_c * jnp.exp(r), 1e-3, self.kappa_max)
            return jax.vmap(lambda *z: self._filter(ops, *z))(a, b, batch.t, batch.feat, batch.visible, lo, hi, rc)

        return jax.vmap(one_node)(rho)

    def rates(self, batch: Batch, key: Array, n: int) -> Array:
        if hasattr(self.clock, "sample"):
            k = self.clock.sample(key, n, batch.temp_k, batch.group)
        else:
            k = jnp.broadcast_to(self.clock(batch.temp_k, batch.group)[None], (n, batch.batch_size))
        return jnp.clip(k, 1e-3, self.kappa_max)

    # ----- interface -------------------------------------------------------------------------------------------
    def loss(self, batch: Batch, key: Array) -> Array:
        ops = self.operators()
        kappa = self.rates(batch, key, 1)[0]
        ll, _, _ = self._filter_nodes(ops, kappa, batch, batch.spoil_lo, batch.spoil_hi, batch.right_censored)
        _, logw = self.frailty_nodes()
        loss = -jnp.mean(jax.nn.logsumexp(ll + logw[:, None], axis=0))
        loss = loss + self.clock_kl_scale * 0.5 * (self.d_ea / self.d_ea_sd) ** 2  # prior: dEa ~ N(0, sd^2)
        if hasattr(self.clock, "kl"):
            loss = loss + self.clock_kl_scale * self.clock.kl()
        return loss

    def _forecast(self, ops, kappa, batch):
        far = jnp.full_like(kappa, 1e6)
        logz, live, _ = self._filter_nodes(ops, kappa, batch, batch.t_now, far, jnp.ones_like(kappa, bool))
        rho, logw = self.frailty_nodes()
        post = jax.nn.softmax(logz + logw[:, None], axis=0)
        S = ops["S"]
        h = jnp.arange(self.horizon + 1, dtype=jnp.float32)
        ka = jnp.clip(kappa[None, :] * jnp.exp(rho)[:, None], 1e-3, self.kappa_max)
        x = jnp.clip(ka[..., None] * h / self.pde_ds, 0.0, S.shape[0] - 1.0)
        k0 = jnp.floor(x).astype(jnp.int32)
        k1 = jnp.minimum(k0 + 1, S.shape[0] - 1)
        w = x - k0
        rows = (1.0 - w)[..., None] * S[k0] + w[..., None] * S[k1]
        surv = jnp.einsum("jbhn,jbn->jbh", rows, live)
        return 1.0 - jnp.einsum("jb,jbh->bh", post, surv)

    def filtered_state(self, batch: Batch) -> tuple[dict, Array, Array, Array]:
        """At the last visible photo, posterior-mean clock: ``(ops, rho nodes [J], speed posterior [J, B], joint live
        densities [J, B, Nc, Ns])``. The starting point for storage-schedule planning (:mod:`ripen.control`)."""
        ops = self.operators()
        kappa = jnp.clip(self.clock(batch.temp_k, batch.group), 1e-3, self.kappa_max)
        far = jnp.full_like(kappa, 1e6)
        logz, _, joint = self._filter_nodes(ops, kappa, batch, batch.t_now, far, jnp.ones_like(kappa, bool))
        rho, logw = self.frailty_nodes()
        return ops, rho, jax.nn.softmax(logz + logw[:, None], axis=0), joint

    def predict_cdf(self, batch: Batch, key: Array) -> Array:
        ops = self.operators()
        n = self.n_clock_samples if hasattr(self.clock, "sample") else 1
        kap = self.rates(batch, key, n)
        return jnp.mean(jax.lax.map(lambda k: self._forecast(ops, k, batch), kap), axis=0)
