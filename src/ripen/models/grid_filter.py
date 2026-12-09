"""Exact inference for the progression coordinate: a grid filter (continuous-state HMM) on the 1-D diffusion.

The progression ``R`` follows ``dR = mu(R) ds + sigma(R) dW`` in physiological time ``s = kappa t`` and is killed at
the boundary ``b``. Instead of a sampled, amortised posterior (the latent-SDE ELBO) the density of ``R`` is carried on
a grid and propagated exactly (up to discretisation) between visits with the forward Kolmogorov (Fokker-Planck)
operator, the transpose of the generator used for the survival table:

    p_{k+1} = exp(kappa dt_k L^T) p_k           (last grid node = cemetery, collects killed mass)
    p_k <- p_k * e_k(r),  Z_k = sum p_k,  log L += log Z_k   (emission of what was observed at visit k)

Emissions: a photo gives ``e(r) = sum_k q_k(x) P(stage=k | r)`` with ``q(x)`` a learned soft stage (a hybrid
DNN-HMM emission); an ordinal stage label gives ``P(stage | r)``; "known unspoiled at t" zeroes the cemetery and
"known spoiled at t" keeps only the cemetery. The marginal log-likelihood is the sum of the ``log Z_k``: no
variational gap, no Monte Carlo. Forecasting integrates the survival table against the filtered density.

Restored from commit fa8c547^ (``fpt_filter``) and extended for the 2026-12 studies:

* ``use_stages=False`` + ``aux_stage_weight``: stage labels never enter the filter; they supervise the photo
  emission's soft stage ``q(x)`` by cross-entropy, so training and forecasting see the same evidence (photos only).
  With ``use_stages=True`` labels are emissions in training; ``stages_at_test`` decides whether forecasts see them.
* ``frailty=True``: each fruit runs on its own clock ``kappa e^rho``, ``rho ~ N(0, s^2)``, ``s`` learned. The
  likelihood integrates ``rho`` out by Gauss-Hermite quadrature (``n_frailty_nodes``); the forecast weights each node
  by its posterior given the visible photos. Exact Bayesian inference over the fruit's speed.
* ``clock="bayes_arrhenius"``: one clock draw per training batch plus ``clock_kl_scale * KL``; forecasts average
  ``n_clock_samples`` draws.
* :meth:`log_evidence` returns ``log p(visible photos | kappa)`` for given clock rates: the temperature-inference
  study inverts it over temperature.

Propagation over an arbitrary physiological duration uses binary decomposition of ``floor(s / ds)`` over precomputed
powers ``P^(2^j)`` of the one-step propagator, then linear interpolation to the next step.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..data.collate import Batch
from ..data.schema import N_STAGES
from .clock import make_clock
from .encoders import VisitEncoder
from .fpt_pde import generator_matrix, survival_table
from .heads import OrdinalHead

Z_MIN = 1e-15  # smallest per-visit normaliser treated as informative (see GridFilter._filter)
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(15)  # probabilists' Hermite: E[f(Z)], Z ~ N(0, 1)


def forward_propagator_powers(L: Array, ds: float, n_pow: int) -> Array:
    """``[n_pow, N, N]``: ``P^(2^j)`` for ``j = 0..n_pow-1`` with ``P = expm(ds L^T)`` (Crank-Nicolson approximant).

    ``L`` is the discrete backward generator with the absorbing boundary row zeroed; its transpose conserves
    total mass and accumulates killed mass in the last node.
    """
    n = L.shape[0]
    lt = L.T
    eye = jnp.eye(n)
    # Crank-Nicolson is formally non-monotone for sigma^2 ds / h^2 > 2 (sigma >= 0.4 at N=160, ds=0.02), but on the
    # densities that occur (initial Gaussian, hard emissions) no node went negative in the verifier's sweeps; the clip
    # in `propagate` is a safeguard, not a correction.
    p1 = jnp.linalg.solve(eye - 0.5 * ds * lt, eye + 0.5 * ds * lt)

    def square(p, _):
        return p @ p, p

    _, pows = jax.lax.scan(square, p1, None, length=n_pow)
    return pows


def propagate(pows: Array, p: Array, n_steps: Array) -> Array:
    """Apply ``P^n_steps`` to the density ``p`` by binary decomposition (``n_steps`` a traced int)."""
    n_pow = pows.shape[0]
    n_steps = jnp.clip(n_steps, 0, 2**n_pow - 1)

    def body(carry, j):
        q, n = carry
        bit = (n >> j) & 1
        q = jnp.where(bit == 1, pows[j] @ q, q)
        return (q, n), None

    (q, _), _ = jax.lax.scan(body, (p, n_steps), jnp.arange(n_pow))
    return jnp.clip(q, 0.0, None)


def propagate_time(pows: Array, p: Array, s_over_ds: Array) -> Array:
    """Propagate by a real physiological duration ``s`` (given as ``s / ds``): integer steps by binary
    decomposition, then linear interpolation to the next step, so the result is differentiable in ``s`` (and hence
    in the clock rate)."""
    x = jnp.clip(s_over_ds, 0.0, 2 ** pows.shape[0] - 1.0)
    n = jnp.floor(x).astype(jnp.int32)
    w = x - n
    q = propagate(pows, p, n)
    q1 = jnp.clip(pows[0] @ q, 0.0, None)
    return (1.0 - w) * q + w * q1


class GridFilter(eqx.Module):
    prior_r: eqx.nn.MLP | None
    log_sigma_r: eqx.nn.MLP | Array
    head: OrdinalHead
    clock: eqx.Module
    emission: eqx.nn.MLP | None  # photo features -> logits over N_STAGES (soft stage), None if no images
    visit_enc: VisitEncoder | None
    mod_nets: list | None  # continuous emissions: one MLP per "net" block, features -> (mu, raw sigma) on R
    mod_scalar: Array | None  # [n_scalar, 3]: (a, log b, log s) of log x ~ N(a - b R, s^2) per "scalar" block
    gen_ab: Array | None  # generative photo emission: [2, D] (a, b) of the mean a + b R + f(R)
    gen_net: eqx.nn.MLP | None  # f(R): R -> D, the nonlinear part of the photo's predicted features
    gen_logsd: Array | None  # [D] log spread of each (whitened) feature around its prediction
    z0_mean: Array
    z0_logstd: Array
    log_frailty_sd: Array
    horizon: int = eqx.field(static=True)
    drift_kind: str = eqx.field(static=True)
    sigma_kind: str = eqx.field(static=True)
    monotone_drift: bool = eqx.field(static=True)
    min_sigma: float = eqx.field(static=True)
    sigma_max: float = eqx.field(static=True)
    mu_max: float = eqx.field(static=True)
    kappa_max: float = eqx.field(static=True)
    use_images: bool = eqx.field(static=True)
    use_stages: bool = eqx.field(static=True)
    stages_at_test: bool = eqx.field(static=True)
    aux_stage_weight: float = eqx.field(static=True)
    n_grid: int = eqx.field(static=True)
    r_min: float = eqx.field(static=True)
    ds: float = eqx.field(static=True)
    n_pow: int = eqx.field(static=True)
    pde_ds: float = eqx.field(static=True)
    pde_steps: int = eqx.field(static=True)
    emission_floor: float = eqx.field(static=True)
    image_emission: str = eqx.field(static=True)
    emission_kind: str = eqx.field(static=True)  # "stage" | "continuous" (Gaussian on R) | "generative" (p(x | R))
    modalities: tuple | None = eqx.field(static=True)  # ((kind, dim), ...) feature blocks; None: one photo block
    emission_sd_max: float | None = eqx.field(static=True)  # cap on a continuous emission's spread (None: no cap)
    frailty: bool = eqx.field(static=True)
    n_frailty_nodes: int = eqx.field(static=True)
    n_clock_samples: int = eqx.field(static=True)
    clock_kl_scale: float = eqx.field(static=True)

    def __init__(
        self,
        feat_dim: int,
        n_groups: int,
        horizon: int,
        *,
        key,
        use_images: bool = True,
        use_stages: bool = False,
        stages_at_test: bool = False,
        aux_stage_weight: float = 1.0,
        drift_kind: str = "mlp",
        sigma_kind: str = "mlp",
        monotone_drift: bool = True,
        width: int = 32,
        clock: str = "arrhenius",
        clock_kwargs: dict | None = None,
        fixed_thresholds: bool = False,
        link_scale: float = 0.5,
        learn_link_scale: bool = True,
        min_sigma: float = 1e-3,
        sigma_max: float = 1.0,
        mu_max: float = 2.0,
        kappa_max: float = 2.0,
        init_sigma: float = 0.3,
        z0_mean: float = 1.5,
        z0_std: float = 0.5,
        n_grid: int = 160,
        r_min: float = -1.0,
        ds: float = 0.02,
        n_pow: int = 13,
        pde_ds: float = 0.02,
        pde_steps: int = 2500,
        emission_width: int = 64,
        visit_dim: int = 32,
        emission_floor: float = 1e-4,
        image_emission: str = "always",
        emission: str = "stage",
        modalities: list | None = None,
        emission_sd_max: float | None = None,
        frailty: bool = False,
        frailty_sd: float = 0.2,
        n_frailty_nodes: int = 7,
        n_clock_samples: int = 8,
        clock_kl_scale: float = 1.0 / 300,
    ):
        if not (use_images or use_stages):
            raise ValueError("need images or stages")
        if image_emission not in ("always", "unlabelled_only"):
            raise ValueError(image_emission)
        if emission not in ("stage", "continuous", "generative"):
            raise ValueError(emission)
        if modalities is not None and emission != "continuous":
            raise ValueError("feature blocks (modalities) need emission='continuous'")
        if modalities is not None:
            kinds = [k for k, _ in modalities]
            if any(k not in ("net", "skip", "scalar") for k in kinds) or "net" not in kinds:
                raise ValueError(f"modalities: kinds are net / skip / scalar with at least one net, got {kinds}")
            if sum(int(d) for _, d in modalities) != feat_dim:
                raise ValueError(f"modalities cover {sum(int(d) for _, d in modalities)} features, data has {feat_dim}")
        if n_frailty_nodes > len(_GH_X):
            raise ValueError(f"n_frailty_nodes <= {len(_GH_X)}")
        ks = jax.random.split(key, 4)
        tanh = jax.nn.tanh
        self.horizon, self.drift_kind, self.sigma_kind, self.monotone_drift = (
            horizon,
            drift_kind,
            sigma_kind,
            monotone_drift,
        )
        self.min_sigma, self.sigma_max, self.mu_max, self.kappa_max = min_sigma, sigma_max, mu_max, kappa_max
        self.use_images, self.use_stages, self.stages_at_test = use_images, use_stages, stages_at_test
        self.aux_stage_weight = float(aux_stage_weight)
        self.n_grid, self.r_min, self.ds, self.n_pow = n_grid, r_min, ds, n_pow
        self.pde_ds, self.pde_steps = pde_ds, pde_steps
        self.emission_floor, self.image_emission = emission_floor, image_emission
        self.frailty, self.n_frailty_nodes = frailty, int(n_frailty_nodes)
        self.n_clock_samples, self.clock_kl_scale = int(n_clock_samples), float(clock_kl_scale)
        self.log_frailty_sd = jnp.log(jnp.asarray(frailty_sd, jnp.float32))
        self.prior_r = None if drift_kind == "linear" else eqx.nn.MLP(1, "scalar", width, 2, activation=tanh, key=ks[0])
        if sigma_kind == "const":
            self.log_sigma_r = jnp.log(jnp.asarray(init_sigma, jnp.float32))
        else:
            self.log_sigma_r = eqx.nn.MLP(1, "scalar", width, 1, activation=tanh, key=ks[1])
        self.head = OrdinalHead(fixed=fixed_thresholds, link_scale=link_scale, learn_scale=learn_link_scale)
        self.clock = make_clock(clock, n_groups, **(clock_kwargs or {}))
        self.emission_kind = emission
        self.emission_sd_max = None if emission_sd_max is None else float(emission_sd_max)
        self.modalities = None if modalities is None else tuple((str(k), int(d)) for k, d in modalities)
        self.mod_nets, self.mod_scalar = None, None
        if use_images and emission == "stage":
            self.visit_enc = VisitEncoder(feat_dim, visit_dim, True, False, key=ks[2])
            self.emission = eqx.nn.MLP(visit_dim, N_STAGES, emission_width, 1, activation=jax.nn.gelu, key=ks[3])
        else:
            self.visit_enc, self.emission = None, None
        if use_images and emission == "continuous":
            dims = [d for k, d in self.modalities if k == "net"] if self.modalities else [feat_dim]
            nk = jax.random.split(ks[3], len(dims))
            self.mod_nets = [
                eqx.nn.MLP(d, 2, emission_width, 1, activation=jax.nn.gelu, key=k)
                for d, k in zip(dims, nk, strict=True)
            ]
            n_sc = sum(k == "scalar" for k, _ in (self.modalities or ()))
            if n_sc:  # a = log 10, b = 0.5, s = 0.5: a measured quantity falling as R rises (firmness)
                self.mod_scalar = jnp.tile(
                    jnp.asarray([[jnp.log(10.0), jnp.log(0.5), jnp.log(0.5)]], jnp.float32), (n_sc, 1)
                )
        self.gen_ab, self.gen_net, self.gen_logsd = None, None, None
        if use_images and emission == "generative":  # x ~ N(a + b R + f(R), diag s^2) on whitened PCA features
            kg = jax.random.split(ks[3], 2)
            self.gen_ab = jnp.stack([jnp.zeros(feat_dim), 0.1 * jax.random.normal(kg[0], (feat_dim,))])
            self.gen_net = eqx.nn.MLP(1, feat_dim, width, 1, activation=tanh, key=kg[1])
            w_last = 0.1 * self.gen_net.layers[-1].weight  # start near the linear part a + b R
            self.gen_net = eqx.tree_at(lambda m: m.layers[-1].weight, self.gen_net, w_last)
            self.gen_logsd = jnp.zeros(feat_dim)
        self.z0_mean = jnp.asarray(z0_mean, jnp.float32)
        self.z0_logstd = jnp.log(jnp.asarray(z0_std, jnp.float32))

    # ----- dynamics --------------------------------------------------------------------------------------------
    def mu_r(self, r: Array) -> Array:
        if self.drift_kind == "linear":
            return jnp.ones_like(r)
        raw = self.prior_r(jnp.atleast_1d(r))
        return self.mu_max * (jax.nn.sigmoid(raw) if self.monotone_drift else jnp.tanh(raw))

    def sigma_r(self, r: Array) -> Array:
        if self.sigma_kind == "const":
            return jnp.clip(jnp.exp(self.log_sigma_r), self.min_sigma, self.sigma_max) * jnp.ones_like(r)
        return self.min_sigma + (self.sigma_max - self.min_sigma) * jax.nn.sigmoid(self.log_sigma_r(jnp.atleast_1d(r)))

    def rate(self, batch: Batch) -> Array:
        """Posterior-mean clock rate of each item's storage condition, ``[B]``."""
        return jnp.clip(self.clock(batch.temp_k, batch.group), 1e-3, self.kappa_max)

    def rates(self, batch: Batch, key: Array, n: int) -> Array:
        """``[n, B]`` clock rates: draws from a Bayesian clock, else the point clock repeated."""
        if hasattr(self.clock, "sample"):
            k = self.clock.sample(key, n, batch.temp_k, batch.group)
        else:
            k = jnp.broadcast_to(self.clock(batch.temp_k, batch.group)[None], (n, batch.batch_size))
        return jnp.clip(k, 1e-3, self.kappa_max)

    def frailty_nodes(self) -> tuple[Array, Array]:
        """``(rho nodes [J], log weights [J])``; one node at 0 with weight 1 when frailty is off."""
        if not self.frailty:
            return jnp.zeros(1), jnp.zeros(1)
        x, w = _GH_X, _GH_W
        if self.n_frailty_nodes < len(x):  # fewer nodes: a fresh rule of that order
            x, w = np.polynomial.hermite_e.hermegauss(self.n_frailty_nodes)
        w = w / w.sum()
        return jnp.exp(self.log_frailty_sd) * jnp.asarray(x, jnp.float32), jnp.log(jnp.asarray(w, jnp.float32))

    def operators(self) -> tuple[Array, Array, Array, Array]:
        """``(r_grid, forward propagator powers, survival table, L)`` for the current parameters."""
        L, r_grid, _ = generator_matrix(self.mu_r, self.sigma_r, self.head.boundary, self.r_min, self.n_grid)
        pows = forward_propagator_powers(L, self.ds, self.n_pow)
        S, _ = survival_table(
            self.mu_r, self.sigma_r, self.head.boundary, self.r_min, self.n_grid, self.pde_ds, self.pde_steps
        )
        return r_grid, pows, S, L

    def initial_density(self, r_grid: Array) -> Array:
        std = jnp.exp(self.z0_logstd)
        p = jnp.exp(-0.5 * ((r_grid - self.z0_mean) / std) ** 2).at[-1].set(0.0)
        return p / jnp.sum(p)

    # ----- emissions -------------------------------------------------------------------------------------------
    def stage_emission(self, r_grid: Array) -> Array:
        """``[N_STAGES, N]``: P(stage = k | r) on live nodes; the cemetery node emits only stage K."""
        e = jnp.exp(jax.vmap(self.head.log_probs)(r_grid)).T  # [K, N]
        return e.at[:, -1].set(0.0).at[N_STAGES - 1, -1].set(1.0)

    def soft_stage_logits(self, feat: Array) -> Array:
        """``[K]`` logits of the photo's soft stage ``q(x)``."""
        return self.emission(self.visit_enc(feat, jnp.asarray(0)))

    def blocks(self) -> list[tuple[str, int, int, int]]:
        """``(kind, start, dim, index among blocks of that kind)`` of the feature layout."""
        if self.modalities is None:
            return [("net", 0, -1, 0)]  # -1: the whole feature vector, always present
        out, start, count = [], 0, {"net": 0, "scalar": 0, "skip": 0}
        for k, d in self.modalities:
            out.append((k, start, d, count[k]))
            start, count[k] = start + d, count[k] + 1
        return out

    def net_params(self, j: int, x: Array) -> tuple[Array, Array]:
        """Continuous emission of net block ``j``: the (mu, sigma) on R its features point to."""
        out = self.mod_nets[j](x)
        if self.emission_sd_max is None:
            return out[0], 0.05 + jax.nn.softplus(out[1])
        return out[0], 0.05 + (self.emission_sd_max - 0.05) * jax.nn.sigmoid(out[1])

    def photo_mean(self, r: Array) -> Array:
        """``[len(r), D]``: the photo features the generative emission predicts at ripeness ``r``."""
        assert self.gen_ab is not None and self.gen_net is not None, "photo_mean needs emission='generative'"
        a, b = self.gen_ab
        net = self.gen_net
        f = jax.vmap(lambda ri: net(ri[None]))(r)
        return a[None] + b[None] * r[:, None] + f

    def photo_sd(self) -> Array:
        assert self.gen_logsd is not None, "photo_sd needs emission='generative'"
        return 0.05 + jnp.exp(self.gen_logsd)

    def photo_logpdf(self, x: Array, r: Array, mean: Array | None = None) -> Array:
        """``[len(r)]``: log N(x; photo_mean(r), diag sd^2), a normalised density of the photo features ``x``."""
        m = self.photo_mean(r) if mean is None else mean
        sd = self.photo_sd()
        z = (x[None] - m) / sd[None]
        return -0.5 * jnp.sum(z**2, axis=-1) - jnp.sum(jnp.log(sd)) - 0.5 * x.shape[-1] * jnp.log(2 * jnp.pi)

    def scalar_emission(self, j: int, x: Array, r: Array) -> Array:
        """Scalar block ``j`` (e.g. firmness): log x ~ N(a - b r, s^2), b > 0, as a function of r (max 1)."""
        a, log_b, log_s = self.mod_scalar[j]
        y = jnp.log(jnp.maximum(x, 1e-6))
        return jnp.exp(-0.5 * ((y - (a - jnp.exp(log_b) * r)) / jnp.exp(log_s)) ** 2)

    def filter_ops(self, r_grid: Array, pows: Array) -> tuple:
        """What the filter needs besides the data: ``(r_grid, pows, P(stage | r), predicted photo means or None)``."""
        gen_mean = self.photo_mean(r_grid) if (self.use_images and self.emission_kind == "generative") else None
        return r_grid, pows, self.stage_emission(r_grid), gen_mean

    def visit_emission(self, r_grid: Array, e_stage: Array, stage: Array, feat: Array, alive: Array,
                       dead: Array, gen_mean: Array | None = None) -> tuple[Array, Array]:  # fmt: skip
        """``(emission vector over the grid, log scale)`` for one visit (stage 0 = unlabelled or hidden).

        The true emission is ``e * exp(log scale)``: a generative photo density is carried in log space and rescaled
        to a maximum of 1, and its scale is added back to the log-likelihood by the filter."""
        n = e_stage.shape[1]
        e = jnp.ones(n)
        log_c = jnp.zeros(())
        e = jnp.where(stage > 0, e_stage[jnp.clip(stage - 1, 0, N_STAGES - 1)], e)
        if self.use_images and self.emission_kind == "generative":
            present = jnp.any(feat != 0)
            lp = self.photo_logpdf(feat, r_grid, gen_mean)
            lp = lp.at[-1].set(lp[-2])  # the cemetery looks like the boundary
            c = jnp.max(lp)
            e = jnp.where(present, e * jnp.exp(lp - c), e)
            log_c = jnp.where(present, c, 0.0)
        elif self.use_images and self.emission_kind == "continuous":
            for kind, start, dim, j in self.blocks():
                if kind == "skip":
                    continue
                x = feat if dim < 0 else feat[start : start + dim]
                present = jnp.asarray(True) if dim < 0 else jnp.any(x != 0)
                if kind == "net":
                    mu, sd = self.net_params(j, x)
                    e_j = jnp.exp(-0.5 * ((r_grid - mu) / sd) ** 2)
                else:
                    e_j = self.scalar_emission(j, x[0], r_grid)
                e = jnp.where(present, e * e_j, e)
        elif self.use_images:
            e_img = jax.nn.softmax(self.soft_stage_logits(feat)) @ e_stage
            use_img = jnp.asarray(True) if self.image_emission == "always" else (stage == 0)
            e = jnp.where(use_img, e * e_img, e)
        cem = jnp.zeros(n).at[-1].set(1.0)
        e = e + self.emission_floor  # label / photo noise floor: no visit can zero the whole density on its own
        e = jnp.where(alive, e * (1.0 - cem), e)
        return jnp.where(dead, e * cem, e), log_c

    # ----- one item, one clock ---------------------------------------------------------------------------------
    def _filter(self, r_grid, pows, e_stage, gen_mean, kappa, t, stage, feat, visible, spoil_lo, spoil_hi,
                right_censored, p0=None):  # fmt: skip
        """Returns ``(log-likelihood, filtered live density at the last visible visit)``. ``p0`` overrides the
        initial density (the adjoint test differentiates the likelihood with respect to it)."""
        p0 = (self.initial_density(r_grid) if p0 is None else p0).astype(pows.dtype)
        t = t.astype(pows.dtype)

        def step(carry, inp):
            p, logz, t_prev = carry
            tk, sk, fk, vis = inp
            dead = (~right_censored) & (tk >= spoil_hi - 1e-6)
            alive = (tk <= spoil_lo + 1e-6) & ~dead
            x = kappa * jnp.clip(tk - t_prev, 0.0, None) / self.ds
            x = jnp.where(dead & (x < 1.0), 1.0, x)  # a spoiled visit needs at least one step of killing
            p_prop = propagate_time(pows, p, x)
            e, log_c = self.visit_emission(r_grid, e_stage, sk, fk, alive, dead, gen_mean)
            p_new = p_prop * e
            z = jnp.sum(p_new)
            # visible and not collapsed. Hidden steps are computed and discarded by `where(vis, ...)`; their density can
            # be ~all spoiled (z ~ 1e-19), and the backward pass of p / z (a 1/z^2 factor) then overflows float32:
            # 0 * inf = NaN in the gradient although the likelihood is finite. Hidden steps divide by 1 instead, and a
            # visible z below Z_MIN (1/z^2 <= 1e30) counts as a total collapse: keep the density, pay the floor.
            ok = vis & (z > Z_MIN)
            p_new = jnp.where(ok, p_new / jnp.where(ok, z, 1.0), p_prop)
            return (
                jnp.where(vis, p_new, p),
                jnp.where(vis, logz + jnp.log(jnp.where(ok, z, Z_MIN)) + log_c, logz),
                jnp.where(vis, tk, t_prev),
            ), None

        (p, logz, t_last), _ = jax.lax.scan(step, (p0, jnp.zeros((), pows.dtype), t[0]), (t, stage, feat, visible))
        # censoring observation beyond the last visible visit: survive to lo, then (cross by hi | right-censored)
        p_lo = propagate_time(pows, p, kappa * jnp.clip(spoil_lo - t_last, 0.0, None) / self.ds)
        s_lo = jnp.sum(p_lo[:-1])
        x_hi = kappa * jnp.clip(spoil_hi - spoil_lo, 0.0, None) / self.ds
        x_hi = jnp.where(spoil_hi - spoil_lo < 1e-6, 1.0, x_hi)  # zero-width interval: one propagation step
        killed = jnp.sum(propagate_time(pows, p_lo.at[-1].set(0.0), x_hi)[-1])
        consumed_dead = (~right_censored) & (t_last >= spoil_hi - 1e-6)
        term = jnp.where(right_censored, jnp.log(jnp.maximum(s_lo, 1e-20)), jnp.log(jnp.maximum(killed, 1e-20)))
        logz = logz + jnp.where(consumed_dead, 0.0, term)
        live = p.at[-1].set(0.0)
        return logz, live / jnp.maximum(jnp.sum(live), 1e-20)

    def _filter_nodes(self, ops, kappa, stage, batch, lo, hi, rc):
        """Every item under every frailty node: ``(log-lik [J, B], live densities [J, B, N])``."""
        r_grid, pows, e_stage, gen_mean = ops
        rho, _ = self.frailty_nodes()

        def one_node(r):
            ka = jnp.clip(kappa * jnp.exp(r), 1e-3, self.kappa_max)

            def one(k, t, s, f, v, a, b, c):
                return self._filter(r_grid, pows, e_stage, gen_mean, k, t, s, f, v, a, b, c)

            return jax.vmap(one)(ka, batch.t, stage, batch.feat, batch.visible, lo, hi, rc)

        return jax.vmap(one_node)(rho)

    # ----- interface -------------------------------------------------------------------------------------------
    def loss(self, batch: Batch, key: Array) -> Array:
        r_grid, pows, _, _ = self.operators()
        ops = self.filter_ops(r_grid, pows)
        kappa = self.rates(batch, key, 1)[0]
        stage = batch.stage if self.use_stages else jnp.zeros_like(batch.stage)
        ll, _ = self._filter_nodes(ops, kappa, stage, batch, batch.spoil_lo, batch.spoil_hi, batch.right_censored)
        _, logw = self.frailty_nodes()
        ll = jax.nn.logsumexp(ll + logw[:, None], axis=0)  # integrate the fruit's speed out exactly
        loss = -jnp.mean(ll)
        if self.use_images and self.aux_stage_weight > 0 and self.emission_kind == "continuous":
            # labels teach the first net block's ripeness read-out mu: -log P(stage | R = mu); never filtered on
            _, start, dim, _ = next(b for b in self.blocks() if b[0] == "net")
            x = batch.feat if dim < 0 else batch.feat[..., start : start + dim]
            mu = jax.vmap(jax.vmap(lambda v: self.net_params(0, v)[0]))(x)  # [B, V]
            present = jnp.ones_like(batch.visible) if dim < 0 else jnp.any(x != 0, axis=-1)
            lab = batch.visible & (batch.stage > 0) & present
            ce = -self.head.log_prob(mu, batch.stage)
            loss = loss + self.aux_stage_weight * jnp.sum(jnp.where(lab, ce, 0.0)) / jnp.maximum(jnp.sum(lab), 1)
        elif self.use_images and self.aux_stage_weight > 0 and self.emission_kind == "stage":  # labels teach q(x)
            logits = jax.vmap(jax.vmap(self.soft_stage_logits))(batch.feat)  # [B, V, K]
            lab = batch.visible & (batch.stage > 0)
            ce = -jnp.take_along_axis(
                jax.nn.log_softmax(logits), jnp.clip(batch.stage - 1, 0, N_STAGES - 1)[..., None], -1
            )[..., 0]
            loss = loss + self.aux_stage_weight * jnp.sum(jnp.where(lab, ce, 0.0)) / jnp.maximum(jnp.sum(lab), 1)
        if hasattr(self.clock, "kl"):
            loss = loss + self.clock_kl_scale * self.clock.kl()
        return loss

    def _forecast_one_clock(self, ops, S, kappa, batch, stage):
        """``[B, H+1]`` CDF of days-left for one clock draw, frailty nodes weighted by their posterior."""
        # condition only on "unspoiled at the last visible photo" (lo = t_now, right-censored): a far-future lo added
        # log P(survive ~1e6 days) ~ -46 to every node, which pushed the speed posterior to the slowest node
        far = jnp.full_like(kappa, 1e6)
        logz, live = self._filter_nodes(ops, kappa, stage, batch, batch.t_now, far, jnp.ones_like(kappa, bool))
        rho, logw = self.frailty_nodes()
        post = jax.nn.softmax(logz + logw[:, None], axis=0)  # [J, B]: posterior over the fruit's speed
        h = jnp.arange(self.horizon + 1, dtype=jnp.float32)
        ka = jnp.clip(kappa[None, :] * jnp.exp(rho)[:, None], 1e-3, self.kappa_max)  # [J, B]
        x = jnp.clip(ka[..., None] * h / self.pde_ds, 0.0, S.shape[0] - 1.0)  # [J, B, H+1]
        k0 = jnp.floor(x).astype(jnp.int32)
        k1 = jnp.minimum(k0 + 1, S.shape[0] - 1)
        w = x - k0
        rows = (1.0 - w)[..., None] * S[k0] + w[..., None] * S[k1]  # [J, B, H+1, N]
        surv = jnp.einsum("jbhn,jbn->jbh", rows, live)
        return 1.0 - jnp.einsum("jb,jbh->bh", post, surv)

    def predict_cdf(self, batch: Batch, key: Array) -> Array:
        """Forecast from the visible prefix only (no censoring information); labels only if ``stages_at_test``."""
        r_grid, pows, S, _ = self.operators()
        ops = self.filter_ops(r_grid, pows)
        stage = batch.stage if (self.use_stages and self.stages_at_test) else jnp.zeros_like(batch.stage)
        n = self.n_clock_samples if hasattr(self.clock, "sample") else 1
        kap = self.rates(batch, key, n)
        F = jax.lax.map(lambda k: self._forecast_one_clock(ops, S, k, batch, stage), kap)
        return jnp.mean(F, axis=0)

    def log_evidence(self, batch: Batch, kappa: Array) -> Array:
        """``[B]`` log p(visible photos, unspoiled at the last one | clock rate ``kappa``), the fruit's speed integrated
        out. No labels: what an app knows from its photos. Inverted over temperature by the temperature-inference
        study."""
        r_grid, pows, _, _ = self.operators()
        ops = self.filter_ops(r_grid, pows)
        far = jnp.full_like(kappa, 1e6)  # unspoiled at the last photo: lo = t_now
        logz, _ = self._filter_nodes(
            ops, kappa, jnp.zeros_like(batch.stage), batch, batch.t_now, far, jnp.ones_like(kappa, bool)
        )
        _, logw = self.frailty_nodes()
        return jax.nn.logsumexp(logz + logw[:, None], axis=0)

    def drift_on_grid(self, r: Array, kappa: float = 1.0) -> Array:
        return kappa * jax.vmap(self.mu_r)(r)

    def sigma_on_grid(self, r: Array) -> Array:
        return jax.vmap(self.sigma_r)(r)
