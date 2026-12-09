"""Generative photo emission (study 2026-12-08_generative-emission, idea A).

The stage emission ``sum_k q_k(x) P(stage=k | R)`` is not a density of the photo: a flat ``q`` makes it constant in
``R`` at no cost to the likelihood, and the trained filter did exactly that (same-age C-index 0.50). The generative
emission is a normalised density of the (PCA-whitened) photo features, ``x ~ N(a + b R + f(R), diag s^2)``: the
filter has to predict each photo from ripeness, and the prediction error is what moves its belief (predictive
coding in its Bayesian-filtering form). Ignoring the photos then costs likelihood whenever they carry information.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ripen.data import collate
from ripen.data.collate import DatasetInfo
from ripen.data.features import apply_feature_pca, fit_feature_pca
from ripen.data.schema import Item, Visit
from ripen.models import build_model

K = 3


def _items(n=8, k=K, seed=0, slope=0.4):
    """Fruit whose photo features drift with age (x ~ slope * t) and that spoil around day 8-10."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        vs = []
        for t in range(6):
            x = np.zeros((1, k), np.float32)
            x[0, 0] = slope * t + 0.1 * rng.normal()
            x[0, 1:] = 0.1 * rng.normal(size=k - 1)
            vs.append(Visit(float(t), None, features=x))
        out.append(Item(f"g{i}", "avocado", "T20", 20.0, vs, 8.0 + i % 3, 9.0 + i % 3))
    return out


def _model(k=K, **kw):
    info = DatasetInfo(
        groups=("T20",), produce=("avocado",), feat_dim=k, max_visits=6, t_max=6.0, median_event_time=9.0
    )
    cfg = {"name": "grid_filter", "horizon": 12, "emission": "generative", "aux_stage_weight": 0.0, **kw}
    return build_model(cfg, info, jax.random.PRNGKey(0)), info


def test_pca_is_fit_on_training_items_only():
    tr, te = _items(8, k=5, seed=1), _items(4, k=5, seed=2, slope=3.0)
    pca = fit_feature_pca(tr, 2)
    tr2, te2 = apply_feature_pca(tr, pca), apply_feature_pca(te, pca)
    z = np.concatenate([v.features for it in tr2 for v in it.visits])
    assert z.shape[1] == 2
    assert np.allclose(z.mean(0), 0.0, atol=1e-5) and np.allclose(z.std(0), 1.0, atol=1e-3)  # whitened on train
    zt = np.concatenate([v.features for it in te2 for v in it.visits])
    assert abs(zt[:, 0].std() - 1.0) > 0.5  # test fruit are mapped with the training statistics, not refit


def test_generative_emission_is_a_density_of_the_photo():
    m, _ = _model(k=1)
    r = jnp.linspace(0.0, 3.0, 7)
    x = jnp.linspace(-30.0, 30.0, 20001)
    dens = jax.vmap(lambda xi: jnp.exp(m.photo_logpdf(xi[None], r)))(x)  # [X, R]
    assert np.allclose(np.asarray(jnp.trapezoid(dens, x, axis=0)), 1.0, atol=1e-3)


def test_ignoring_the_photos_costs_likelihood():
    """At the 'ignore the photos' point (b = 0, f = 0, a = mean, s = sd) the likelihood is not stationary when the
    photos drift with age: the gradient in b is non-zero and a small step along it raises the likelihood."""
    items = _items()
    m, info = _model()
    b = collate(items, info, n_obs="all")
    xs = np.concatenate([v.features for it in items for v in it.visits])
    m = eqx.tree_at(lambda mm: mm.gen_net.layers[-1].weight, m, jnp.zeros_like(m.gen_net.layers[-1].weight))
    m = eqx.tree_at(lambda mm: mm.gen_net.layers[-1].bias, m, jnp.zeros_like(m.gen_net.layers[-1].bias))
    ab = jnp.stack([jnp.asarray(xs.mean(0)), jnp.zeros(K)])
    m = eqx.tree_at(lambda mm: mm.gen_ab, m, ab)
    m = eqx.tree_at(lambda mm: mm.gen_logsd, m, jnp.log(jnp.asarray(xs.std(0))))
    key = jax.random.PRNGKey(0)
    loss0, g = eqx.filter_value_and_grad(lambda mm: mm.loss(b, key))(m)
    assert float(g.gen_ab[1, 0]) < -1e-3  # photos rising with age: predicting them from R pays
    step = eqx.tree_at(lambda mm: mm.gen_ab, m, ab.at[1, 0].set(0.02))
    assert float(step.loss(b, key)) < float(loss0)


def test_generative_filter_trains_and_never_peeks():
    items = _items()
    m, info = _model(frailty=True)
    b = collate(items, info, n_obs="all")
    loss, g = eqx.filter_value_and_grad(lambda mm: mm.loss(b, jax.random.PRNGKey(1)))(m)
    assert np.isfinite(float(loss))
    assert bool(jnp.any(g.gen_ab != 0)) and bool(jnp.any(g.gen_logsd != 0))
    b2 = collate(items, info, n_obs=2)
    b3 = eqx.tree_at(lambda bb: bb.feat, b2, b2.feat.at[:, 2:].set(99.0))  # hidden visits never leak
    F2, F3 = (np.asarray(m.predict_cdf(bb, jax.random.PRNGKey(0))) for bb in (b2, b3))
    assert F2.shape == (8, 13) and np.allclose(F2, F3) and (np.diff(F2, axis=1) >= -1e-6).all()


def test_photos_move_the_forecast():
    """Two fruit identical except their photos get different forecasts (the filter reads the photos)."""
    items = _items(2)
    young = Item("y", "avocado", "T20", 20.0, [Visit(v.t, None, features=np.full((1, K), -1.0, np.float32)) for v in
                                                items[0].visits], 8.0, 9.0)  # fmt: skip
    old = Item("o", "avocado", "T20", 20.0, [Visit(v.t, None, features=np.full((1, K), 2.0, np.float32)) for v in
                                             items[0].visits], 8.0, 9.0)  # fmt: skip
    m, info = _model()
    m = eqx.tree_at(lambda mm: mm.gen_ab, m, mm_ab := jnp.stack([jnp.zeros(K), jnp.ones(K)]))
    assert mm_ab.shape == (2, K)
    F = np.asarray(m.predict_cdf(collate([young, old], info, n_obs=3), jax.random.PRNGKey(0)))
    assert not np.allclose(F[0], F[1], atol=1e-3)
    assert F[1, 3] > F[0, 3]  # photos that look riper: spoilage expected sooner


def test_run_feature_pca_is_saved_and_reapplied(tmp_path):
    from omegaconf import OmegaConf

    from ripen.pipeline import run_feature_transform, whiten_features

    items = _items(6, k=5)
    ids = [it.item_id for it in items[:4]]
    out = whiten_features(OmegaConf.create({"feature_pca": 2}), items, ids, tmp_path)
    again = run_feature_transform(tmp_path, _items(6, k=5))
    for a, b in zip(out, again, strict=True):
        assert np.allclose(
            np.stack([np.asarray(v.features) for v in a.visits]), np.stack([np.asarray(v.features) for v in b.visits])
        )
    assert whiten_features(OmegaConf.create({"feature_pca": None}), items, ids) is items
