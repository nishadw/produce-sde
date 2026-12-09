import json

import jax
import numpy as np

from ripen.data import make_splits, select
from ripen.eval import predict_all, summarize_by_group
from ripen.eval.evaluate import prediction_instances
from ripen.models import build_model
from ripen.train import TrainConfig, load_model, train


def test_train_two_steps_and_roundtrip(tmp_path, synthetic_items, synthetic_info):
    sp = make_splits(synthetic_items, seed=0)
    tr, va = select(synthetic_items, sp["train"]), select(synthetic_items, sp["val"])
    model = build_model({"name": "transformer", "horizon": 10}, synthetic_info, jax.random.PRNGKey(0))
    cfg = TrainConfig(epochs=2, batch_size=8, max_steps=3, patience=5)
    best, hist = train(model, tr, va, synthetic_info, cfg, jax.random.PRNGKey(1), out_dir=tmp_path, log=lambda *_: None)
    assert (tmp_path / "model.eqx").exists() and (tmp_path / "history.csv").exists()
    assert len(hist) >= 1 and np.isfinite(hist[0]["train_loss"])
    template = build_model({"name": "transformer", "horizon": 10}, synthetic_info, jax.random.PRNGKey(0))
    loaded = load_model(template, tmp_path / "model.eqx")
    from ripen.data import collate

    b = collate(va[:3], synthetic_info, n_obs=2)
    assert np.allclose(
        np.asarray(best.predict_cdf(b, jax.random.PRNGKey(0))), np.asarray(loaded.predict_cdf(b, jax.random.PRNGKey(0)))
    )


def test_prediction_instances_and_summary(synthetic_items, synthetic_info, tmp_path):
    inst = prediction_instances(synthetic_items[:5])
    for i, k in inst:
        it = synthetic_items[i]
        assert it.visits[k - 1].stage < 5
    model = build_model({"name": "transformer", "horizon": 10}, synthetic_info, jax.random.PRNGKey(0))
    preds = predict_all(model, synthetic_items[:5], synthetic_info, jax.random.PRNGKey(0), n_obs_list=[1, 3])
    assert preds.F.shape[0] == len(prediction_instances(synthetic_items[:5], [1, 3]))
    s = summarize_by_group(preds.F, preds.lo, preds.hi, preds.group, synthetic_info.groups, preds.item_ids)
    assert "overall" in s and "fruit_weighted" in s
    json.dumps(s)  # serialisable


def test_select_on_val_crps(tmp_path, synthetic_items, synthetic_info):
    """``select_on="crps"`` keeps the epoch with the lowest validation CRPS (the reported metric), not the lowest
    validation loss, and logs it per epoch."""
    sp = make_splits(synthetic_items, seed=0)
    tr, va = select(synthetic_items, sp["train"]), select(synthetic_items, sp["val"])
    model = build_model({"name": "transformer", "horizon": 10}, synthetic_info, jax.random.PRNGKey(0))
    cfg = TrainConfig(epochs=3, batch_size=8, patience=5, select_on="crps", select_n_obs=[1, 3])
    best, hist = train(model, tr, va, synthetic_info, cfg, jax.random.PRNGKey(1), out_dir=tmp_path, log=lambda *_: None)
    crps = [h["val_crps"] for h in hist]
    assert all(np.isfinite(crps))
    chosen = [h["selected"] for h in hist]
    assert sum(chosen) >= 1 and hist[int(np.argmin(crps))]["selected"]
    preds = predict_all(best, va, synthetic_info, jax.random.PRNGKey(0), n_obs_list=[1, 3])
    from ripen.eval.metrics import compute_metrics

    assert np.isclose(compute_metrics(preds.F, preds.lo, preds.hi).crps, min(crps), rtol=1e-4)


def test_clock_lr_mult_moves_the_clock_faster(synthetic_items, synthetic_info):
    """The Bayesian clock's posterior spreads start at the prior and need to travel far; ``clock_lr_mult`` scales the
    learning rate of the clock's parameters only."""
    sp = make_splits(synthetic_items, seed=0)
    tr = select(synthetic_items, sp["train"])
    cfg = {"name": "grid_filter", "horizon": 10, "clock": "bayes_arrhenius", "n_clock_samples": 2,
           "clock_kl_scale": 0.01}  # fmt: skip
    moved = {}
    for mult in (1.0, 50.0):
        m0 = build_model(cfg, synthetic_info, jax.random.PRNGKey(0))
        tc = TrainConfig(epochs=1, batch_size=8, max_steps=5, lr=1e-3, clock_lr_mult=mult)
        m1, _ = train(m0, tr, [], synthetic_info, tc, jax.random.PRNGKey(1), log=lambda *_: None)
        w0, w1 = m0.visit_enc.net.layers[0].weight, m1.visit_enc.net.layers[0].weight
        moved[mult] = (float(abs(m1.clock.ea_log_sd_q - m0.clock.ea_log_sd_q)), float(abs(w1 - w0).max()))
    assert moved[50.0][0] > 10 * moved[1.0][0]  # clock: much faster
    assert moved[50.0][1] < 5 * moved[1.0][1]  # everything else: about the same


def test_predict_all_compiles_once(synthetic_items, synthetic_info):
    """predict_all runs every epoch under select_on="crps"; a fresh jit per call recompiled each time and, on CPU,
    leaked compiled code until LLVM ran out of mapped memory (the 2026-12-04 one-photo failures; bug 11 of 2026-10)."""
    from ripen.eval import evaluate

    model = build_model({"name": "transformer", "horizon": 10}, synthetic_info, jax.random.PRNGKey(0))
    predict_all(model, synthetic_items[:4], synthetic_info, jax.random.PRNGKey(0), n_obs_list=[1])
    n0 = evaluate.TRACES["predict"]
    for _ in range(3):
        predict_all(model, synthetic_items[:4], synthetic_info, jax.random.PRNGKey(0), n_obs_list=[1])
    assert evaluate.TRACES["predict"] == n0


def test_nonfinite_steps_are_skipped(synthetic_items, synthetic_info):
    """A step whose loss is not finite is skipped (parameters and optimiser state kept); training still converges.
    Too many in one epoch is still an error."""
    import equinox as eqx
    import jax.numpy as jnp
    import pytest

    class Toy(eqx.Module):
        w: jax.Array
        p_nan: float = eqx.field(static=True)

        def loss(self, batch, key):
            bad = jax.random.bernoulli(key, self.p_nan)
            return jnp.where(bad, jnp.nan, (self.w - 5.0) ** 2)

    cfg = TrainConfig(epochs=20, batch_size=4, lr=0.3, patience=50)
    m, _ = train(Toy(jnp.asarray(0.0), 0.15), synthetic_items, [], synthetic_info, cfg, jax.random.PRNGKey(0),
                 log=lambda *_: None)  # fmt: skip
    assert abs(float(m.w) - 5.0) < 0.5
    with pytest.raises(FloatingPointError):
        train(Toy(jnp.asarray(0.0), 1.0), synthetic_items, [], synthetic_info, cfg, jax.random.PRNGKey(0),
              log=lambda *_: None)  # fmt: skip


def test_finite_loss_with_nonfinite_gradient_is_skipped(synthetic_items, synthetic_info):
    """A finite loss can still have a NaN gradient (e.g. a jnp.where branch or sqrt at 0). Applying that update
    turns every parameter into NaN and kills the run (2026-12-08 generative-emission runs); such a step must be
    skipped like a non-finite loss."""
    import equinox as eqx
    import jax.numpy as jnp

    class Toy(eqx.Module):
        w: jax.Array

        def loss(self, batch, key):
            bad = jax.random.bernoulli(key, 0.15)
            # finite value either way; on 'bad' steps the gradient of sqrt(w - w) at 0 is NaN
            spike = jax.lax.cond(bad, lambda w: jnp.sqrt(w - jax.lax.stop_gradient(w)), lambda w: 0.0 * w, self.w)
            return (self.w - 5.0) ** 2 + spike

    cfg = TrainConfig(epochs=20, batch_size=4, lr=0.3, patience=50)
    m, _ = train(Toy(jnp.asarray(0.0)), synthetic_items, [], synthetic_info, cfg, jax.random.PRNGKey(0),
                 log=lambda *_: None)  # fmt: skip
    assert np.isfinite(float(m.w)) and abs(float(m.w) - 5.0) < 0.5
