"""One trainer for every model: Adam, item-level minibatches, early stopping on validation loss or validation CRPS.

``select_on="loss"`` keeps the epoch with the lowest validation loss (for the latent models, the negative ELBO).
``select_on="crps"`` keeps the epoch with the lowest validation CRPS of the forecasts, the score the studies report:
the ELBO and the forecast score need not peak together (the ELBO carries a variational gap and the KL terms)."""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..data.collate import DatasetInfo, collate
from ..data.schema import Item, all_starts, random_start
from ..eval.evaluate import predict_all
from ..eval.metrics import compute_metrics


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip: float = 5.0
    patience: int = 10
    n_obs_mode: str = "random"  # "random" (visible-prefix dropout) | "all"
    val_n_obs_mode: str | None = None  # visible prefix for the early-stopping loss (None: same as n_obs_mode)
    seed: int = 0
    log_every: int = 1
    max_steps: int | None = None  # for smoke tests
    random_start: bool = False  # each epoch, see every training item from a random visit on, time re-zeroed there
    random_start_max: float = 6.0  # latest start, in days after the first visit (and never past spoil_lo)
    select_on: str = "loss"  # "loss" | "crps": what early stopping and the kept model minimise on validation
    select_n_obs: list[int] | str = "all_unspoiled"  # validation prefixes scored when select_on == "crps"
    clock_lr_mult: float = 1.0  # learning-rate multiplier for the clock's parameters (a Bayesian clock's posterior
    # spreads start at the prior and must travel ~2 in log space; at lr 1e-3 a few hundred steps cannot get there)

    def to_dict(self) -> dict:
        return asdict(self)


def _batches(items: list[Item], info: DatasetInfo, bs: int, rng: np.random.Generator, n_obs_mode: str, shuffle: bool):
    order = np.arange(len(items))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(items), bs):
        chunk = [items[j] for j in order[i : i + bs]]
        yield collate(chunk, info, n_obs=n_obs_mode, rng=rng, item_index=[int(j) for j in order[i : i + bs]])


@eqx.filter_jit
def _eval_loss_step(model, batch, key):
    return model.loss(batch, key)


def evaluate_loss(model, items: list[Item], info: DatasetInfo, bs: int, key, n_obs_mode: str = "random", seed=123):
    # one module-level jitted function: a lambda built per call recompiled every epoch, and on CPU the never-freed
    # executables exhausted mapped memory after ~150-270 epochs
    rng = np.random.default_rng(seed)
    step = _eval_loss_step
    tot, n = 0.0, 0
    for b in _batches(items, info, bs, rng, n_obs_mode, shuffle=False):
        key, sub = jax.random.split(key)
        tot += float(step(model, b, sub)) * b.batch_size
        n += b.batch_size
    return tot / max(n, 1)


def train(
    model,
    train_items: list[Item],
    val_items: list[Item],
    info: DatasetInfo,
    cfg: TrainConfig,
    key,
    out_dir: str | Path | None = None,
    log=print,
):
    """Returns ``(best_model, history)``. ``history`` is a list of dicts; also written to ``out_dir/history.csv``."""
    rng = np.random.default_rng(cfg.seed)
    params = eqx.filter(model, eqx.is_inexact_array)
    base = optax.adamw(cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.clock_lr_mult != 1.0 and hasattr(model, "clock"):
        labels = jax.tree.map(lambda _: "base", params)
        labels = eqx.tree_at(lambda m: m.clock, labels, jax.tree.map(lambda _: "clock", params.clock))
        fast = optax.adamw(cfg.lr * cfg.clock_lr_mult, weight_decay=0.0)
        base = optax.multi_transform({"base": base, "clock": fast}, labels)
    opt = optax.chain(optax.clip_by_global_norm(cfg.grad_clip), base)
    opt_state = opt.init(params)

    @eqx.filter_jit
    def step(model, opt_state, batch, key):
        loss, grads = eqx.filter_value_and_grad(lambda m: m.loss(batch, key))(model)
        updates, opt_state = opt.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
        model = eqx.apply_updates(model, updates)
        # a finite loss can still have a NaN gradient; applying it would make every parameter NaN
        ok = jnp.isfinite(loss) & jnp.isfinite(optax.global_norm(grads))
        return model, opt_state, loss, ok

    if cfg.select_on not in ("loss", "crps"):
        raise ValueError(f"select_on must be 'loss' or 'crps', got {cfg.select_on!r}")
    history: list[dict] = []
    best, best_val, bad, n_steps = model, float("inf"), 0, 0
    t0 = time.time()
    if cfg.random_start:  # early stopping on every start, so the chosen model is not the day-1-start one
        val_items = all_starts(val_items, cfg.random_start_max)
    for epoch in range(cfg.epochs):
        tot, n = 0.0, 0
        ep_items = random_start(train_items, cfg.random_start_max, rng) if cfg.random_start else train_items
        n_bad, n_batches = 0, -(-len(ep_items) // cfg.batch_size)
        for batch in _batches(ep_items, info, cfg.batch_size, rng, cfg.n_obs_mode, shuffle=True):
            key, sub = jax.random.split(key)
            new_model, new_state, loss, ok = step(model, opt_state, batch, sub)
            if not bool(ok):  # non-finite loss or gradient: skip the step, keep parameters and optimiser state
                n_bad += 1
                if n_bad > max(5, n_batches // 2):  # mostly broken, not an occasional bad batch
                    raise FloatingPointError(f"non-finite loss or gradient on {n_bad} steps at epoch {epoch}")
                continue
            model, opt_state = new_model, new_state
            tot += float(loss) * batch.batch_size
            n += batch.batch_size
            n_steps += 1
            if cfg.max_steps is not None and n_steps >= cfg.max_steps:
                break
        key, sub = jax.random.split(key)
        vmode = cfg.val_n_obs_mode or cfg.n_obs_mode
        val = evaluate_loss(model, val_items, info, cfg.batch_size, sub, vmode) if val_items else float("nan")
        crit, val_crps = val, float("nan")
        if cfg.select_on == "crps" and val_items:
            key, sub = jax.random.split(key)
            preds = predict_all(model, val_items, info, sub, n_obs_list=cfg.select_n_obs, batch_size=64)
            crit = val_crps = compute_metrics(preds.F, preds.lo, preds.hi).crps
        selected = bool(crit < best_val or not val_items)
        rec = {"epoch": epoch, "train_loss": tot / max(n, 1), "val_loss": val, "val_crps": val_crps,
               "selected": selected, "seconds": time.time() - t0}  # fmt: skip
        history.append(rec)
        if epoch % cfg.log_every == 0:
            extra = f"  val CRPS {val_crps:.4f}" if cfg.select_on == "crps" else ""
            log(f"epoch {epoch:3d}  train {rec['train_loss']:.4f}  val {val:.4f}{extra}  {rec['seconds']:.0f}s")
        if selected:
            best, best_val, bad = model, crit, 0
        else:
            bad += 1
            if bad >= cfg.patience:
                log(f"early stop at epoch {epoch} (best val {cfg.select_on} {best_val:.4f})")
                break
        if cfg.max_steps is not None and n_steps >= cfg.max_steps:
            break
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)
        save_model(best, out / "model.eqx")
    return best, history


def save_model(model, path: str | Path) -> None:
    eqx.tree_serialise_leaves(str(path), model)


def load_model(template, path: str | Path):
    """``template`` is a freshly built model with the same config; its leaves are overwritten from ``path``."""
    return eqx.tree_deserialise_leaves(str(path), template)
