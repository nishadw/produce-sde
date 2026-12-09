"""Why does the one-photo grid filter ignore the photo? Print its ordinal link and how much its photo emission moves the
ripeness posterior across test photos.

python scripts/analysis/inspect_one_photo_gf.py outputs/2026-12-03_one-photo-storage/grid_filter_fruit__E1/seed1
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from ripen.data.collate import DatasetInfo, collate
from ripen.data.schema import one_photo
from ripen.models import build_model
from ripen.pipeline import load_items, run_feature_transform, select, splits_for
from ripen.train import load_model


def main() -> None:
    run = Path(sys.argv[1])
    cfg = OmegaConf.load(run / "config.yaml")
    info = DatasetInfo.from_dict(json.loads((run / "info.json").read_text()))
    mcfg: dict = OmegaConf.to_container(cfg.model, resolve=True)  # type: ignore[assignment]
    if mcfg.get("clock_kl_scale") == "auto":
        mcfg["clock_kl_scale"] = 0.003
    m = load_model(build_model(mcfg, info, jax.random.PRNGKey(0)), run / "model.eqx")
    items = load_items(cfg.data)  # type: ignore[arg-type]
    items = run_feature_transform(run, items)  # the run's photo PCA, if it has one
    te = one_photo(select(items, splits_for(cfg, items)["test"]), hide_stages=True, keep_storage=True)[:400]  # type: ignore[arg-type]
    b = collate(te, info, n_obs="all")
    q = jax.nn.softmax(jax.vmap(jax.vmap(m.soft_stage_logits))(b.feat), -1)[:, 0]  # [B, K]
    r_grid, pows, _, _ = m.operators()
    ops = m.filter_ops(r_grid, pows)
    far = jnp.full((b.batch_size,), 1e6)
    _, live = m._filter_nodes(ops, m.rate(b), jnp.zeros_like(b.stage), b, far, far, jnp.ones_like(far, bool))
    r_mean = np.asarray(jnp.einsum("bn,n->b", live[0], r_grid))
    print(json.dumps({
        "link_scale": float(m.head.scale), "thresholds": np.round(np.asarray(m.head.thresholds()), 2).tolist(),
        "z0_mean": float(m.z0_mean), "z0_std": float(np.exp(m.z0_logstd)),
        "soft_stage_mean": np.round(np.asarray(q.mean(0)), 3).tolist(), "soft_stage_max_mean": float(q.max(1).mean()),
        "posterior_r_sd_across_photos": float(r_mean.std()),
        "posterior_r_range": [float(r_mean.min()), float(r_mean.max())],
    }, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
