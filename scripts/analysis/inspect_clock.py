"""Print the learned clock and frailty parameters of saved latent-SDE runs (no data needed).

python scripts/analysis/inspect_clock.py outputs/2026-11-30_frailty-clock/seed1/sde_bayes__E1 [more run dirs ...]

For a Bayesian clock: the posterior sd of log Ea and of each group's log-rate offset next to their priors (0.35, 0.3).
If they have not shrunk below the prior on groups seen in training, the clock's uncertainty is prior-sized everywhere.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import numpy as np
from omegaconf import OmegaConf

from ripen.data.collate import DatasetInfo
from ripen.models import build_model
from ripen.train import load_model


def main() -> None:
    for run in map(Path, sys.argv[1:]):
        cfg = OmegaConf.load(run / "config.yaml")
        info = DatasetInfo.from_dict(json.loads((run / "info.json").read_text()))
        mcfg = dict(OmegaConf.to_container(cfg.model, resolve=True))  # type: ignore[arg-type]
        if mcfg.get("clock_kl_scale") == "auto":
            mcfg["clock_kl_scale"] = 0.003
        model = load_model(build_model(mcfg, info, jax.random.PRNGKey(0)), run / "model.eqx")
        c = model.clock
        out = {"run": str(run), "groups": list(info.groups)}
        if hasattr(c, "ea_log_sd_q"):
            out |= {
                "ea_kJ": float(np.exp(c.ea_log_mean)) / 1000,
                "ea_log_sd": float(np.exp(c.ea_log_sd_q)),
                "ea_log_sd_prior": c.prior_ea_sd,
                "group_offset": np.round(np.asarray(c.group_mean), 3).tolist(),
                "group_sd": np.round(np.exp(np.asarray(c.group_log_sd)), 3).tolist(),
                "group_sd_prior": c.group_sd,
            }
        elif hasattr(c, "log_ea"):
            out |= {"ea_kJ": float(np.exp(c.log_ea)) / 1000}
        if getattr(model, "frailty", False):
            out["frailty_sd"] = float(np.exp(model.log_frailty_sd))
        print(json.dumps(out))


if __name__ == "__main__":
    main()
