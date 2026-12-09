"""Which photo days to use (idea F): model-chosen days vs fixed schedules, scored on the real photos.

Each test fruit photographed daily on days 0..8 and still unspoiled on day 8 is forecast on day 8 from 4 photos:
day 0, day 8 and two days ``d1 < d2`` in 1..7. Plans:

  even (3, 5) · early (1, 2) · late (6, 7) · random · model (lowest expected forecast variance over photos the
  model simulates from day 0, :func:`ripen.sensing.plan_scores`) · oracle (lowest CRPS, chosen after seeing the
  outcome; an upper bound)

The forecast for each plan uses the fruit's real photos on those days. Needs a generative grid filter run.

python scripts/run/active_sensing.py outputs/<study>/seed1/gen8_frail__E1 --out outputs/<study>/sensing/seed1.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ripen.data import collate
from ripen.data.schema import Item
from ripen.eval.metrics import compute_metrics
from ripen.pipeline import build_from_run, load_items, run_feature_transform, select, splits_for
from ripen.sensing import beliefs, plan_scores

PAIRS = list(itertools.combinations(range(1, 8), 2))
FIXED = {"even": (3, 5), "early": (1, 2), "late": (6, 7)}


def subset(it: Item, days: tuple[int, ...]) -> Item:
    vs = [v for v in it.visits if round(v.t) in days]
    return Item(it.item_id, it.produce, it.storage, it.temp_c, vs, it.spoil_lo, it.spoil_hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--n-mc", type=int, default=32)
    ap.add_argument("--max-fruit", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    model, cfg, info = build_from_run(a.run)
    items = run_feature_transform(a.run, load_items(cfg.data))  # type: ignore[arg-type]
    test_ids = splits_for(cfg, items)["test"]  # type: ignore[arg-type]
    test = []
    for it in select(items, test_ids):
        days = {round(v.t) for v in it.visits if v.features is not None}
        if set(range(9)) <= days and it.spoil_lo >= 8:
            test.append(it)
    test = test[: a.max_fruit]
    print(f"{len(test)} fruit photographed daily on days 0-8 and unspoiled on day 8")
    rng = np.random.default_rng(0)
    first = collate([subset(it, (0,)) for it in test], info, n_obs="all")
    bel = beliefs(model, first)
    plans = jnp.asarray([(*p, 8) for p in PAIRS], jnp.float32)
    chosen = {k: [] for k in [*FIXED, "random", "model", "oracle"]}
    key = jax.random.PRNGKey(0)
    for i, _ in enumerate(test):
        s = np.asarray(plan_scores(model, bel, i, 0.0, plans, 8.0, key, a.n_mc))
        chosen["model"].append(PAIRS[int(np.argmin(s))])
        chosen["random"].append(PAIRS[int(rng.integers(len(PAIRS)))])
        for k, v in FIXED.items():
            chosen[k].append(v)
    # forecast on day 8 from each plan's real photos; oracle = best pair per fruit after the fact
    lo = np.asarray([it.spoil_lo - 8 for it in test])
    hi = np.asarray([it.spoil_hi - 8 for it in test])

    def forecast(pairs):
        b = collate([subset(it, (0, *p, 8)) for it, p in zip(test, pairs, strict=True)], info, n_obs="all")
        return np.asarray(model.predict_cdf(b, jax.random.PRNGKey(1)))

    all_F = {p: forecast([p] * len(test)) for p in PAIRS}
    h = np.arange(all_F[PAIRS[0]].shape[1])
    unc = ~np.isinf(hi)

    def crps_each(F):
        return np.where(unc, np.sum((F - (h[None] >= hi[:, None])) ** 2, 1), np.nan)

    per_pair = np.stack([crps_each(all_F[p]) for p in PAIRS])  # [P, N]
    chosen["oracle"] = [PAIRS[int(np.nanargmin(per_pair[:, i]))] if unc[i] else PAIRS[0] for i in range(len(test))]
    res = {}
    for k, pairs in chosen.items():
        F = np.stack([all_F[p][i] for i, p in enumerate(pairs)])
        m = compute_metrics(F, lo, hi).to_dict()
        res[k] = {"crps": m["crps"], "mae": m["mae"], "coverage80": m["coverage80"],
                  "pairs": {f"{p[0]}-{p[1]}": pairs.count(p) for p in set(pairs)}}  # fmt: skip
        print(k, {kk: v for kk, v in res[k].items() if kk != "pairs"})
    res["n_fruit"] = len(test)
    res["n_uncensored"] = int(unc.sum())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
