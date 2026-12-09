"""Plan storage temperatures for test fruit with a trained two-process filter (idea E).

For each test fruit (after its first 3 photos), plan the next ``--days`` daily temperatures to maximise P(ready to eat
and unspoiled on delivery) minus a cooling cost (``--cool-cost``; 0 = P(ready) only), and compare with (a) storing at
20 C and (b) the best constant temperature (grid 4..25 C). A schedule can only beat the best constant temperature if
the model learned that colour and softening respond differently to temperature (``dEa != 0``); the learned ``dEa`` is
reported with the plans.

python scripts/run/plan_storage.py outputs/<study>/seed1/tp8__E1 --out outputs/<study>/planning/seed1.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from ripen.control import optimise_schedule, plan_outcome
from ripen.data import collate
from ripen.data.schema import Item
from ripen.pipeline import build_from_run, load_items, run_feature_transform, select, splits_for


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--n-photos", type=int, default=3)
    ap.add_argument("--max-fruit", type=int, default=40)
    ap.add_argument("--c-ready", type=float, default=None, help="colour threshold; default: median filtered C + 1")
    ap.add_argument("--cool-cost", type=float, default=0.02, help="per degree-day below 20 C; 0 = P(ready) only")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    model, cfg, info = build_from_run(a.run)
    items = run_feature_transform(a.run, load_items(cfg.data))  # type: ignore[arg-type]
    test_ids = splits_for(cfg, items)["test"]  # type: ignore[arg-type]
    test = [it for it in select(items, test_ids) if it.n_visits > a.n_photos][: a.max_fruit]
    test = [Item(it.item_id, it.produce, it.storage, it.temp_c, it.visits[: a.n_photos], it.visits[a.n_photos - 1].t,
                 float("inf")) for it in test]  # fmt: skip
    b = collate(test, info, n_obs="all")
    state = model.filtered_state(b)
    ops, _, post, joint = state
    c_fruit = jnp.sum(post * jnp.einsum("jbcs,c->jb", joint, ops["c"]), axis=0)
    c_mean = float(jnp.mean(c_fruit))
    c_ready = a.c_ready if a.c_ready is not None else float(jnp.median(c_fruit)) + 1.0
    const_grid = np.arange(4.0, 25.01, 1.0)
    rows = []
    for i, it in enumerate(test):
        g = int(b.group[i])

        def outcome(t, i=i, g=g):
            return [float(x) for x in plan_outcome(model, state, i, jnp.asarray(t), jnp.asarray(g), c_ready)]

        at20 = outcome(np.full(a.days, 20.0))
        consts = [outcome(np.full(a.days, t)) for t in const_grid]
        best = int(np.argmax([c[0] for c in consts]))
        temps, ready, spoiled, _ = optimise_schedule(model, state, i, g, a.days, c_ready, cool_cost=a.cool_cost)
        rows.append({"item": it.item_id, "ready_20C": at20[0], "ready_best_const": consts[best][0],
                     "best_const_C": float(const_grid[best]), "ready_plan": ready, "spoiled_plan": spoiled,
                     "plan_C": [round(float(t), 2) for t in temps]})  # fmt: skip
        print(rows[-1], flush=True)
    summary = {
        "d_ea_j_mol": float(model.d_ea),
        "log_colour_ratio": float(model.log_c_ratio),
        "c_ready": c_ready,
        "mean_colour_now": c_mean,
        "ready_20C": float(np.mean([r["ready_20C"] for r in rows])),
        "ready_best_const": float(np.mean([r["ready_best_const"] for r in rows])),
        "ready_plan": float(np.mean([r["ready_plan"] for r in rows])),
        "plan_beats_best_const_by": float(np.mean([r["ready_plan"] - r["ready_best_const"] for r in rows])),
        "cool_cost": a.cool_cost,
        "n": len(rows),
    }
    print(summary)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "fruit": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
