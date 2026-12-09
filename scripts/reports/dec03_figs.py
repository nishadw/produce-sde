"""Charts for the 2026-12-03 studies (grid filter, one photo + storage, temperature inference, mango firmness).

Reads the tables each study keeps in git (experiments/2026-12-03_*/tables/) and writes PNGs plus a numbers JSON to
outputs/report_figures/ (``dec03_*.png``, ``dec03_numbers.json``) for ``dec03_report.py``.

python scripts/reports/dec03_figs.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _paths import FIGS, REPO  # noqa: E402

EXP = REPO / "experiments"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1-3 (dataviz reference palette)
GREY, INK, MUTED, GRID = "#a3a29c", "#0b0b0b", "#52514e", "#e7e6e2"
SPLITS = [("E1", "In-distribution\n(recalibrated)"), ("T10", "Held-out 10 °C"), ("T20", "Held-out 20 °C"),
          ("Tamb", "Held-out ambient")]  # fmt: skip
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200})  # fmt: skip


def bars(study: str, models: list[tuple[str, str, bool]], out: str, title: str) -> dict:
    """Small multiples, one panel per split: horizontal bars of CRPS per model; ours in blue, baselines grey."""
    s = json.loads((EXP / study / "tables" / "summary.json").read_text())
    fig, axes = plt.subplots(1, 4, figsize=(10, 0.42 * len(models) + 1.4), sharey=True)
    nums = {}
    for ax, (sp, label) in zip(axes, SPLITS, strict=True):
        suffix = "__recal" if sp == "E1" else ""
        vals = [(s.get(f"{m}__{sp}{suffix}") or {}).get("crps") for m, _, _ in models]
        y = np.arange(len(models))[::-1]
        for yi, v, (_, _, ours) in zip(y, vals, models, strict=True):
            if v is None:
                continue
            ax.barh(yi, v, height=0.62, color=BLUE if ours else GREY, edgecolor="white", linewidth=1)
            ax.text(v, yi, f" {v:.2f}", va="center", ha="left", fontsize=7.5, color=INK)
        ax.set_title(label, fontsize=8.5, color=INK, loc="left")
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(0, max([v for v in vals if v] + [1]) * 1.35)
        ax.tick_params(length=0)
        nums[sp] = {m: v for (m, _, _), v in zip(models, vals, strict=True)}
    axes[0].set_yticks(np.arange(len(models))[::-1], [lab for _, lab, _ in models])
    fig.supxlabel("CRPS in days (lower is better)", fontsize=8.5, color=MUTED)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIGS / out, bbox_inches="tight")
    plt.close(fig)
    return nums


def temperature() -> dict:
    p = EXP / "2026-12-03_temperature-inference" / "tables" / "summary.json"
    if not p.exists():
        return {}
    s = json.loads(p.read_text())
    df = pd.DataFrame([{"run": k.split("|")[0], **v} for k, v in s.items()])
    df = df[df.run.str.startswith("gf_full")]
    g = df.groupby(["run", "gap"], as_index=False).mean(numeric_only=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    for run, col, lab in (("gf_full__E1", BLUE, "trained at all 3 temperatures"),
                          ("gf_full__T10", ORANGE, "never trained at 10 °C")):  # fmt: skip
        r = g[g.run == run]
        if len(r):
            a1.plot(r.gap, r.cold_acc, "-o", color=col, lw=2, ms=6, label=lab)
    a1.set_ylim(0, 1.05)
    a1.set_xlabel("days between the two photos")
    a1.set_title("Cold vs warm called right", fontsize=9, color=INK, loc="left")
    a1.legend(frameon=False, fontsize=7.5)
    r = g[g.run == "gf_full__E1"]
    for c, col, lab in (("crps_true", INK, "true temperature"), ("crps_inferred", BLUE, "inferred from photos"),
                        ("crps_default", GREY, "always 20 °C")):  # fmt: skip
        if len(r):
            a2.plot(r.gap, r[c], "-o", color=col, lw=2, ms=6, label=lab)
    a2.set_xlabel("days between the two photos")
    a2.set_title("Forecast CRPS after the second photo (days)", fontsize=9, color=INK, loc="left")
    a2.legend(frameon=False, fontsize=7.5)
    for a in (a1, a2):
        a.grid(True, color=GRID, linewidth=0.6)
        a.set_axisbelow(True)
        a.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(FIGS / "dec03_temperature.png", bbox_inches="tight")
    plt.close(fig)
    return {f"{row.run}|{row.gap:g}": {"cold_acc": row.cold_acc, "t_abs_err": row.t_abs_err,
            "crps_true": row.crps_true, "crps_inferred": row.crps_inferred, "crps_default": row.crps_default}
            for row in g.itertuples()}  # fmt: skip


def mango() -> dict:
    p = EXP / "2026-12-03_mango-firmness" / "tables"
    if not (p / "heldout_seed1.csv").exists():
        return {}
    df = pd.read_csv(p / "heldout_seed1.csv")
    fall = df[df.batch == "fall"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    days = sorted(fall.cut_day.unique())
    shades = plt.get_cmap("Blues")(np.linspace(0.35, 0.95, len(days)))
    for d, c in zip(days, shades, strict=True):
        r = fall[fall.cut_day == d]
        ax.scatter(r.r_series, r.firmness, s=36, color=c, edgecolor="white", linewidth=1, label=f"cut on day {d:g}")
    ax.set_xlabel("learned ripeness at the cut (from the photo series)")
    ax.set_ylabel("measured flesh firmness")
    ax.set_title("Fall 2026 mangoes, held out (seed 1)", fontsize=9, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(FIGS / "dec03_mango.png", bbox_inches="tight")
    plt.close(fig)
    return json.loads((p / "summary.json").read_text())


def main() -> None:
    nums = {
        "grid_filter": bars("2026-12-03_grid-filter", [
            ("gf_base", "grid filter", True), ("gf_bayes", "+ Bayesian clock", True),
            ("gf_full", "+ per-fruit speed", True), ("sde_full", "latent SDE (Nov 30 best)", False),
            ("transformer", "transformer", False), ("wiener", "Wiener (reads labels)", False)],
            "dec03_grid_filter.png", "Experiment 1: exact training, several photos per fruit"),
        "one_photo": bars("2026-12-03_one-photo-storage", [
            ("grid_filter_fruit_fixed", "grid filter (stage units)", True),
            ("grid_filter_fruit", "grid filter (free thresholds)", True),
            ("transformer_fruit", "transformer + storage", False),
            ("transformer_fruit_blind", "transformer, no storage", False)],
            "dec03_one_photo.png", "Experiment 2: one photo plus storage temperature"),
        "temperature": temperature(),
        "mango": mango(),
    }  # fmt: skip
    (FIGS / "dec03_numbers.json").write_text(json.dumps(nums, indent=2, default=float) + "\n")
    print(f"wrote {FIGS}/dec03_*.png and dec03_numbers.json")


if __name__ == "__main__":
    main()
