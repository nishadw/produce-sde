"""LaTeX tables and figures for the paper (paper/), generated from the study tables kept in git.

Every number in paper/tables/*.tex comes from experiments/*/tables/*.json, so the paper cannot drift from the results.

python scripts/reports/paper_tables.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
EXP, OUT = REPO / "experiments", REPO / "paper"
BLUE, ORANGE, GREY, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#52514e", "#e7e6e2"


def load(study: str, name: str = "summary.json") -> dict:
    return json.loads((EXP / study / "tables" / name).read_text())


GF, PD, CL = load("2026-12-03_grid-filter"), load("2026-12-06_physics-as-data"), load("2026-12-06_clock-law")
MG = load("2026-12-06_mango-followups")
SPLITS = ["E1", "T10", "T20", "Tamb"]


def cell(src: dict, run: str, split: str, cov: bool = True) -> str:
    m = src.get(f"{run}__{split}" + ("__recal" if split == "E1" else "")) or {}
    if m.get("crps") is None:
        return "--"
    s = f"{m['crps']:.2f}"
    if cov and split != "E1":
        s += f" ({100 * m['coverage80']:.0f})"
    return s


def main_table() -> None:
    rows = [
        ("Transformer", GF, "transformer", ""),
        ("Transformer + Arrhenius-warped data", PD, "tf_aug", ""),
        ("Wiener degradation process$^\\dagger$", GF, "wiener", ""),
        ("Latent SDE (ELBO)", GF, "sde_crps", ""),
        ("Grid filter, point Arrhenius clock", GF, "gf_base", ""),
        ("Grid filter, Bayesian Arrhenius + offsets", GF, "gf_bayes", ""),
        ("Grid filter, Bayesian Arrhenius, no offsets", CL, "arr_nooff", ""),
        ("Grid filter, Ratkowsky law$^\\ddagger$", CL, "ratkowsky", ""),
    ]
    body = []
    for label, src, run, _ in rows:
        vals = [cell(src, run, s) for s in SPLITS]
        body.append(f"{label} & " + " & ".join(vals) + r" \\")
    tex = (
        r"""\begin{table}[t]
\centering
\caption{Avocado forecasts (CRPS in days, lower is better; 80\% interval coverage in \% in brackets, target 80).
In-distribution scores are recalibrated on validation fruit; held-out scores are raw. Mean of 5 seeds.
$^\dagger$Reads expert stage labels at test time; all other models see photos only.
$^\ddagger$2--5 of 5 seeds finished (numerical instability, \S\ref{sec:limits}).}
\label{tab:main}
\small
\begin{tabular}{lcccc}
\toprule
& & \multicolumn{3}{c}{Held-out storage temperature} \\
\cmidrule(lr){3-5}
Model & In-dist. & 10\,\textdegree C & 20\,\textdegree C & Ambient \\
\midrule
"""
        + "\n".join(body)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    (OUT / "tables" / "main.tex").write_text(tex)


def mango_table() -> None:
    gf = "grid_filter_both_{}"
    rows = [
        ("Known age + batch curve (reference)", "age_clock", "known"),
        ("Grid filter, photo only", gf.format("photo_only_hist_trmw0"), "known"),
        ("\\quad + firmness in training", gf.format("photo_firm_hist_trmw0_firm"), "known"),
        ("\\quad + firmness + microwave in training", gf.format("mm_photo_hist_temw0_firm"), "known"),
        ("Photo $\\rightarrow$ age $\\rightarrow$ batch curve (reference)", "rgb_clock", "hidden"),
        ("Grid filter, photo only", gf.format("photo_only_trmw0"), "hidden"),
        ("\\quad + firmness in training", gf.format("photo_firm_trmw0_firm"), "hidden"),
        ("\\quad + firmness + microwave in training", gf.format("mm_photo_temw0_firm"), "hidden"),
        ("Transformer, photo only", "transformer_rgb", "hidden"),
        ("Transformer, SAMD-distilled student", "transformer_samd", "hidden"),
    ]
    body, last = [], None
    for label, run, age in rows:
        if age != last:
            body.append(r"\midrule" + "\n" + rf"\multicolumn{{2}}{{l}}{{\emph{{Age {age} at test}}}} \\")
            last = age
        m = MG.get(run) or {}
        v = m.get("pop_brier")
        body.append(f"{label} & {'--' if v is None else f'{v:.3f}'} \\\\")
    tex = (
        r"""\begin{table}[t]
\centering
\caption{Mango (48 fruit, 6 folds, 3 seeds): population Brier score at the cut day (lower is better). Firmness and
microwave scans are used in training only; every model is tested on the photo alone.}
\label{tab:mango}
\small
\begin{tabular}{lc}
\toprule
Model & Population Brier \\
"""
        + "\n".join(body)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    (OUT / "tables" / "mango.tex").write_text(tex)


def sig(study: str, key: str) -> str:
    d, lo, hi, _p = load(study, "significance.json")[key]["crps"]
    star = r"$^\ast$" if lo > 0 or hi < 0 else ""
    return f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]{star}"


def numbers() -> None:
    """Paired fruit-bootstrap CRPS differences (A minus B, 95% interval) cited in the text, as LaTeX macros."""
    cites = {
        "sigBayesTfEone": ("2026-12-03_grid-filter", "E1|gf_bayes|transformer"),
        "sigBayesTfTten": ("2026-12-03_grid-filter", "T10|gf_bayes|transformer"),
        "sigBayesBaseTten": ("2026-12-03_grid-filter", "T10|gf_bayes|gf_base"),
        "sigFullWienerTten": ("2026-12-03_grid-filter", "T10|gf_full|wiener"),
        "sigAugTempTten": ("2026-12-06_physics-as-data", "T10|tf_aug|tf_temp"),
        "sigAugBayesTten": ("2026-12-06_physics-as-data", "T10|tf_aug|gf_bayes"),
        "sigNooffBayesTten": ("2026-12-06_clock-law", "T10|arr_nooff|gf_bayes"),
    }
    lines = [f"\\newcommand{{\\{k}}}{{{sig(*v)}}}" for k, v in cites.items()]
    head = "% generated by scripts/reports/paper_tables.py\n"
    (OUT / "tables" / "numbers.tex").write_text(head + "\n".join(lines) + "\n")


def diagnostics_table() -> None:
    sa = {**load("2026-12-06_rate-features", "same_age.json"), **load("2026-12-06_pinned-stages", "same_age.json")}
    rows = [
        ("Transformer", "transformer"),
        ("Grid filter, Bayesian clock (ResNet features)", "gf_bayes"),
        ("\\quad pair-trained rate encoder", "gf_pair"),
        ("\\quad calibrated colour", "gf_colour"),
        ("\\quad fruit-cropped ResNet", "gf_fruit"),
        ("\\quad stage thresholds pinned", "pin_bayes"),
    ]
    body = []
    for label, run in rows:
        m = sa.get(f"{run}__E1") or {}
        v = m.get("same_age_cindex")
        val = "--" if v is None else f"{v:.2f} $\\pm$ {m['sd']:.2f}"
        body.append(f"{label} & {val} \\\\")
    tex = (
        r"""\begin{table}[t]
\centering
\caption{Do the photos matter? Concordance between predicted spoilage order and true order among fruit photographed on
the same storage day (in-distribution, 3 seeds). 0.5 is chance: the model cannot tell same-age fruit apart.}
\label{tab:sameage}
\small
\begin{tabular}{lc}
\toprule
Model & Same-age C-index \\
\midrule
"""
        + "\n".join(body)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    (OUT / "tables" / "sameage.tex").write_text(tex)


def transfer_figure() -> None:
    models = [
        ("transformer", "Transformer", GREY),
        ("tf_aug", "Transformer + warped data", ORANGE),
        ("wiener", "Wiener (reads labels)", "#6e6d68"),
        ("gf_bayes", "Grid filter + Bayesian clock", BLUE),
    ]
    labels = ["In-dist.", "10 °C", "20 °C", "ambient"]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    w = 0.2
    for i, (run, lab, col) in enumerate(models):
        vals = [(PD.get(f"{run}__{s}" + ("__recal" if s == "E1" else "")) or {}).get("crps", np.nan) for s in SPLITS]
        ax.bar(np.arange(4) + (i - 1.5) * w, vals, w * 0.92, color=col, label=lab)
    ax.set_xticks(range(4), labels)
    ax.set_ylabel("CRPS (days)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "transfer.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    main_table()
    mango_table()
    numbers()
    diagnostics_table()
    transfer_figure()
    for src, dst in (
        (REPO / "foundations/lecture/build/img/ripening_fan.png", "schematic.png"),
        (REPO / "outputs/report_figures/dec03_mango.png", "mango.png"),
    ):
        if src.exists():
            shutil.copy(src, OUT / "figures" / dst)
    print("wrote paper/tables/{main,mango,sameage,numbers}.tex and paper/figures/")


if __name__ == "__main__":
    main()
