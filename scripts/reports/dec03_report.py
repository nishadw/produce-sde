"""The 2026-12-03 paper experiments, in one plain-language report (report env). Reads the tables each study keeps in
git (experiments/2026-12-03_*/tables/) and the charts from dec03_figs.py. Writes
2026-12-04_paper-experiments.docx to ../results.

python scripts/reports/dec03_figs.py && python scripts/reports/dec03_report.py
"""

import json

from _docstyle import GREY, bullet, doc, para, sub, table
from _paths import FIGS, REPO, RESULTS
from docx.shared import Inches

EXP = REPO / "experiments"
OUT = RESULTS / "2026-12-04_paper-experiments.docx"


def load(study, name="summary.json"):
    return json.loads((EXP / study / "tables" / name).read_text())


GF, OP = load("2026-12-03_grid-filter"), load("2026-12-03_one-photo-storage")
TI, MG, RIDGE = load("2026-12-03_temperature-inference"), load("2026-12-03_mango-firmness"), load(
    "2026-12-03_mango-firmness", "ridge.json")  # fmt: skip
SIG_GF, SIG_OP = load("2026-12-03_grid-filter", "significance.json"), load("2026-12-03_one-photo-storage", "significance.json")
SPLITS = ("E1", "T10", "T20", "Tamb")


def cell(s, run, split, k="crps", cov=False):
    key = f"{run}__{split}" + ("__recal" if split == "E1" else "")
    m = s.get(key) or {}
    if m.get(k) is None:
        return "—"
    out = f"{m[k]:.2f}"
    if cov and m.get("coverage80") is not None:
        out += f" ({m['coverage80']:.0%})"
    return out


def diff(sig, split, a, b):
    r = sig.get(f"{split}|{a}|{b}")
    if not r:
        return "—"
    m, lo, hi, _ = r["crps"]
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" + (" *" if lo > 0 or hi < 0 else "")


def rho(key):
    v = [x for x in MG[key] if x == x]
    return f"{sum(v) / len(v):+.2f}"


# =====================================================================================================================
doc.add_paragraph("Paper Experiments: Exact Training, One Photo, Temperature, Mango", style="Title")
para("CMSC 498Z final project · Nishad Wajge · 4 December 2026", color=GREY, size=9.5, after=6)

doc.add_heading("1. Summary", level=1)
for lead, text in (
    ("Exact training works where data exist and at a colder temperature. ", "Training the model's hidden ripeness "
     "exactly (a grid filter) with an uncertain temperature clock ties the transformer on the public avocados "
     "(0.83 vs 0.74, difference not significant) and is the best model of any study at a storage temperature it "
     "never saw (10 °C: 2.05, with 98 % of fruit inside its 80 % range)."),
    ("It fails at the two warm held-out temperatures. ", "The same clock is unstable when only two storage groups "
     "train it (3–5 CRPS at 20 °C and ambient). That needs fixing before the paper can claim calibration everywhere."),
    ("For the app, knowing the storage matters most. ", "Telling the model where the fruit is kept cuts the "
     "transformer's one-photo error from 1.85 to 1.06 days of CRPS, more than any model change measured. From one "
     "photo the physics model ties the transformer; at 10 °C every one-photo model is about 6 days off."),
    ("Temperature cannot be read from two photos. ", "The inferred temperature came out the same for every fruit: "
     "the photos only say which ripeness stage a fruit is at, and a fruit moves less than one stage in a few days."),
    ("On mangoes the model's ripeness is physical. ", "Trained on one batch, it ranks a second batch it never saw by "
     "measured flesh firmness (ρ = −0.81), but not better than the fruit's age (−0.93), and it cannot tell apart "
     "fruit of the same age."),
):  # fmt: skip
    bullet(text, lead=lead)

doc.add_heading("2. What was run", level=1)
para("Four experiments, each planned with fixed success criteria before running, on the UMIACS cluster "
     "(experiments/2026-12-03_*). Public Mendeley avocados (478 fruit, daily photos, storage at 10 °C, 20 °C and "
     "ambient ≈ 18.7 °C) for experiments 1–3; the lab's two mango batches for experiment 4. \"Held-out\" means the "
     "model never saw that storage temperature in training. Scores are CRPS in days (lower is better) and the share of "
     "fruit whose actual spoilage day fell in the model's 80 % range (ideal about 85 %). Five random seeds (three in "
     "experiment 2); paired tests resample whole fruit; * marks a difference whose 95 % interval excludes zero.")  # fmt: skip

doc.add_heading("3. Experiment 1: exact training, several photos per fruit", level=1)
rows = []
for run, label in (("gf_base", "Grid filter"), ("gf_bayes", "+ uncertain clock"), ("gf_full", "+ per-fruit speed"),
                   ("sde_full", "Latent SDE (30 Nov best)"), ("transformer", "Transformer"),
                   ("wiener", "Wiener process (reads labels)")):  # fmt: skip
    rows.append([label, *(cell(GF, run, s, cov=s == "T10") for s in SPLITS)])
table(["Model", "In-distribution", "Held-out 10 °C (80 %)", "Held-out 20 °C", "Held-out ambient"], rows,
      [2.1, 1.1, 1.5, 1.1, 1.1], highlight=1)  # fmt: skip
doc.add_picture(str(FIGS / "dec03_grid_filter.png"), width=Inches(6.9))
para("Blue: this study's models; grey: earlier models on the same splits and seeds. In-distribution scores are "
     "recalibrated on the validation fruit.", size=8.5, after=4)
for text in (
    f"Uncertain clock vs transformer, in-distribution: {diff(SIG_GF, 'E1', 'gf_bayes', 'transformer')}. Not "
    "significant: the first model with hidden dynamics to tie the transformer.",
    f"At 10 °C, per-fruit-speed model vs the Wiener process: {diff(SIG_GF, 'T10', 'gf_full', 'wiener')} (CRPS); "
    "it is 0.55 days better on median error.",
    "Learning rate mattered more than any modelling choice: at the default 1e-3 the filter had barely trained "
    "(1.38); at 1e-2 it scored 0.97 before the clock was added.",
):  # fmt: skip
    bullet(text)

doc.add_heading("4. Experiment 2: one photo plus storage (the app)", level=1)
rows = []
for run, label in (("grid_filter_fruit_fixed", "Grid filter"), ("grid_filter_fruit", "Grid filter, free stage cuts"),
                   ("transformer_fruit", "Transformer + storage"), ("transformer_fruit_blind", "Transformer, no storage")):  # fmt: skip
    rows.append([label, *(cell(OP, run, s, cov=s == "T10") for s in SPLITS)])
table(["Model", "In-distribution", "Held-out 10 °C (80 %)", "Held-out 20 °C", "Held-out ambient"], rows,
      [2.1, 1.1, 1.5, 1.1, 1.1])  # fmt: skip
doc.add_picture(str(FIGS / "dec03_one_photo.png"), width=Inches(6.9))
for text in (
    f"Storage vs none (transformer, in-distribution): {diff(SIG_OP, 'E1', 'transformer_fruit', 'transformer_fruit_blind')}.",
    f"Grid filter vs transformer, both with storage: {diff(SIG_OP, 'E1', 'grid_filter_fruit_fixed', 'transformer_fruit')}"
    f" in-distribution; {diff(SIG_OP, 'T10', 'grid_filter_fruit_fixed', 'transformer_fruit')} at 10 °C, where both "
    "are about 6 days off and cover a quarter of fruit at best.",
    "With one photo per fruit the model's stage boundaries are not pinned down; left free they collapsed onto one "
    "point and the photo stopped mattering. Fixing them in stage units solved it.",
):  # fmt: skip
    bullet(text)

doc.add_heading("5. Experiment 3: reading the temperature from two photos", level=1)
r = {k.split("|")[0] + "|" + k.split("|")[1]: v for k, v in TI.items()}
rows = []
for gap in (2, 4, 8):
    v = r.get(f"gf_full__E1|s0_g{gap}")
    if v:
        rows.append([f"{gap} days", f"{v['cold_acc']:.0%}", f"{v['t_abs_err']:.1f} °C", f"{v['crps_true']:.2f}",
                     f"{v['crps_inferred']:.2f}", f"{v['crps_default']:.2f}"])  # fmt: skip
table(["Photos apart", "Cold vs warm right", "Temperature error", "CRPS, true temp.", "CRPS, inferred",
       "CRPS, always 20 °C"], rows, [1.0, 1.2, 1.1, 1.1, 1.1, 1.2])  # fmt: skip
doc.add_picture(str(FIGS / "dec03_temperature.png"), width=Inches(6.9))
para("Left: the orange line reaches 100 % at 8 days only because the inference leans cold for every fruit, and that "
     "test set holds only cold fruit. Right: in-distribution model, all three temperatures.", size=8.5, after=4)
bullet("Caution: the forecast scores for the 2- and 4-day rows are identical to four decimals, which they should not "
       "be; the cause is not yet found, so the three CRPS columns are unverified. The temperature finding below does "
       "not depend on them.")  # fmt: skip
bullet("The inferred temperature was the same for every fruit, whatever its true storage, so the cold call is at "
       "chance. The photos only tell the model a ripeness stage, and over 2–8 days a fruit moves less than one stage; "
       "a slow fruit in the warm and a normal fruit in the cold also look the same.")  # fmt: skip

doc.add_heading("6. Experiment 4: does the learned ripeness track firmness? (mango)", level=1)
rows = [[k.replace("fall", "Fall").replace("spring", "Spring"), rho(k)] for k in (
    "fall: firmness ~ ripeness (photo series)", "fall: firmness ~ ripeness (cut-day photo)",
    "fall: firmness ~ age (days since first photo)", "fall, same day: firmness ~ ripeness (series)",
    "fall: flesh a* ~ ripeness (series)", "spring: firmness ~ ripeness (photo)")]  # fmt: skip
table(["Comparison (held-out fruit)", "Spearman ρ"], rows, [4.6, 1.2])
doc.add_picture(str(FIGS / "dec03_mango.png"), width=Inches(4.6))
lam = RIDGE["lambda=1000"]
for text in (
    "Trained on the 48 Spring mangoes only, the model ranks the 24 Fall mangoes it never saw by flesh firmness and "
    "redness. The points cluster by the day each fruit was cut: the photos show change over days, not differences "
    "between fruit of the same age.",
    f"A plain regression on the photo features agrees (Spring → Fall ρ = {lam['spring -> fall']:+.2f}; same-day "
    f"fruit {lam['fall, same cut day, leave-one-out']:+.2f}).",
    "Two earlier designs gave the wrong sign. They also trained on the Fall fruit, whose only label was \"not yet "
    "spoiled when cut\"; that rewards placing late photos at low ripeness. Unlabelled series with only that kind of "
    "label are not safe training data.",
    "The Fall batch has photos on day 0 and the cut day only, and no spoiled fruit, so days-until-spoilage could not "
    "be tested on it.",
):  # fmt: skip
    bullet(text)

doc.add_heading("7. Problems found and fixed along the way", level=1)
for lead, text in (
    ("Uncertain clock barely trained. ", "Its spread parameters hardly moved from where they started in a few hundred "
     "steps, which explains last week's over-wide ranges. The clock now trains at a higher learning rate."),
    ("Filter learning rate. ", "The default was ten times too low for the grid filter (checked on one run before the "
     "full set)."),
    ("Memory leak on CPU. ", "Choosing the best epoch by forecast score re-compiled the prediction code every epoch "
     "until the compiler ran out of memory; fixed and tested."),
    ("Collapsed stage boundaries (experiment 2) and inverted mango scale (experiment 4). ", "Both diagnosed before "
     "reporting, see above."),
    ("A faulty cluster node (tron29). ", "Every job that landed there crashed at start-up; those runs were redone "
     "elsewhere."),
):  # fmt: skip
    bullet(text, lead=lead)

doc.add_heading("8. What this means", level=1)
for lead, text in (
    ("For the paper. ", "The method claim stands in-distribution and at an unseen colder temperature; the warm "
     "held-out failure and the mango age result must be reported as they are. Temperature inference is dropped."),
    ("For the app. ", "Ask where the fruit is stored. For a fridge, one photo is not enough with these models; a "
     "second photo or real fridge data is."),
    ("Next. ", "Stabilise the uncertain clock with two training groups (fewer free offsets), then real fridge and "
     "phone-photo data from the data team."),
):  # fmt: skip
    bullet(text, lead=lead)

doc.save(str(OUT))
print(f"wrote {OUT}")
