"""Project overview for the professor: what we built, what we tested, what we found (report env).

Plain language, about four pages. Reads the 2026-12-03 charts from outputs/report_figures (dec03_figs.py) and the
lecture schematic. Writes 2026-12-05_project-overview.docx to ../results.

python scripts/reports/dec03_figs.py && python scripts/reports/overview_report.py
"""

from _docstyle import GREY, bullet, doc, para, table
from _paths import FIGS, REPO, RESULTS
from docx.shared import Inches

OUT = RESULTS / "2026-12-05_project-overview.docx"
FAN = REPO / "foundations" / "lecture" / "build" / "img" / "ripening_fan.png"

doc.add_paragraph("Predicting When Produce Spoils: Project Overview", style="Title")
para("CMSC 498Z · Nishad Wajge · 5 December 2026", color=GREY, size=9.5, after=6)

# ---------------------------------------------------------------------------------------------------------------------
doc.add_heading("1. The question", level=1)
para("Given a few photos of a fruit (and, in the lab, microwave scans), we want to forecast the day it spoils. We want a "
     "range of days with honest odds, not one number: if the model says \"80 % chance it spoils between day 5 and "
     "day 8\", that should come true about 80 % of the time. We also want the forecast to hold when storage changes, "
     "for example when someone moves fruit into a fridge the model never saw in training.")  # fmt: skip

doc.add_heading("2. The data", level=1)
table(["Dataset", "Fruit", "What we have", "How we used it"], [
    ["Public avocados (Mendeley)", "478", "Daily photos, expert ripeness stage 1–5, three storage temperatures "
     "(10 °C, 20 °C, room ≈ 18.7 °C)", "Main test bed; the only set with different temperatures"],
    ["Lab avocados (A2SL)", "15", "Photos and microwave scans every other day", "Dropped for comparisons: spoilage "
     "labels were set by calendar day, not by looking at each fruit"],
    ["Lab mangoes, spring 2026", "48", "Microwave scans every other day; photo, firmness and stage when cut",
     "Multimodal experiments"],
    ["Lab mangoes, fall 2026", "24", "Photos on day 0 and the cut day; flesh firmness, sugar, colour",
     "Testing whether the model's ripeness matches firmness"],
], [1.6, 0.5, 2.6, 2.2], size=8.5)  # fmt: skip

# ---------------------------------------------------------------------------------------------------------------------
doc.add_heading("3. The model in plain words", level=1)
para("We give each fruit a hidden ripeness number R. R rises over time with some randomness, and the fruit spoils "
     "the first time R crosses a line. The photos (and other sensors) tell the model where R is right now. Three ideas "
     "make this model different from a black-box network:")  # fmt: skip
for lead, text in (
    ("A temperature clock from chemistry. ", "Warmer fruit ripen faster. We use the Arrhenius law, the standard "
     "rate-versus-temperature rule for chemical reactions, to speed up or slow down the same ripening process. The "
     "model never has to learn cold storage from scratch."),
    ("Exact probabilities. ", "Because R is a single number, we can track its full probability distribution on a "
     "grid of 160 points and update it exactly between photos (a \"grid filter\"). Most similar models use an "
     "approximation that biased our early results."),
    ("Honest uncertainty about the clock. ", "The model keeps a range of plausible clock speeds, so its forecasts "
     "widen at temperatures it never trained on instead of guessing confidently."),
):  # fmt: skip
    bullet(text, lead=lead)
doc.add_picture(str(FAN), width=Inches(6.2))
para("Schematic with made-up data. Left: hidden ripeness rises faster in the warm; spoilage happens when it crosses "
     "the dashed line. Right: the spread of spoilage days that results at each temperature.", size=8.5, after=4)

doc.add_heading("How we tested", level=2)
para("We compared against a transformer (a strong black-box network), a classical degradation model from "
     "engineering reliability (the Wiener process), and simple references such as \"we know the fruit's age\". The "
     "main score is CRPS, the average error of the whole forecast in days (lower is better). We also report how often "
     "the real spoilage day fell inside the 80 % range. A \"held-out\" temperature means the model never saw it in "
     "training. Every result averages 3 to 5 training runs, and we only call a difference real when a fruit-level "
     "statistical test says so.")  # fmt: skip

# ---------------------------------------------------------------------------------------------------------------------
doc.add_heading("4. What we found", level=1)
table(["Question", "Answer"], [
    ["Does the chemistry clock help with a new temperature?", "Yes. It cut error 1.5–2.4× compared with clocks "
     "without the Arrhenius law."],
    ["Can the exact model match the transformer on familiar data?", "Yes, statistically tied (0.83 vs 0.74 CRPS)."],
    ["Which model handles cold storage (10 °C, never trained on)?", "Ours: 2.05 CRPS with 98 % of fruit inside the "
     "80 % range. The transformer: 7.36 and 16 %."],
    ["Does it handle the two warm held-out temperatures?", "No. Forecasts became unstable (3–5 CRPS). This is the main "
     "open problem."],
    ["From one photo, what matters most?", "Knowing where the fruit is stored: it cut the transformer's error from "
     "1.85 to 1.06."],
    ["Can two photos tell the storage temperature?", "No. The model guessed about 16 °C for every fruit."],
    ["Is the hidden ripeness a real physical quantity?", "On mangoes it ranked fruit from a new batch by measured "
     "firmness (correlation −0.81), but knowing the fruit's age did slightly better (−0.93)."],
    ["Does an extra lab sensor in training help photo-only forecasts?", "A little, and only through firmness: 0.083 → "
     "0.076 (mango score). Earlier teacher-student methods never helped."],
], [3.0, 3.9], size=8.5)  # fmt: skip
doc.add_picture(str(FIGS / "dec03_grid_filter.png"), width=Inches(6.9))
para("Avocado forecasts, several photos per fruit. Blue bars: our exact model and its variants. Grey: comparison "
     "models. The uncertain clock wins at 10 °C and fails at the two warm held-out temperatures.", size=8.5, after=4)

# ---------------------------------------------------------------------------------------------------------------------
doc.add_heading("5. What we learned", level=1)
for lead, text in (
    ("Physics earns its place when data run out. ", "On familiar data a black box does as well. At a colder "
     "temperature, only the models with a temperature law stayed calibrated."),
    ("The photos say where a fruit is, not how fast it moves. ", "Our photo features capture the ripeness stage. "
     "They cannot tell two fruit of the same age apart, and they cannot reveal temperature."),
    ("Careful testing changed the story several times. ", "Fixed success criteria and fruit-level tests caught "
     "bugs that had produced false wins (a data-handling error that dropped spoiled fruit, a photo-lookup error, "
     "under-trained settings). Removing expert stage labels from the test inputs showed our first comparison had "
     "flattered our model."),
    ("The lab data are small. ", "15 to 72 fruit from single batches, at one temperature, with lab cameras. Most "
     "multimodal claims rest on 48 mangoes."),
):  # fmt: skip
    bullet(text, lead=lead)

doc.add_heading("6. Next steps", level=1)
for text in (
    "Fix the warm-temperature failure: let the clock learn fewer free parameters when only two temperatures train it.",
    "Separate the microwave's effect from firmness's effect in the multimodal model, and test with the fruit's age "
    "hidden.",
    "Data we need: fruit followed until they spoil, some stored in a real fridge with a temperature logger, phone "
    "photos, and a non-destructive firmness reading at each visit.",
):  # fmt: skip
    bullet(text)
para("Code, plans and every result table: github.com/nishadw/produce-sde (branch frailty-clock), experiments/ folder.",
     size=9, color=GREY)  # fmt: skip

doc.save(str(OUT))
print(f"wrote {OUT}")
