"""Start a new study: ``experiments/<YYYY-MM-DD>_<slug>/`` with a plan, a report stub and a submit script, plus a
``planned`` row at the bottom of the chronological index ``experiments/README.md``.

    python scripts/new_experiment.py frailty-clock --question "Does a per-fruit clock close the gap?"
    make new-exp SLUG=frailty-clock Q="Does a per-fruit clock close the gap?"

Write the plan (question, setup, success criteria) before running anything; run outputs go to ``outputs/<id>/``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MARKER = "<!-- new-exp: rows are added above this line -->"
SLUG = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")

PLAN = """# {title} ({date})

**Status:** planned · **Outputs:** `outputs/{sid}/` · **Run:** `bash run_umiacs.sh exp {sid} <stage>`

## Question
{question}

## Setup
- Data and splits:
- Models and settings:
- Seeds:

## Success criteria (fixed before running)
-

## Log
- {date}: planned.
"""

REPORT = """# {title}: results

Plan: [plan.md](plan.md). Tables: [`tables/`](tables). Run outputs: `outputs/{sid}/` (cluster).

## Verdict against the success criteria

## Results

## What this changes
"""

SUBMIT = """#!/usr/bin/env bash
# {title} ({date}): see plan.md. Every run writes under outputs/{sid}/.
#   bash run_umiacs.sh exp {sid} <stage> [--dry-run|--local]
set -euo pipefail
source "$(dirname "${{BASH_SOURCE[0]}}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${{ARGS[@]+"${{ARGS[@]}}"}}"
OUT=outputs/{sid}

stage_main() {{
  # one job per run; seed_jobs loops seeds inside the job and adds a summary job
  seed_jobs main "$OUT" "model=latent_sde"
}}

case "${{1:-}}" in
  main) stage_main ;;
  *) echo "usage: $0 main [--dry-run|--local]" >&2; exit 2 ;;
esac
report_jobs
"""


def create(slug: str, root: Path = REPO, date: str | None = None, question: str = "") -> str:
    """Scaffold the study and add its index row; returns the study id ``<date>_<slug>``."""
    if not SLUG.match(slug or ""):
        raise ValueError(f"slug must be lowercase words joined by '-', got {slug!r}")
    date = date or dt.date.today().isoformat()
    sid = f"{date}_{slug}"
    exp = Path(root) / "experiments"
    index = exp / "README.md"
    text = index.read_text()
    if MARKER not in text:
        raise ValueError(f"{index} has no line {MARKER!r}; add it below the last table row")
    d = exp / sid
    if d.exists():
        raise FileExistsError(d)
    title = slug.replace("-", " ").capitalize()
    fill = dict(title=title, date=date, sid=sid, question=question or "TODO: the one question this study answers.")
    (d / "tables").mkdir(parents=True)
    (d / "tables" / ".gitkeep").touch()
    (d / "plan.md").write_text(PLAN.format(**fill))
    (d / "report.md").write_text(REPORT.format(**fill))
    (d / "submit.sh").write_text(SUBMIT.format(**fill))
    row = f"| {date} | [{slug}]({sid}/plan.md) | planned | {question or '—'} | — | `outputs/{sid}/` |"
    index.write_text(text.replace(MARKER, f"{row}\n{MARKER}", 1))
    return sid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slug", help="lowercase-words-with-dashes, e.g. frailty-clock")
    ap.add_argument("--question", "-q", default="")
    ap.add_argument("--date", default=None, help="YYYY-MM-DD; default today")
    a = ap.parse_args()
    sid = create(a.slug, date=a.date, question=a.question)
    print(f"created experiments/{sid}/ (plan.md, report.md, submit.sh, tables/) and its row in experiments/README.md")


if __name__ == "__main__":
    main()
