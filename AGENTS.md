# produce-sde (package `ripen`)

Latent neural SDEs with exact first-passage likelihoods (Kolmogorov PDEs) for predicting when avocados spoil.
JAX/equinox/diffrax, Hydra configs. Start with README.md, then experiments/2026-10-28_avocado-latent-sde-vs-baselines/report.md.

## Cluster
On the UMIACS Nexus class cluster (`nexusclass00/01`), load the `umiacs` skill (`.claude/skills/umiacs/SKILL.md`)
before running anything. Nothing heavier than editing, git or reading logs runs on the login node; every
compute step goes through `run_umiacs.sh` (sbatch) or `srun`.

## Conventions
- Tests: `pytest -m "not slow"` (CPU, `JAX_PLATFORMS=cpu`); lint: `ruff check . && ruff format --check .` (line length 120).
- Raw data never enters git (`data/*` is ignored except `data/README.md`; the ingest scripts regenerate `data/manifests/`);
  split files (`configs/splits/`) and the result tables under `experiments/` do. Run outputs and logs live in the
  git-ignored `outputs/`; Word reports are written outside the repo (`../results`, see `scripts/reports/_paths.py`).
- Experiments are tracked in date order in `experiments/README.md`, one folder per study
  (`experiments/<YYYY-MM-DD>_<slug>/`: `plan.md` written before running, `submit*.sh`, `report.md`, `tables/`).
  Start one with `make new-exp SLUG=... Q="..."`; run it with `bash run_umiacs.sh exp <id> <stage>` (`--dry-run` prints
  the jobs); its outputs go to `outputs/<id>/`. Keep the index row's status and headline current.
  `python scripts/check_links.py` checks the Markdown links.
- Avocado data: `data/avocado/Avocado Ripening Dataset.xlsx` + `data/avocado/images/*.jpg` (14,710 photos, 478 fruit);
  `scripts/data/download_avocado.py` resumes. The spreadsheet has 14,722 rows; 12 photos are missing from the release.

## Agent skills

### Issue tracker

Issues live in this repo's GitHub Issues (`gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

Canonical names, unchanged. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root, created when needed. See `docs/agents/domain.md`.
