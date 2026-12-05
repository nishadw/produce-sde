# scripts/reports

Builds the plain-language Word reports. They are written outside the repository, to `../results/` (the `results`
folder next to the repo; override with `RIPEN_RESULTS_DIR`, see `_paths.py`). Each study has a `*_figs.py` script
(charts and a numbers JSON, run in the main `ripen` environment because it reads run outputs) and a `*_report.py`
script (the `.docx`, needs only `python-docx`: `pip install -e ".[reports]"`). Charts and numbers go to
`outputs/report_figures/`; the reports read them from there. Run from the repo root, after the study's runs and
summaries exist in `outputs/`.

| Report in `../results/` | Build |
|---|---|
| `2026-10-28_avocado-latent-sde-vs-baselines.docx` | `avocado_fig_transfer.py`, `avocado_fig_compare.py`, `avocado_fig_heldout.py`, then `avocado_report.py` |
| `2026-11-06_mango-photo-vs-microwave.docx` | `mango_figs.py`, then `mango_report.py` (prose numbers are typed from `outputs/mango/summary.md`) |
| `2026-11-10_avocado-microwave-scanner-views.docx` | `a2sl_views_figs.py`, then `a2sl_views_report.py` |
| `2026-11-12_views-time-series-models-and-aml.docx` | `views_aml_figs.py`, then `views_aml_report.py` |
| `2026-11-13_results-brief-ode-sde-aml.docx` | `views_aml_figs.py`, `brief_figs.py`, then `brief_report.py` |
| `2026-11-18_half-synthetic-vs-no-photo.docx` | `scripts/analysis/a2sl_pop_compare.py`, `synth_figs.py`, then `synth_report.py` |
| `2026-11-19_all-avocados-real-photos.docx` | `scripts/analysis/a2sl_all_compare.py`, `all_figs.py`, then `all_report.py` |
| `2026-11-21_progress-report.docx` | `scripts/analysis/a2sl_all_compare.py`, `all_figs.py`, then `progress_report.py` |
| `2026-11-22_background-removal.docx` | `scripts/analysis/a2sl_improve_compare.py`, `fruit_mask_figure.py`, then `improve_report.py` (styles in `_docstyle.py`) |
| `2026-11-23_one-photo-phase1.docx` | `experiments/2026-11-22_one-photo-app/submit.sh` (runs + `scripts/analysis/one_photo_compare.py`), `one_photo_figure.py --run latent_sde_fruit --seed 2`, then `one_photo_report.py` |
| `2026-12-05_project-overview.docx` | plain-language overview for the professor: `dec03_figs.py`, then `overview_report.py` |
| `2026-12-04_paper-experiments.docx` | the four `experiments/2026-12-03_*` studies (tables in git), `dec03_figs.py`, then `dec03_report.py` |
| `2026-11-14_repo-audit.docx` | `audit_report.py` (hand-written; no charts) |

Example:

```bash
python scripts/reports/brief_figs.py      # outputs/report_figures/br_*.png + brief_numbers.json
python scripts/reports/brief_report.py    # ../results/2026-11-13_results-brief-ode-sde-aml.docx
```
