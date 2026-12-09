# Mango follow-ups (2026-12-06)

**Status:** done ([report](report.md)) · **Outputs:** `outputs/2026-12-06_mango-followups/` · **Run:** `bash run_umiacs.sh exp mango-followups main`

## Question
Does the multimodal training gain come from firmness or the microwave, and does it survive when the fruit's age is hidden?

## Why
In 2026-12-05 training with microwave + firmness improved photo-only forecasts (0.083 → 0.076, ✱), but without firmness the
multimodal model was worse (0.090), and every grid filter knew the study day, so the best it could do was tie the
known-age reference. Two runs were missing: photo + firmness without the microwave, and any test with age hidden.

## Arms (grid filter as 2026-12-05; 6 folds, seeds 1–3; scored as 2026-11-06)
| Run | Age at test | Trained on | Tested with |
|---|---|---|---|
| `photo_firm` (history) | known | photo + firmness | photo |
| `photo_only_snap` | hidden | photo | photo |
| `photo_firm_snap` | hidden | photo + firmness | photo |
| `mm_photo_snap` | hidden | photo + microwave + firmness | photo |
| linked: 2026-12-05 `photo_only`, `mm_photo`; 2026-11-06 transformer photo and SAMD student; references | | | |

"Age hidden" = snapshots: one visit at t = 0, no study day, as the 2026-11-06 transformers (`load_mango(history=False)`).

## Success criteria (fixed before running)
1. With age hidden, `mm_photo_snap` or `photo_firm_snap` beats `photo_only_snap` (paired fruit bootstrap, CI excludes 0).
2. With age hidden, the best grid filter beats the photo → age reference (0.182) and the SAMD student (0.203).
3. Reported either way: `mm_photo` (12-05) vs `photo_firm`, the microwave's own training contribution.

## Log
- 2026-12-06: planned.
- 2026-12-06: done; see report.md.
