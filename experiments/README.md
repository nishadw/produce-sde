# Experiments

The one log of what was run, oldest first. Each study is a folder `<YYYY-MM-DD>_<slug>/` (the date it was first run)
holding everything about it:

| File | What |
|---|---|
| `plan.md` | The question, the setup and the success criteria, written **before** running; a dated log at the bottom |
| `submit.sh`, `submit_<part>.sh` | The exact SLURM jobs: `bash run_umiacs.sh exp <id> [part] <stage> [--dry-run]` |
| `report.md` | Results and the verdict against the plan's criteria |
| `tables/`, `figures/` | The numbers and charts the report cites (copied from the cluster's `outputs/<id>/`) |

Start a study with `make new-exp SLUG=<slug> Q="<question>"`: it scaffolds the folder and adds a `planned` row below.
Update the row's status (planned → running → done, or superseded) and headline as the study moves. Run outputs stay
on the cluster (git-ignored `outputs/`); studies from 2026-11-30 on write to `outputs/<id>/`, older ones to the
folders listed. Plain-language Word reports are built by `scripts/reports/` into `../results`, outside the repo.

## Where things stand (2026-11-30)

- **Main model:** latent SDE with an exact first-passage likelihood (backward Kolmogorov PDE) and an Arrhenius clock.
  Its robust result is the clock: 1.5–2.4× lower error than ablated clocks at an unseen storage temperature. It
  loses to a small transformer in-distribution (CRPS 0.85 vs 0.74), to a Wiener degradation process at cold storage
  (5.5 vs 3.0 days), and on the lab sets nothing honest beats no-photo or known-age references.
- **Latest (2026-12-04):** exact grid-filter training + a Bayesian Arrhenius clock is tied with the transformer
  in-distribution and the best model at an unseen cold temperature (CRPS 2.05, coverage 0.98), but unstable at warm
  held-out groups. Knowing the storage is the largest single gain for one-photo forecasts. Temperature cannot be
  inferred from photos with these features. On mangoes, learned ripeness tracks flesh firmness on an unseen batch
  (ρ −0.81) but not better than age.
- **Ops:** on CPU run one process per seed (XLA's code cache grows per fold); differences under ~0.1 nats on the lab
  sets are inside run-to-run noise.

## Index

| Date | Study | Status | Question | Headline | Outputs |
|---|---|---|---|---|---|
| 2026-10-28 | [Avocado: latent SDE vs baselines](2026-10-28_avocado-latent-sde-vs-baselines/report.md) | done | Does the latent SDE with an exact first-passage likelihood and an Arrhenius clock beat baselines on the public avocado set (478 fruit, 3 temperatures)? Rounds 1–2b, 5 seeds, paired bootstrap | Arrhenius clock cuts held-out-temperature MAE 1.5–2.4× vs ablated clocks; transformer best in-distribution (0.74 vs 0.85 CRPS); Wiener process best at T10; sparse photos: ties GRU-D (corrected 2026-11-15) | `outputs/runs/`, `outputs/avocado/{round1,round2,baselines,significance}/` |
| 2026-11-06 | [Mango: photo vs microwave](2026-11-06_mango-photo-vs-microwave/report.md) | done | Do microwave scans beat photos for 48 destructively-sampled lab mangoes? | Microwave beats photo; nothing beats the known-age reference (0.077) | `outputs/mango/` |
| 2026-11-10 | [Avocado: microwave scanner views](2026-11-10_avocado-microwave-scanner-views/report.md) | done; photo rows superseded | Which scanner view predicts best on 15 lab avocados (4 tracked)? | Views 0/120/240 beat 60/180/300 (14/16 significant). **Photo rows invalid:** every visit got the fruit's last photo (fixed 2026-11-17, rerun under 2026-11-17) | `outputs/a2sl_views/`, `outputs/a2sl_aml{,_std}/` |
| 2026-11-12 | [Views × time-series models × AML](2026-11-12_views-time-series-models-and-aml/report.md) | done; photo rows superseded | Which time-series model and which teacher-student method, on both fruits? | Latent ODE best on both fruits; avocado teaching gains come from the training schedule, not the scanner. Photo rows hit by the same photo bug | `outputs/mango_views*/`, `outputs/a2sl_aml*/` |
| 2026-11-13 | [Results brief: ODE, SDE, AML](2026-11-13_results-brief-ode-sde-aml/report.md) | done; photo rows superseded | Does the scanner help once the training schedule is controlled (5 seeds)? | Scanner barely helps even the teacher (0.66 vs 0.71); gains are from the schedule | `outputs/a2sl_schedule/` |
| 2026-11-17 | [A2SL: fill-in + random start](2026-11-17_a2sl-imputation-random-start/plan.md) | done (results in plan) | Do extrapolated visits and a random start let models learn the fruit, not the calendar? | Random start is needed; linear and logistic fills add nothing; every latent model loses to the no-photo forecast (1.17). Also reruns after the photo-key and KD-gradient fixes | `outputs/a2sl_synth_rs/`, `outputs/a2sl_synth_aml/`, `outputs/a2sl_impute/` |
| 2026-11-19 | [A2SL: all 15 fruit, real photos](2026-11-19_a2sl-all-fruit/plan.md) | done (results in plan) | With every lab fruit and real photos only, does anything beat no-photo? | No honest model beats no-photo (1.15); storage-day and skin-colour matching win only via the day-rule labels / session lighting | `outputs/a2sl_all*/`, `outputs/a2sl_improve/`, `outputs/a2sl_pop_compare/` |
| 2026-11-22 | [One photo in, days out](2026-11-22_one-photo-app/plan.md) | done (results in plan + Word report) | From a single photo, no date or temperature: public-trained, then lab fine-tuned with a scanner teacher | Public: transformer 1.80–1.88 vs latent SDE 2.20–2.27, SDE intervals far too wide (98 %). Lab fine-tune is the big step (transformer 0.48–0.69, SDE 0.91); teachers within seed spread; linear/logistic fill of training fruit does not help (transformer fruit-only 0.69 → 0.82 / 0.71) | `outputs/one_photo/`, `outputs/one_photo_teacher*/` |
| 2026-11-30 | [Frailty clock](2026-11-30_frailty-clock/report.md) | done | Does a per-fruit random clock, a Bayesian Arrhenius clock and CRPS model selection close the latent SDE's gap to the transformer in-distribution and to the Wiener process at cold storage? | No. In-distribution gap to the transformer unchanged (+0.19 to +0.23 CRPS, labels removed); per-fruit speed adds nothing there. Clock uncertainty cuts T10 CRPS 4.19 → 2.52 (coverage 0.13 → 0.98), still behind Wiener (2.20), and widens intervals elsewhere. CRPS selection helps; next: exact grid-filter training | `outputs/2026-11-30_frailty-clock/` |
| 2026-12-03 | [Grid filter](2026-12-03_grid-filter/report.md) | done | Exact training: does it close the gap to the transformer and keep cold-storage extrapolation? | In-distribution tied with the transformer (0.83 vs 0.74, n.s.); best T10 result of any study (2.05, coverage 0.98; ties Wiener). Fails at warm held-out groups (3–5 CRPS, unstable): the Bayesian clock's offsets need fixing | `outputs/2026-12-03_grid-filter/` |
| 2026-12-03 | [One photo + storage](2026-12-03_one-photo-storage/report.md) | done | From one photo + storage, does a physics-clock model match the transformer, and beat it at an unseen temperature? | Storage is the largest gain measured (transformer 1.86 → 1.08). Stage-unit grid filter ties the transformer in-distribution (1.10); at 10 °C every one-photo model is ~6 days off. Free thresholds collapsed | `outputs/2026-12-03_one-photo-storage/` |
| 2026-12-03 | [Temperature from photos](2026-12-03_temperature-inference/report.md) | done | Can two photos tell how warm a fruit was stored? | No: the inferred temperature is the same for every fruit (≈ the prior midpoint); stage-level photo evidence is flat over temperature and confounded with fruit speed | `outputs/2026-12-03_temperature-inference/` |
| 2026-12-03 | [Mango: ripeness vs firmness](2026-12-03_mango-firmness/report.md) | done | Does the model's learned ripeness track measured flesh firmness on mangoes it never trained on? | Yes on a new batch: ρ = −0.81 (trained on Spring, tested on Fall), flesh redness +0.69. Age is better (−0.93) and same-day fruit cannot be ranked. Unlabelled series with only censoring inverted the scale (first two designs) | `outputs/2026-12-03_mango-firmness/` |
| 2026-12-05 | [Multimodal filter](2026-12-05_multimodal-filter/report.md) | done | Does an exact multimodal grid filter make photo-only forecasts better by training with extra sensors? | Yes, small: trained with microwave + firmness, tested photo-only 0.076 vs 0.083 ✱ (mango); ties the known-age oracle. The gain is from firmness, not the microwave. Continuous photo emission: better in-distribution on avocado, worse at 10 °C | `outputs/2026-12-05_multimodal-filter/` |
| 2026-12-06 | [Clock law](2026-12-06_clock-law/report.md) | done | Does a clock with fewer free parameters (Arrhenius without group offsets, or the Ratkowsky square-root law) fix the grid filter at warm held-out temperatures without losing cold storage? | No single clock wins: offsets give cold coverage (T10 2.05) but collapse warm; no offsets fix warm (T20 0.74) but lose cold (6.2); Ratkowsky in between, numerically unstable | `outputs/2026-12-06_clock-law/` |
| 2026-12-06 | [Rate features](2026-12-06_rate-features/report.md) | done | Do photo features trained to see ripening rate (pair-trained encoder) or calibrated colour beat ResNet features, especially at ranking same-age fruit and inferring temperature? | No feature helps: the grid filter ignores photos (same-age C 0.50 vs transformer 0.62), so forecasts come from elapsed time + clock | `outputs/2026-12-06_rate-features/` |
| 2026-12-06 | [Physics as data](2026-12-06_physics-as-data/report.md) | done | Does a black-box transformer trained on Arrhenius-warped sequences extrapolate to cold storage as well as the physics model? | Warped data help the transformer everywhere held out (T10 −0.37) but leave it ~5 CRPS behind at 10 °C: the law must be in the model | `outputs/2026-12-06_physics-as-data/` |
| 2026-12-06 | [Mango follow-ups](2026-12-06_mango-followups/report.md) | done | Does the multimodal training gain come from firmness or the microwave, and does it survive when the fruit's age is hidden? | Firmness carries the training gain (0.070 vs 0.083 ✱); the microwave hurts; with age hidden no gain survives (all ≈ 0.20) | `outputs/2026-12-06_mango-followups/` |
| 2026-12-06 | [Pinned stages](2026-12-06_pinned-stages/report.md) | done | Once the grid filter's stage thresholds are pinned so photos can move the ripeness estimate, do photos start to matter: better forecasts, same-age ranking, temperature inference? | Pinning thresholds does not make photos matter (same-age C 0.51); likely the link scale; in-distribution worse (0.91) | `outputs/2026-12-06_pinned-stages/` |
| 2026-12-08 | [Photo emission](2026-12-08_photo-emission/report.md) | done | With the photo emission anchored (stage units, fixed link sharpness, capped spread, supervised read-out), do photos finally move the grid filter's ripeness estimate? | Photos finally matter: same-age C 0.587 (was 0.50), in-dist CRPS 0.78 (MAE −0.12 ✱), temperature inferable from two photos 4 days apart (error 2.2 C, cold call 90-96 %). Cost: T10 4.0 (coverage 0.47) vs 2.0 | `outputs/2026-12-08_photo-emission/` |
| 2026-12-08 | [Generative emission](2026-12-08_generative-emission/plan.md) | running | With a generative photo emission p(x | R) (predictive coding: the filter must predict each photo from ripeness), do photos finally move the grid filter's forecast: same-age ranking, CRPS in distribution and at held-out temperatures? | — | `outputs/2026-12-08_generative-emission/` |
| 2026-12-08 | [MMRT clock](2026-12-08_mmrt-clock/plan.md) | running | Does a curved temperature law (macromolecular rate theory: Eyring plus an activation heat capacity) fix the Bayesian clock's cold/warm trade-off at held-out storage temperatures? | — | `outputs/2026-12-08_mmrt-clock/` |
| 2026-12-08 | [Two-process filter](2026-12-08_two-process/plan.md) | running | Does a two-process ripening model (colour and softening as separate diffusions with a shared per-fruit speed) let photos inform how fast a fruit softens, beating the one-dimensional generative filter? | — | `outputs/2026-12-08_two-process/` |
| 2026-12-08 | [Filter adjoint](2026-12-08_filter-adjoint/report.md) | done | Is reverse-mode differentiation of the grid filter the backward Kolmogorov solve, and does its gradient cost stay flat as the observation span grows, unlike backprop through an SDE solver? | Autodiff through the filter = the backward Kolmogorov solve (tested); gradient cost flat in the observation span (13.9 MB, 0.011 s from 8 to 256 days) vs latent SDE 262 MB, 0.19 → 0.94 s | `outputs/2026-12-08_filter-adjoint/` |
| 2026-12-08 | [Storage planning](2026-12-08_storage-planning/plan.md) | running | Given a fruit's photos, can gradient-based planning through the two-process filter find a storage-temperature schedule that beats the best constant temperature at making the fruit ready (and unspoiled) on delivery day? | — | `outputs/2026-12-08_storage-planning/` |
| 2026-12-08 | [Active sensing](2026-12-08_active-sensing/plan.md) | running | Do photo days chosen by the model (lowest expected forecast variance over photos it simulates) give better day-8 forecasts than fixed schedules, and does the per-fruit speed make the choice non-trivial? | — | `outputs/2026-12-08_active-sensing/` |
<!-- new-exp: rows are added above this line -->

## Before the studies

[`docs/research_plan.md`](../docs/research_plan.md) (the pitch, 2026-10-20), [`docs/background/theory.md`](../docs/background/theory.md)
(exactness of the censored likelihood), [`docs/archive/verifier_report.md`](../docs/archive/verifier_report.md) (independent
code check, ELBO rate-bias diagnosis). Removed on 2026-11-05: PBC2, C-MAPSS and DINOv2 arms (their data and runs are in
`/fs/class-projects/fall2026/cmsc498z/nwajge/scratch/archive_removed_2026-11-05`). Removed on 2026-11-17: every
baseline except the latent ODE / SDE and transformer (in git history before that date). The running log that lived
in `docs/progress_log.md` until 2026-11-13 is folded into this index (history: `git log -- docs/progress_log.md`).
