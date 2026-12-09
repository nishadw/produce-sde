#!/usr/bin/env bash
# Avocado: latent SDE vs baselines (E0-E6, Rounds 1, 2, 2b, new baselines, recalibration, sparse rerun). Outputs: outputs/runs, outputs/avocado/{round1,round2,baselines,baselines_sweep}, outputs/summary.md.
# Run from anywhere: bash experiments/2026-10-28_avocado-latent-sde-vs-baselines/submit.sh <stage> [--dry-run|--local]   (or: bash run_umiacs.sh exp 2026-10-28_avocado-latent-sde-vs-baselines <stage>)
# Stages: synthetic e1 e2 e3 e4 e6 summary seeds r2 r2b nb-sweep nb recal sparse all
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"; parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"

MODELS=(latent_ode latent_sde transformer)  # the model set from 2026-11-17 (CAML-KD / SAMD train these)

stage_synthetic() { JOBS[synthetic]=$(submit synthetic "$PY scripts/run/synthetic_recovery.py"); }

stage_e1() {
  for m in "${MODELS[@]}"; do JOBS[e1_$m]=$(submit "e1-$m" "$PY scripts/run/train.py model=$m data=avocado"); done
  JOBS[e1_labels]=$(submit "e1-labels-only" "$PY scripts/run/train.py model=latent_sde data=avocado +experiment=labels_only")
}

stage_e2() {
  JOBS[e2_pde]=$(submit e2-pde "$PY scripts/run/train.py model=latent_sde data=avocado model.event_likelihood=pde run_name=latent_sde_avocado_pde")
  JOBS[e2_mc]=$(submit e2-mc "$PY scripts/run/train.py model=latent_sde data=avocado model.event_likelihood=mc run_name=latent_sde_avocado_mc")
  JOBS[e2_synth_pde]=$(submit e2-synth-pde "$PY scripts/run/train.py model=latent_sde data=synthetic model.event_likelihood=pde run_name=latent_sde_synthetic_pde")
  JOBS[e2_synth_mc]=$(submit e2-synth-mc "$PY scripts/run/train.py model=latent_sde data=synthetic model.event_likelihood=mc run_name=latent_sde_synthetic_mc")
}

stage_e3() {
  for g in T10 T20 Tamb; do
    for m in latent_sde transformer; do JOBS[e3_${m}_$g]=$(submit "e3-$m-$g" "$PY scripts/run/train.py model=$m data=avocado +experiment=logo splits.held_out=$g"); done
    for c in group fixed; do JOBS[e3_clock_${c}_$g]=$(submit "e3-clock-$c-$g" "$PY scripts/run/train.py model=latent_sde data=avocado +experiment=logo splits.held_out=$g model.clock=$c run_name=latent_sde_avocado_logo_${g}_clock_$c"); done
  done
}

stage_e4() {
  for k in 2 3; do for m in latent_ode latent_sde transformer; do JOBS[e4_${m}_$k]=$(submit "e4-$m-every$k" "$PY scripts/run/train.py model=$m data=avocado +experiment=sampling_every$k"); done; done
  # photo-count curves come from e1's metrics_by_n_obs.json; evaluating daily-trained models on sparser visits:
  local deps=(); for m in latent_ode latent_sde transformer; do [[ -n "${JOBS[e1_$m]:-}" && "${JOBS[e1_$m]}" != local ]] && deps+=("${JOBS[e1_$m]}"); done
  JOBS[e4_eval]=$(submit e4-eval "for m in latent_ode latent_sde transformer; do for k in 2 3; do $PY scripts/run/evaluate.py outputs/runs/\${m}_avocado --every \$k; done; done" "${deps[@]}")
}

stage_e6() {
  # the raw A2SL data (scans, photos) is not in git; without it e6 would fail and block summary
  [[ -f data/a2sl/scans_avocado_jun2023.npz ]] || { echo "e6 skipped: data/a2sl not present (docs/data/data_a2sl.md)" >&2; return; }
  for m in latent_sde transformer; do JOBS[e6_$m]=$(submit "e6-$m" "$PY scripts/run/train.py model=$m data=a2sl horizon=20 train.batch_size=8"); done
  JOBS[e6_gen]=$(submit e6-generative "$PY scripts/run/train.py model=latent_sde data=a2sl horizon=20 train.batch_size=8 model.decode_features=true run_name=latent_sde_a2sl_generative")
}

# Independent multi-seed rerun of every avocado experiment (e1-e4), written to outputs/avocado/round1/seed<s>/<run>
# so outputs/runs is never touched. One job per run, looping over seeds; RIPEN_SEEDS overrides the seed list.
AVOCADO_RUNS=()
for m in "${MODELS[@]}"; do AVOCADO_RUNS+=("model=$m"); done
AVOCADO_RUNS+=("model=latent_sde +experiment=labels_only"
  "model=latent_sde model.event_likelihood=pde run_name=latent_sde_avocado_pde"
  "model=latent_sde model.event_likelihood=mc run_name=latent_sde_avocado_mc")
for g in T10 T20 Tamb; do
  for m in latent_sde transformer; do AVOCADO_RUNS+=("model=$m +experiment=logo splits.held_out=$g"); done
  for c in group fixed; do AVOCADO_RUNS+=("model=latent_sde +experiment=logo splits.held_out=$g model.clock=$c run_name=latent_sde_avocado_logo_${g}_clock_$c"); done
done
for k in 2 3; do for m in latent_ode latent_sde transformer; do AVOCADO_RUNS+=("model=$m +experiment=sampling_every$k"); done; done

stage_seeds() {
  local seeds="${RIPEN_SEEDS:-1 2 3 4 5}" i=0 deps=()
  local runs; mapfile -t runs < <(filter_runs "${AVOCADO_RUNS[@]}")
  for args in "${runs[@]}"; do
    local data="data=avocado"; [[ " $args " == *" data="* ]] && data=""
    local cmd="fail=0; for s in $seeds; do $PY scripts/run/train.py $data $args seed=\$s +train.seed=\$s 'out_dir=outputs/avocado/round1/seed'\$s'/\${run_name}' || fail=1; done; exit \$fail"
    JOBS[seeds_$i]=$(submit "seeds-$i" "$cmd"); [[ "${JOBS[seeds_$i]}" != local ]] && deps+=("${JOBS[seeds_$i]}"); i=$((i + 1))
  done
  # afterany: one failed seed should not block the table for the rest
  if [[ $LOCAL -eq 1 ]]; then "$PY" scripts/analysis/summarize_seeds.py; else
    local dep=""; [[ ${#deps[@]} -gt 0 ]] && dep="--dependency=afterany:$(IFS=:; echo "${deps[*]}")"
    JOBS[seeds_summary]=$(sbatch --parsable --job-name=ripen-seeds-summary --output="outputs/logs/%x-%j.out" --time=00:30:00 \
      --cpus-per-task=1 --mem=4G --account="$RIPEN_ACCOUNT" --partition="$RIPEN_PARTITION" --qos="$RIPEN_QOS" $dep \
      --wrap="cd '$RIPEN_ROOT' && source '$RIPEN_ENV/bin/activate' && $PY scripts/analysis/summarize_seeds.py")
  fi
}

# Round 2: the latent SDE with the guided posterior (E0 fix), ResNet-18 features, in-distribution + held-out groups.
R2_GUIDE="model.posterior_guidance=true model.event_mean=log_mean"
R2_RUNS=("model=latent_sde $R2_GUIDE run_name=latent_sde_avocado_guided_r18")
for g in T10 T20 Tamb; do
  R2_RUNS+=("model=latent_sde +experiment=logo splits.held_out=$g $R2_GUIDE run_name=latent_sde_avocado_logo_${g}_guided_r18")
done
# Round 2b: the rest of E2-E4 and E6 for the main model (guided, ResNet-18), same root, same seeds
R2B_RUNS=("model=latent_sde $R2_GUIDE +experiment=labels_only run_name=latent_sde_avocado_labels_only_guided_r18"
  "model=latent_sde $R2_GUIDE model.event_likelihood=mc run_name=latent_sde_avocado_mc_guided_r18")
for g in T10 T20 Tamb; do for c in group fixed; do
  R2B_RUNS+=("model=latent_sde $R2_GUIDE +experiment=logo splits.held_out=$g model.clock=$c run_name=latent_sde_avocado_logo_${g}_clock_${c}_guided_r18")
done; done
for k in 2 3; do R2B_RUNS+=("model=latent_sde $R2_GUIDE +experiment=sampling_every$k run_name=latent_sde_avocado_every${k}_guided_r18"); done
A2SL_ARGS="data=a2sl horizon=20 train.batch_size=8"
R2B_RUNS+=("model=latent_sde $A2SL_ARGS $R2_GUIDE run_name=latent_sde_a2sl_guided_r18")

# Transformer baseline: pilot/sweep on seed 1, then 5 seeds
# on E1, E3 (3 held-out groups), E4 (every 2nd / 3rd day) and A2SL -> outputs/avocado/baselines/
read -r -a NB_MODELS <<< "${RIPEN_NB_MODELS:-transformer}"
NB_SWEEP=("model=transformer run_name=sweep_tf_d64_l2" "model=transformer model.d_model=32 model.layers=1 run_name=sweep_tf_d32_l1"
  "model=transformer train.lr=3e-4 run_name=sweep_tf_d64_l2_lr3e-4" "model=transformer model.d_model=64 model.layers=3 run_name=sweep_tf_d64_l3")
# chosen by val CRPS on the seed-1 sweep (outputs/avocado/baselines_sweep/): transformer d=32, 1 layer
NB_ARGS_transformer="${NB_ARGS_transformer:-model.d_model=32 model.layers=1}"
nb_runs() {
  NB_RUNS=()
  for m in "${NB_MODELS[@]}"; do
    local extra_var="NB_ARGS_$m" x; x="${!extra_var:-}"
    NB_RUNS+=("model=$m $x")
    for g in T10 T20 Tamb; do NB_RUNS+=("model=$m $x +experiment=logo splits.held_out=$g"); done
    for k in 2 3; do NB_RUNS+=("model=$m $x +experiment=sampling_every$k"); done
    NB_RUNS+=("model=$m $x data=a2sl horizon=20 train.batch_size=8")
  done
}

stage_r2() { RIPEN_SUMMARY_ARGS="--suffix _guided_r18" seed_jobs r2 outputs/avocado/round2 "${R2_RUNS[@]}"; }
stage_r2b() { RIPEN_SUMMARY_ARGS="--suffix _guided_r18" seed_jobs r2b outputs/avocado/round2 "${R2B_RUNS[@]}"; }
# the transformer is small: run it on CPU (RIPEN_GPU=none, JAX_PLATFORMS=cpu) so they don't queue behind GPU jobs
stage_nb_sweep() {
  local runs=("${NB_SWEEP[@]}"); [[ -n "${RIPEN_SWEEP_FILTER:-}" ]] && mapfile -t runs < <(printf '%s\n' "${NB_SWEEP[@]}" | grep -E "$RIPEN_SWEEP_FILTER")
  RIPEN_MEM=32G RIPEN_GPU=none JAX_PLATFORMS=cpu RIPEN_SEEDS=1 seed_jobs nbsweep outputs/avocado/baselines_sweep "${runs[@]}"
}
stage_nb() { nb_runs; RIPEN_MEM=32G RIPEN_GPU=none JAX_PLATFORMS=cpu seed_jobs nb outputs/avocado/baselines "${NB_RUNS[@]}"; }

stage_recal() {
  JOBS[recal]=$(submit recal "$PY scripts/analysis/recalibrate.py outputs/avocado/round1 && $PY scripts/analysis/summarize_seeds.py --recal")
}

# Rerun only the photo-every-2nd/3rd-day runs (e4, round1, round2, baselines), then recalibrate and re-summarise.
stage_sparse() {
  export RIPEN_RUN_FILTER="sampling_every"
  stage_e4; stage_seeds; stage_r2b; stage_nb
  local deps=(); for k in "${!JOBS[@]}"; do [[ $k == seeds_[0-9]* && "${JOBS[$k]}" != local ]] && deps+=("${JOBS[$k]}"); done
  JOBS[sparse_recal]=$(submit sparse-recal "$PY scripts/analysis/recalibrate.py outputs/avocado/round1 && $PY scripts/analysis/summarize_seeds.py && $PY scripts/analysis/summarize_seeds.py --recal" "${deps[@]}")
  unset RIPEN_RUN_FILTER
}

stage_summary() {
  local deps=(); for j in "${JOBS[@]}"; do [[ "$j" != local ]] && deps+=("$j"); done
  JOBS[summary]=$(submit summary "$PY scripts/analysis/summarize.py" "${deps[@]}")
}


case "${1:-}" in
  synthetic) stage_synthetic ;;
  e1) stage_e1 ;;
  e2) stage_e2 ;;
  e3) stage_e3 ;;
  e4) stage_e4 ;;
  e6) stage_e6 ;;
  summary) stage_summary ;;
  seeds) stage_seeds ;;
  r2) stage_r2 ;;
  r2b) stage_r2b ;;
  nb-sweep) stage_nb_sweep ;;
  nb) stage_nb ;;
  recal) stage_recal ;;
  sparse) stage_sparse; stage_summary ;;
  seeds-summary) "$PY" scripts/analysis/summarize_seeds.py ;;
  all) stage_synthetic; stage_e1; stage_e2; stage_e3; stage_e4; stage_e6; stage_summary ;;
  *) echo "usage: $0 <stage> [--dry-run|--local]; stages: synthetic e1 e2 e3 e4 e6 summary seeds r2 r2b nb-sweep nb recal sparse all" >&2; exit 2 ;;
esac
report_jobs
