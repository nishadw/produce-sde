#!/usr/bin/env bash
# Frailty clock (2026-11-30): see plan.md. 7 variants x {E1, T10, T20, Tamb} x seeds 1-5 -> outputs/<id>/seed<s>/<variant>__<split>.
#   bash run_umiacs.sh exp frailty-clock main [--dry-run]     # everything, then recalibration + tables
#   bash run_umiacs.sh exp frailty-clock smoke                # one short job: every variant, 2 optimiser steps, E1 + T10
#   bash run_umiacs.sh exp frailty-clock summary              # just the tables (after main)
# RIPEN_RUN_FILTER=<regex> keeps only matching runs (e.g. 'sde_full' or '__T10').
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
ID=2026-11-30_frailty-clock
OUT=outputs/$ID

SDE="model=latent_sde model.use_stages=false model.event_mean=log_mean"
declare -A VARIANT=(
  [sde_base]="$SDE"
  [sde_crps]="$SDE train.select_on=crps"
  [sde_frailty]="$SDE train.select_on=crps model.frailty=true"
  [sde_bayes]="$SDE train.select_on=crps model.frailty=true model.clock=bayes_arrhenius"
  [sde_full]="$SDE train.select_on=crps model.frailty=true model.clock=bayes_arrhenius model.encoder=transformer +model.encoder_kwargs.d_model=32 +model.encoder_kwargs.layers=1"
  [transformer]="model=transformer model.d_model=32 model.layers=1"
  [wiener]="model=wiener"
)
declare -A SPLIT=([E1]="" [T10]="+experiment=logo splits.held_out=T10" [T20]="+experiment=logo splits.held_out=T20"
                  [Tamb]="+experiment=logo splits.held_out=Tamb")

runs_for() {  # runs_for <variant...> -> one run-arg line per (variant, split)
  local v s
  for v in "$@"; do for s in E1 T10 T20 Tamb; do echo "${VARIANT[$v]} ${SPLIT[$s]} run_name=${v}__${s}"; done; done
}

POST="$PY scripts/analysis/recalibrate.py $OUT && $PY scripts/analysis/frailty_summary.py --root $OUT --out $OUT/tables"

stage_main() {
  local gpu cpu
  mapfile -t gpu < <(runs_for sde_base sde_crps sde_frailty sde_bayes sde_full)
  mapfile -t cpu < <(runs_for transformer wiener)
  # latent SDE on GPU (CRPS selection predicts on validation every epoch, so allow 16 h for 5 seeds);
  # transformer and Wiener are small: CPU, so they do not queue behind the GPU jobs
  RIPEN_TIME=16:00:00 RIPEN_POST_CMD="true" seed_jobs sde "$OUT" "${gpu[@]}"
  RIPEN_GPU=none RIPEN_MEM=32G RIPEN_POST_CMD="true" JAX_PLATFORMS=cpu seed_jobs base "$OUT" "${cpu[@]}"
  local deps=(); for k in "${!JOBS[@]}"; do [[ $k == *_summary || "${JOBS[$k]}" == local ]] || deps+=("${JOBS[$k]}"); done
  if [[ $LOCAL -eq 1 ]]; then bash -c "$POST"; return; fi
  JOBS[summary]=$(sbatch --parsable --job-name=ripen-frailty-summary --output="outputs/logs/%x-%j.out" --time=01:00:00 \
    --cpus-per-task=2 --mem=8G --account="$RIPEN_ACCOUNT" --partition="$RIPEN_PARTITION" --qos="$RIPEN_QOS" \
    --dependency=afterany:$(IFS=:; echo "${deps[*]}") \
    --wrap="cd '$RIPEN_ROOT' && source '$RIPEN_ENV/bin/activate' && export JAX_PLATFORMS=cpu && $POST")
}

stage_smoke() {  # every variant on E1 and T10 for 2 optimiser steps, seed 1, into outputs/<id>/smoke
  local cmds=() v s
  for v in "${!VARIANT[@]}"; do for s in E1 T10; do
    cmds+=("$PY scripts/run/train.py data=avocado ${VARIANT[$v]} ${SPLIT[$s]} train=smoke 'train.select_n_obs=[1,3]' seed=1 run_name=${v}__${s} out_dir=$OUT/smoke/${v}__${s}")
  done; done
  JOBS[smoke]=$(RIPEN_TIME=02:00:00 submit frailty-smoke "set -e; $(printf '%s; ' "${cmds[@]}")")
}

stage_summary() { JOBS[summary]=$(RIPEN_GPU=none submit frailty-summary "export JAX_PLATFORMS=cpu && $POST"); }

# rerun the latent-SDE runs matching RIPEN_RUN_FILTER (required), then the tables, e.g. after a node failure:
#   RIPEN_RUN_FILTER='run_name=sde_full__E1$' RIPEN_SBATCH_ARGS=--exclude=tron29 bash run_umiacs.sh exp frailty rerun
stage_rerun() {
  [[ -n "${RIPEN_RUN_FILTER:-}" ]] || die "rerun needs RIPEN_RUN_FILTER (a regex over the run arguments)"
  local gpu; mapfile -t gpu < <(runs_for sde_base sde_crps sde_frailty sde_bayes sde_full)
  RIPEN_TIME=16:00:00 RIPEN_POST_CMD="true" seed_jobs rerun "$OUT" "${gpu[@]}"
  local deps=(); for k in "${!JOBS[@]}"; do [[ $k == rerun_[0-9]* ]] && deps+=("${JOBS[$k]}"); done
  [[ ${#deps[@]} -gt 0 ]] || die "RIPEN_RUN_FILTER matched no latent-SDE run"
  [[ $LOCAL -eq 1 ]] && { bash -c "$POST"; return; }
  JOBS[summary]=$(RIPEN_GPU=none RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --dependency=afterany:$(IFS=:; echo "${deps[*]}")" \
    submit frailty-summary "export JAX_PLATFORMS=cpu && $POST")
}

case "${1:-}" in
  main) stage_main ;;
  smoke) stage_smoke ;;
  summary) stage_summary ;;
  rerun) stage_rerun ;;
  *) echo "usage: $0 main|smoke|summary|rerun [--dry-run|--local]" >&2; exit 2 ;;
esac
report_jobs
