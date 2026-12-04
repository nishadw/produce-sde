#!/usr/bin/env bash
# One photo + storage (2026-12-03): see plan.md. 4 models x {E1, T10, T20, Tamb} x seeds 1-3, fruit-only features
# -> outputs/<id>/<model>_fruit[<tag>]__<split>/seed<s>/, then recalibration + tables.
#   bash run_umiacs.sh exp one-photo-storage smoke | main | summary   (RIPEN_OP_MODELS="a b" limits main to those models)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
ID=2026-12-03_one-photo-storage
OUT=outputs/$ID
OP="$PY scripts/run/one_photo.py --features fruit --skip-lab --out $OUT"
SEL="'train.select_n_obs=[1]' train.lr=1e-2 train.patience=40 train.epochs=120"
declare -A MODEL=(
  [transformer]="--model transformer --keep-storage"
  [transformer_blind]="--model transformer --tag _blind"
  [grid_filter]="--model grid_filter --keep-storage"
  [grid_filter_full]="--model grid_filter --keep-storage --tag _full"
  [grid_filter_fixed]="--model grid_filter --keep-storage --tag _fixed"
  [grid_filter_full_fixed]="--model grid_filter --keep-storage --tag _full_fixed"
)
FULL="model.clock=bayes_arrhenius train.clock_lr_mult=3 model.frailty=true"
# fixed_thresholds: one photo per fruit leaves the stage spacing unidentified; free thresholds collapsed onto one point
# (inspect_one_photo_gf.py), so the photo said nothing about ripeness. Pinned to stage units, as in the recovery test.
declare -A EXTRA=([grid_filter]="$SEL" [grid_filter_full]="$SEL $FULL" [grid_filter_fixed]="$SEL model.fixed_thresholds=true"
                  [grid_filter_full_fixed]="$SEL $FULL model.fixed_thresholds=true")

VARS='grid_filter_fruit_fixed="grid filter (stage units)" grid_filter_fruit_full_fixed="grid filter, full (stage units)" grid_filter_fruit="grid filter (free thresholds)" grid_filter_fruit_full="grid filter, full (free thresholds)" transformer_fruit="transformer + storage" transformer_fruit_blind="transformer, no storage"'
PAIRS="grid_filter_fruit_fixed:transformer_fruit grid_filter_fruit_full_fixed:transformer_fruit grid_filter_fruit_full_fixed:grid_filter_fruit_fixed transformer_fruit:transformer_fruit_blind grid_filter_fruit_full:grid_filter_fruit"
POST="$PY scripts/analysis/recalibrate.py $OUT && $PY scripts/analysis/study_summary.py --root $OUT --layout run_first --title 'One photo + storage' --variants $VARS --pair $PAIRS --out $OUT/tables"

stage_main() {
  local deps=() m s seed j
  for m in "${!MODEL[@]}"; do for s in E1 T10 T20 Tamb; do
    [[ -n "${RIPEN_OP_MODELS:-}" && " $RIPEN_OP_MODELS " != *" $m "* ]] && continue  # e.g. RIPEN_OP_MODELS="grid_filter"
    [[ -n "${RIPEN_OP_SPLITS:-}" && " $RIPEN_OP_SPLITS " != *" $s "* ]] && continue  # e.g. RIPEN_OP_SPLITS="T10"
    local cmd="fail=0; for seed in 1 2 3; do $OP ${MODEL[$m]} --split $s --seed \$seed ${EXTRA[$m]:-} || fail=1; done; exit \$fail"
    if [[ $m == transformer* || "${RIPEN_OP_CPU:-0}" == 1 ]]; then  # RIPEN_OP_CPU=1: grid filter on CPU too
      j=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=08:00:00 submit "op-$m-$s" "export JAX_PLATFORMS=cpu; $cmd")
    else
      j=$(RIPEN_TIME=16:00:00 submit "op-$m-$s" "$cmd")
    fi
    JOBS[op_${m}_$s]=$j; deps+=("$j")
  done; done
  [[ $LOCAL -eq 1 ]] && { bash -c "$POST"; return; }
  JOBS[summary]=$(RIPEN_GPU=none RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --dependency=afterany:$(IFS=:; echo "${deps[*]}")" \
    submit op-summary "export JAX_PLATFORMS=cpu && $POST")
}

stage_smoke() {
  local cmds=() m
  for m in "${!MODEL[@]}"; do
    cmds+=("$OP ${MODEL[$m]} --split T10 --seed 1 ${EXTRA[$m]:-} train=smoke --out $OUT/smoke")
  done
  JOBS[smoke]=$(RIPEN_TIME=02:00:00 submit op-smoke "set -e; $(printf '%s; ' "${cmds[@]}")")
}

stage_summary() { JOBS[summary]=$(RIPEN_GPU=none submit op-summary "export JAX_PLATFORMS=cpu && $POST"); }

case "${1:-}" in
  main) stage_main ;;
  smoke) stage_smoke ;;
  summary) stage_summary ;;
  *) echo "usage: $0 smoke|main|summary [--dry-run|--local]" >&2; exit 2 ;;
esac
report_jobs
