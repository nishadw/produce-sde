#!/usr/bin/env bash
# Multimodal filter (2026-12-05): see plan.md. Spring mangoes, 6 folds, seeds 1-3, scored as 2026-11-06.
#   bash run_umiacs.sh exp multimodal-filter smoke     # every variant, a few optimiser steps, one fold
#   bash run_umiacs.sh exp multimodal-filter main      # 4 grid-filter variants + references, then the summary
#   bash run_umiacs.sh exp multimodal-filter avocado   # continuous vs stage photo emission on avocado (E1, T10)
#   bash run_umiacs.sh exp multimodal-filter summary
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
ID=2026-12-05_multimodal-filter
OUT=outputs/$ID
PREV=outputs/mango
export RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --exclude=tron29"

GF="$PY scripts/run/mango_cv.py --model grid_filter --setting both --history --lr 1e-2 --epochs 150 --patience 40 --out $OUT"
declare -A VARIANT=(
  [photo_only]="--train-mask-mw --tag _photo_only"
  [mm_photo]="--test-mask-mw --firmness --tag _mm_photo"
  [mm_full]="--firmness --tag _mm_full"
  [mm_no_firm]="--tag _mm_no_firm"
)
POST="$PY scripts/analysis/multimodal_summary.py --root $OUT --out $OUT/tables"

link_previous() {  # 2026-11-06 transformer runs: same folds, same seeds
  local s r
  for s in 1 2 3; do mkdir -p "$OUT/seed$s"; for r in transformer_rgb transformer_samd transformer_both; do
    [[ -e "$OUT/seed$s/$r" || ! -e "$PREV/seed$s/$r" ]] || ln -s "$(pwd)/$PREV/seed$s/$r" "$OUT/seed$s/$r"
  done; done
}

stage_main() {
  link_previous
  local deps=() v j
  j=$(RIPEN_GPU=none RIPEN_TIME=01:00:00 submit mm-refs "export JAX_PLATFORMS=cpu; $PY scripts/run/mango_cv.py --model refs --out $OUT")
  deps+=("$j")
  for v in "${!VARIANT[@]}"; do
    j=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=12:00:00 submit "mm-$v" \
      "export JAX_PLATFORMS=cpu; $GF ${VARIANT[$v]} model.emission=continuous --seeds 1 2 3")
    JOBS[mm_$v]=$j; deps+=("$j")
  done
  [[ $LOCAL -eq 1 ]] && { bash -c "$POST"; return; }
  JOBS[summary]=$(RIPEN_GPU=none RIPEN_SBATCH_ARGS="$RIPEN_SBATCH_ARGS --dependency=afterany:$(IFS=:; echo "${deps[*]}")" \
    submit mm-summary "export JAX_PLATFORMS=cpu && $POST")
}

stage_smoke() {
  local cmds=() v
  for v in "${!VARIANT[@]}"; do
    cmds+=("$GF ${VARIANT[$v]} --seeds 1 --folds 0 --max-steps 3 --out $OUT/smoke model.emission=continuous")
  done
  JOBS[smoke]=$(RIPEN_GPU=none RIPEN_TIME=01:00:00 submit mm-smoke "export JAX_PLATFORMS=cpu; set -e; $(printf '%s; ' "${cmds[@]}")")
}

# avocado: continuous vs stage photo emission (the grid filter of 2026-12-03, gf_bayes settings), E1 and T10, seeds 1-3
AV="model=grid_filter train.select_on=crps 'train.select_n_obs=[1,3,5,8,12]' train.lr=1e-2 train.patience=40 train.epochs=120 model.clock=bayes_arrhenius train.clock_lr_mult=3 model.emission=continuous"
stage_avocado() {
  local runs=("$AV run_name=gf_cont__E1" "$AV +experiment=logo splits.held_out=T10 run_name=gf_cont__T10")
  RIPEN_SEEDS="1 2 3" RIPEN_TIME=16:00:00 RIPEN_POST_CMD="true" seed_jobs av "$OUT/avocado" "${runs[@]}"
}

stage_summary() { link_previous; JOBS[summary]=$(RIPEN_GPU=none submit mm-summary "export JAX_PLATFORMS=cpu && $POST"); }

case "${1:-}" in
  main) stage_main ;;
  smoke) stage_smoke ;;
  avocado) stage_avocado ;;
  summary) stage_summary ;;
  *) echo "usage: $0 main|smoke|avocado|summary [--dry-run|--local]" >&2; exit 2 ;;
esac
report_jobs
