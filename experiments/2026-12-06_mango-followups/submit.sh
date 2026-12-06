#!/usr/bin/env bash
# Mango follow-ups (2026-12-06): see plan.md.   bash run_umiacs.sh exp mango-followups main | summary
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
OUT=outputs/2026-12-06_mango-followups
PREV=outputs/2026-12-05_multimodal-filter
export RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --exclude=tron29"
GF="$PY scripts/run/mango_cv.py --model grid_filter --setting both --lr 1e-2 --epochs 150 --patience 40 --out $OUT"
declare -A VARIANT=(
  [photo_firm]="--history --train-mask-mw --firmness --tag _photo_firm"
  [photo_only_snap]="--train-mask-mw --tag _photo_only"
  [photo_firm_snap]="--train-mask-mw --firmness --tag _photo_firm"
  [mm_photo_snap]="--test-mask-mw --firmness --tag _mm_photo"
)
POST="$PY scripts/analysis/multimodal_summary.py --set followups --root $OUT --out $OUT/tables"
LINKED="age_clock rgb_clock both_clock transformer_rgb transformer_samd transformer_both grid_filter_both_photo_only_hist_trmw0 grid_filter_both_mm_photo_hist_temw0_firm"

link() { local s r; for s in 1 2 3; do mkdir -p "$OUT/seed$s"; for r in $LINKED; do
  [[ -e "$OUT/seed$s/$r" || ! -e "$PREV/seed$s/$r" ]] || ln -s "$(readlink -f "$PREV/seed$s/$r")" "$OUT/seed$s/$r"; done; done; }

stage_main() {
  link
  local deps=() v j
  for v in "${!VARIANT[@]}"; do
    j=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=12:00:00 submit "mf-$v" \
      "export JAX_PLATFORMS=cpu; $GF ${VARIANT[$v]} model.emission=continuous --seeds 1 2 3")
    deps+=("$j")
  done
  JOBS[summary]=$(RIPEN_GPU=none RIPEN_SBATCH_ARGS="$RIPEN_SBATCH_ARGS --dependency=afterany:$(IFS=:; echo "${deps[*]}")" \
    submit mf-summary "export JAX_PLATFORMS=cpu && $POST")
}
stage_summary() { link; JOBS[summary]=$(RIPEN_GPU=none submit mf-summary "export JAX_PLATFORMS=cpu && $POST"); }
case "${1:-}" in main) stage_main ;; summary) stage_summary ;; *) echo "usage: $0 main|summary" >&2; exit 2 ;; esac
report_jobs
