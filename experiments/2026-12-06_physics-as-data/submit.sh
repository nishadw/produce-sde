#!/usr/bin/env bash
# Physics as data (2026-12-06): see plan.md.   bash run_umiacs.sh exp physics-as-data main | summary
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
OUT=outputs/2026-12-06_physics-as-data
PREV=outputs/2026-12-03_grid-filter
export RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --exclude=tron29"
TF="model=transformer model.d_model=32 model.layers=1 model.group_dim=0"
declare -A VARIANT=([tf_temp]="$TF" [tf_aug]="$TF augment.arrhenius_copies=2")
declare -A SPLIT=([E1]="" [T10]="+experiment=logo splits.held_out=T10" [T20]="+experiment=logo splits.held_out=T20"
                  [Tamb]="+experiment=logo splits.held_out=Tamb")
VARS='tf_aug="transformer + Arrhenius-warped data" tf_temp="transformer, temperature input" transformer="transformer (11-30, group embedding)" gf_bayes="grid filter, Bayesian clock" wiener="Wiener (reads labels)"'
PAIRS="tf_aug:tf_temp tf_aug:gf_bayes tf_temp:transformer tf_aug:wiener"
POST="$PY scripts/analysis/recalibrate.py $OUT && $PY scripts/analysis/study_summary.py --root $OUT --title 'Physics as data' --variants $VARS --pair $PAIRS --out $OUT/tables"

link() { local s v sp; for s in 1 2 3 4 5; do mkdir -p "$OUT/seed$s"; for v in transformer gf_bayes wiener; do for sp in E1 T10 T20 Tamb; do
  [[ -e "$OUT/seed$s/${v}__$sp" ]] || ln -s "$(readlink -f "$PREV/seed$s/${v}__$sp")" "$OUT/seed$s/${v}__$sp"; done; done; done; }

stage_main() {
  link
  local runs=() v s
  for v in "${!VARIANT[@]}"; do for s in E1 T10 T20 Tamb; do runs+=("${VARIANT[$v]} ${SPLIT[$s]} run_name=${v}__$s"); done; done
  RIPEN_GPU=none RIPEN_MEM=32G RIPEN_POST_CMD="true" JAX_PLATFORMS=cpu seed_jobs pd "$OUT" "${runs[@]}"
  local deps=(); for k in "${!JOBS[@]}"; do [[ $k == pd_[0-9]* ]] && deps+=("${JOBS[$k]}"); done
  JOBS[summary]=$(RIPEN_GPU=none RIPEN_SBATCH_ARGS="$RIPEN_SBATCH_ARGS --dependency=afterany:$(IFS=:; echo "${deps[*]}")" \
    submit pd-summary "export JAX_PLATFORMS=cpu && $POST")
}
stage_summary() { link; JOBS[summary]=$(RIPEN_GPU=none submit pd-summary "export JAX_PLATFORMS=cpu && $POST"); }
case "${1:-}" in main) stage_main ;; summary) stage_summary ;; *) echo "usage: $0 main|summary" >&2; exit 2 ;; esac
report_jobs
