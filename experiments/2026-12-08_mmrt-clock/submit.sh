#!/usr/bin/env bash
# MMRT clock (2026-12-08): see plan.md.   bash run_umiacs.sh exp mmrt-clock main | summary
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
OUT=outputs/2026-12-08_mmrt-clock
PREV=outputs/2026-12-03_grid-filter
CLK=outputs/2026-12-06_clock-law
export RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --exclude=tron29"
GF="model=grid_filter train.select_on=crps 'train.select_n_obs=[1,3,5,8,12]' train.lr=1e-2 train.patience=40 train.epochs=120 train.clock_lr_mult=3 model.clock=bayes_mmrt"
declare -A VARIANT=(
  [mmrt]="$GF"
  [mmrt_nooff]="$GF +model.clock_kwargs.group_sd=0.0001"
)
declare -A SPLIT=([E1]="" [T10]="+experiment=logo splits.held_out=T10" [T20]="+experiment=logo splits.held_out=T20"
                  [Tamb]="+experiment=logo splits.held_out=Tamb")
VARS='mmrt="MMRT + offsets" mmrt_nooff="MMRT, no offsets" gf_bayes="Arrhenius + offsets (12-03)" arr_nooff="Arrhenius, no offsets (12-06)" ratkowsky="Ratkowsky (12-06)" transformer=transformer wiener="Wiener (reads labels)"'
PAIRS="mmrt:gf_bayes mmrt_nooff:arr_nooff mmrt_nooff:gf_bayes mmrt:transformer mmrt_nooff:transformer"
POST="$PY scripts/analysis/recalibrate.py $OUT && $PY scripts/analysis/study_summary.py --root $OUT --title 'MMRT clock' --variants $VARS --pair $PAIRS --out $OUT/tables"

link() { local s v sp src; for s in 1 2 3; do mkdir -p "$OUT/seed$s"; for v in gf_bayes transformer wiener arr_nooff ratkowsky; do
  src=$PREV; [[ $v == arr_nooff || $v == ratkowsky ]] && src=$CLK
  for sp in E1 T10 T20 Tamb; do [[ -e "$src/seed$s/${v}__$sp" && ! -e "$OUT/seed$s/${v}__$sp" ]] && ln -s "$(readlink -f "$src/seed$s/${v}__$sp")" "$OUT/seed$s/${v}__$sp"; done
  done; done; true; }

stage_main() {
  link
  local runs=() v s
  for v in "${!VARIANT[@]}"; do for s in E1 T10 T20 Tamb; do runs+=("${VARIANT[$v]} ${SPLIT[$s]} run_name=${v}__$s"); done; done
  RIPEN_SEEDS="1 2 3" RIPEN_TIME=16:00:00 RIPEN_POST_CMD="true" seed_jobs mc "$OUT" "${runs[@]}"
  local deps=(); for k in "${!JOBS[@]}"; do [[ $k == mc_[0-9]* ]] && deps+=("${JOBS[$k]}"); done
  JOBS[summary]=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=02:00:00 RIPEN_SBATCH_ARGS="$RIPEN_SBATCH_ARGS --dependency=afterany:$(IFS=:; echo "${deps[*]}")" \
    submit mc-summary "export JAX_PLATFORMS=cpu && $POST")
}
stage_summary() { link; JOBS[summary]=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=02:00:00 submit mc-summary "export JAX_PLATFORMS=cpu && $POST"); }
case "${1:-}" in main) stage_main ;; summary) stage_summary ;; *) echo "usage: $0 main|summary" >&2; exit 2 ;; esac
report_jobs
