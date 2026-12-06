#!/usr/bin/env bash
# Clock law (2026-12-06): see plan.md.   bash run_umiacs.sh exp clock-law main | summary
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
OUT=outputs/2026-12-06_clock-law
PREV=outputs/2026-12-03_grid-filter
export RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --exclude=tron29"
GF="model=grid_filter train.select_on=crps 'train.select_n_obs=[1,3,5,8,12]' train.lr=1e-2 train.patience=40 train.epochs=120 train.clock_lr_mult=3"
declare -A VARIANT=(
  [arr_nooff]="$GF model.clock=bayes_arrhenius +model.clock_kwargs.group_sd=0.0001"
  [ratkowsky]="$GF model.clock=bayes_ratkowsky +model.clock_kwargs.t_min_c=2.0 +model.clock_kwargs.t_min_sd=4.0"
)
declare -A SPLIT=([E1]="" [T10]="+experiment=logo splits.held_out=T10" [T20]="+experiment=logo splits.held_out=T20"
                  [Tamb]="+experiment=logo splits.held_out=Tamb")
VARS='arr_nooff="Arrhenius, no offsets" ratkowsky="Ratkowsky square-root law" gf_bayes="Arrhenius + offsets (12-03)" transformer=transformer wiener="Wiener (reads labels)"'
PAIRS="arr_nooff:gf_bayes ratkowsky:gf_bayes arr_nooff:transformer ratkowsky:transformer ratkowsky:wiener ratkowsky:arr_nooff"
POST="$PY scripts/analysis/recalibrate.py $OUT && $PY scripts/analysis/study_summary.py --root $OUT --title 'Clock law' --variants $VARS --pair $PAIRS --out $OUT/tables"

link() { local s v sp; for s in 1 2 3 4 5; do mkdir -p "$OUT/seed$s"; for v in gf_bayes transformer wiener; do for sp in E1 T10 T20 Tamb; do
  [[ -e "$OUT/seed$s/${v}__$sp" ]] || ln -s "$(readlink -f "$PREV/seed$s/${v}__$sp")" "$OUT/seed$s/${v}__$sp"; done; done; done; }

stage_main() {
  link
  local runs=() v s
  for v in "${!VARIANT[@]}"; do for s in E1 T10 T20 Tamb; do runs+=("${VARIANT[$v]} ${SPLIT[$s]} run_name=${v}__$s"); done; done
  RIPEN_TIME=16:00:00 RIPEN_POST_CMD="true" seed_jobs cl "$OUT" "${runs[@]}"
  local deps=(); for k in "${!JOBS[@]}"; do [[ $k == cl_[0-9]* ]] && deps+=("${JOBS[$k]}"); done
  JOBS[summary]=$(RIPEN_GPU=none RIPEN_SBATCH_ARGS="$RIPEN_SBATCH_ARGS --dependency=afterany:$(IFS=:; echo "${deps[*]}")" \
    submit cl-summary "export JAX_PLATFORMS=cpu && $POST")
}
stage_summary() { link; JOBS[summary]=$(RIPEN_GPU=none submit cl-summary "export JAX_PLATFORMS=cpu && $POST"); }
case "${1:-}" in main) stage_main ;; summary) stage_summary ;; *) echo "usage: $0 main|summary" >&2; exit 2 ;; esac
report_jobs
