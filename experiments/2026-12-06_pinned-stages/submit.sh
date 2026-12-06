#!/usr/bin/env bash
# Pinned stages (2026-12-06): see plan.md.   bash run_umiacs.sh exp pinned-stages main | summary
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
OUT=outputs/2026-12-06_pinned-stages
PREV=outputs/2026-12-03_grid-filter
export RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --exclude=tron29"
GF="model=grid_filter train.select_on=crps 'train.select_n_obs=[1,3,5,8,12]' train.lr=1e-2 train.patience=40 train.epochs=120 train.clock_lr_mult=3 model.fixed_thresholds=true"
declare -A VARIANT=([pin_bayes]="$GF model.clock=bayes_arrhenius"
                    [pin_ratkowsky]="$GF model.clock=bayes_ratkowsky +model.clock_kwargs.t_min_c=2.0 +model.clock_kwargs.t_min_sd=4.0")
declare -A SPLIT=([E1]="" [T10]="+experiment=logo splits.held_out=T10" [T20]="+experiment=logo splits.held_out=T20"
                  [Tamb]="+experiment=logo splits.held_out=Tamb")
VARS='pin_bayes="pinned stages, Bayesian Arrhenius" pin_ratkowsky="pinned stages, Ratkowsky" gf_bayes="free stages, Bayesian Arrhenius (12-03)" transformer=transformer wiener="Wiener (reads labels)"'
PAIRS="pin_bayes:gf_bayes pin_ratkowsky:gf_bayes pin_bayes:transformer pin_ratkowsky:transformer pin_bayes:wiener"
TI="for r in pin_bayes pin_ratkowsky; do for s in 1 2 3; do [ -e $OUT/seed\$s/\${r}__E1/model.eqx ] && $PY scripts/run/infer_temperature.py $OUT/seed\$s/\${r}__E1 --starts 0 2 --out $OUT/temperature/\${r}__E1/seed\$s; done; done; true"
POST="$PY scripts/analysis/recalibrate.py $OUT && $PY scripts/analysis/study_summary.py --root $OUT --title 'Pinned stages' --variants $VARS --pair $PAIRS --out $OUT/tables && $PY scripts/analysis/same_age_cindex.py --root $OUT --runs pin_bayes__E1 pin_ratkowsky__E1 gf_bayes__E1 transformer__E1 --out $OUT/tables/same_age.json && $TI && $PY scripts/analysis/temperature_summary.py --root $OUT/temperature --out $OUT/tables/temperature"

link() { local s v sp; for s in 1 2 3; do mkdir -p "$OUT/seed$s"; for v in gf_bayes transformer wiener; do for sp in E1 T10 T20 Tamb; do
  [[ -e "$OUT/seed$s/${v}__$sp" ]] || ln -s "$(readlink -f "$PREV/seed$s/${v}__$sp")" "$OUT/seed$s/${v}__$sp"; done; done; done; }

stage_main() {
  link
  local runs=() v s
  for v in "${!VARIANT[@]}"; do for s in E1 T10 T20 Tamb; do runs+=("${VARIANT[$v]} ${SPLIT[$s]} run_name=${v}__$s"); done; done
  RIPEN_SEEDS="1 2 3" RIPEN_TIME=16:00:00 RIPEN_POST_CMD="true" seed_jobs ps "$OUT" "${runs[@]}"
  local deps=(); for k in "${!JOBS[@]}"; do [[ $k == ps_[0-9]* ]] && deps+=("${JOBS[$k]}"); done
  JOBS[summary]=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=06:00:00 RIPEN_SBATCH_ARGS="$RIPEN_SBATCH_ARGS --dependency=afterany:$(IFS=:; echo "${deps[*]}")" \
    submit ps-summary "export JAX_PLATFORMS=cpu && $POST")
}
stage_summary() { link; JOBS[summary]=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=06:00:00 submit ps-summary "export JAX_PLATFORMS=cpu && $POST"); }
case "${1:-}" in main) stage_main ;; summary) stage_summary ;; *) echo "usage: $0 main|summary" >&2; exit 2 ;; esac
report_jobs
