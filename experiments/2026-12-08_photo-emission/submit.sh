#!/usr/bin/env bash
# Photo emission (2026-12-08): see plan.md.   bash run_umiacs.sh exp photo-emission main | summary
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
OUT=outputs/2026-12-08_photo-emission
PREV=outputs/2026-12-03_grid-filter
export RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --exclude=tron29"
GF="model=grid_filter train.select_on=crps 'train.select_n_obs=[1,3,5,8,12]' train.lr=1e-2 train.patience=40 train.epochs=120 train.clock_lr_mult=3 model.clock=bayes_arrhenius model.emission=continuous model.fixed_thresholds=true model.learn_link_scale=false model.link_scale=0.5 model.emission_sd_max=1.0"
declare -A SPLIT=([E1]="" [T10]="+experiment=logo splits.held_out=T10")
VARS='anchored="anchored photo emission" gf_bayes="free emission (12-03)" transformer=transformer'
TI="for s in 1 2 3; do [ -e $OUT/seed\$s/anchored__E1/model.eqx ] && $PY scripts/run/infer_temperature.py $OUT/seed\$s/anchored__E1 --starts 0 2 --out $OUT/temperature/anchored__E1/seed\$s; done; true"
POST="$PY scripts/analysis/recalibrate.py $OUT && $PY scripts/analysis/study_summary.py --root $OUT --title 'Photo emission' --variants $VARS --splits E1 T10 --pair anchored:gf_bayes anchored:transformer --out $OUT/tables && $PY scripts/analysis/same_age_cindex.py --root $OUT --runs anchored__E1 gf_bayes__E1 transformer__E1 --out $OUT/tables/same_age.json && $TI && $PY scripts/analysis/temperature_summary.py --root $OUT/temperature --out $OUT/tables/temperature"
link() { local s v sp; for s in 1 2 3; do mkdir -p "$OUT/seed$s"; for v in gf_bayes transformer; do for sp in E1 T10; do
  [[ -e "$OUT/seed$s/${v}__$sp" ]] || ln -s "$(readlink -f "$PREV/seed$s/${v}__$sp")" "$OUT/seed$s/${v}__$sp"; done; done; done; }
stage_main() {
  link
  local runs=("$GF run_name=anchored__E1" "$GF ${SPLIT[T10]} run_name=anchored__T10")
  RIPEN_SEEDS="1 2 3" RIPEN_TIME=16:00:00 RIPEN_POST_CMD="true" seed_jobs pe "$OUT" "${runs[@]}"
  local deps=(); for k in "${!JOBS[@]}"; do [[ $k == pe_[0-9]* ]] && deps+=("${JOBS[$k]}"); done
  JOBS[summary]=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=04:00:00 RIPEN_SBATCH_ARGS="$RIPEN_SBATCH_ARGS --dependency=afterany:$(IFS=:; echo "${deps[*]}")" \
    submit pe-summary "export JAX_PLATFORMS=cpu && $POST")
}
stage_summary() { link; JOBS[summary]=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=04:00:00 submit pe-summary "export JAX_PLATFORMS=cpu && $POST"); }
case "${1:-}" in main) stage_main ;; summary) stage_summary ;; *) echo "usage: $0 main|summary" >&2; exit 2 ;; esac
report_jobs
