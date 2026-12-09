#!/usr/bin/env bash
# Generative emission (2026-12-08): see plan.md.   bash run_umiacs.sh exp generative-emission main | summary
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
OUT=outputs/2026-12-08_generative-emission
PREV=outputs/2026-12-03_grid-filter
PE=outputs/2026-12-08_photo-emission
export RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --exclude=tron29"
GF="model=grid_filter train.select_on=crps 'train.select_n_obs=[1,3,5,8,12]' train.lr=1e-2 train.patience=40 train.epochs=120 train.clock_lr_mult=3 model.clock=bayes_arrhenius model.emission=generative model.aux_stage_weight=0"
declare -A VARIANT=(
  [gen8]="$GF feature_pca=8"
  [gen8_frail]="$GF feature_pca=8 model.frailty=true"
  [gen16_frail]="$GF feature_pca=16 model.frailty=true"
)
declare -A SPLIT=([E1]="" [T10]="+experiment=logo splits.held_out=T10" [T20]="+experiment=logo splits.held_out=T20"
                  [Tamb]="+experiment=logo splits.held_out=Tamb")
VARS='gen8="generative, PCA 8" gen8_frail="generative, PCA 8 + per-fruit speed" gen16_frail="generative, PCA 16 + per-fruit speed" gf_bayes="stage emission (12-03)" gf_full="stage emission + per-fruit speed (12-03)" anchored="anchored stage emission (12-08)" transformer=transformer'
PAIRS="gen8:anchored gen8_frail:anchored gen8:gf_bayes gen8_frail:gf_full gen16_frail:gf_full gen8_frail:transformer gen16_frail:transformer"
SA_RUNS="gen8__E1 gen8_frail__E1 gen16_frail__E1 anchored__E1 gf_bayes__E1 gf_full__E1 transformer__E1"
SA_T10="gen8__T10 gen8_frail__T10 gen16_frail__T10 anchored__T10 gf_bayes__T10 transformer__T10"
TI="for s in 1 2 3; do [ -e $OUT/seed\$s/gen8_frail__E1/model.eqx ] && $PY scripts/run/infer_temperature.py $OUT/seed\$s/gen8_frail__E1 --starts 0 2 --out $OUT/temperature/gen8_frail__E1/seed\$s; done; true"
POST="$PY scripts/analysis/recalibrate.py $OUT && $PY scripts/analysis/study_summary.py --root $OUT --title 'Generative emission' --variants $VARS --pair $PAIRS --out $OUT/tables && $PY scripts/analysis/same_age_cindex.py --root $OUT --runs $SA_RUNS --out $OUT/tables/same_age.json && $PY scripts/analysis/same_age_cindex.py --root $OUT --runs $SA_T10 --out $OUT/tables/same_age_T10.json && $TI && $PY scripts/analysis/temperature_summary.py --root $OUT/temperature --out $OUT/tables/temperature"

link() { local s v sp; for s in 1 2 3; do mkdir -p "$OUT/seed$s"; for v in gf_bayes gf_full transformer; do for sp in E1 T10 T20 Tamb; do
  [[ -e "$OUT/seed$s/${v}__$sp" ]] || ln -s "$(readlink -f "$PREV/seed$s/${v}__$sp")" "$OUT/seed$s/${v}__$sp"; done; done
  for sp in E1 T10; do [[ -e "$PE/seed$s/anchored__$sp" && ! -e "$OUT/seed$s/anchored__$sp" ]] && ln -s "$(readlink -f "$PE/seed$s/anchored__$sp")" "$OUT/seed$s/anchored__$sp"; done; done; true; }

stage_main() {
  link
  local runs=() v s
  for v in "${!VARIANT[@]}"; do for s in E1 T10 T20 Tamb; do runs+=("${VARIANT[$v]} ${SPLIT[$s]} run_name=${v}__$s"); done; done
  RIPEN_SEEDS="1 2 3" RIPEN_TIME=16:00:00 RIPEN_POST_CMD="true" seed_jobs ge "$OUT" "${runs[@]}"
  local deps=(); for k in "${!JOBS[@]}"; do [[ $k == ge_[0-9]* ]] && deps+=("${JOBS[$k]}"); done
  JOBS[summary]=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=04:00:00 RIPEN_SBATCH_ARGS="$RIPEN_SBATCH_ARGS --dependency=afterany:$(IFS=:; echo "${deps[*]}")" \
    submit ge-summary "export JAX_PLATFORMS=cpu && $POST")
}
stage_summary() { link; JOBS[summary]=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=04:00:00 submit ge-summary "export JAX_PLATFORMS=cpu && $POST"); }
case "${1:-}" in main) stage_main ;; summary) stage_summary ;; *) echo "usage: $0 main|summary" >&2; exit 2 ;; esac
report_jobs
