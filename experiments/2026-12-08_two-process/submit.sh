#!/usr/bin/env bash
# Two process (2026-12-08): see plan.md.   bash run_umiacs.sh exp two-process main | summary
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
OUT=outputs/2026-12-08_two-process
PREV=outputs/2026-12-03_grid-filter
GEN=outputs/2026-12-08_generative-emission
export RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --exclude=tron29"
TP="model=grid_filter_2d feature_pca=8 train.select_on=crps 'train.select_n_obs=[1,3,5,8,12]' train.lr=1e-2 train.patience=40 train.epochs=120 train.clock_lr_mult=3"
declare -A SPLIT=([E1]="" [T10]="+experiment=logo splits.held_out=T10" [T20]="+experiment=logo splits.held_out=T20"
                  [Tamb]="+experiment=logo splits.held_out=Tamb")
VARS='tp8="two-process, PCA 8" gen8_frail="1-D generative + speed" gf_bayes="stage emission (12-03)" transformer=transformer'
PAIRS="tp8:gen8_frail tp8:gf_bayes tp8:transformer"
POST="$PY scripts/analysis/recalibrate.py $OUT && $PY scripts/analysis/study_summary.py --root $OUT --title 'Two process' --variants $VARS --pair $PAIRS --out $OUT/tables && $PY scripts/analysis/same_age_cindex.py --root $OUT --runs tp8__E1 gen8_frail__E1 gf_bayes__E1 transformer__E1 --out $OUT/tables/same_age.json"

link() { local s v sp src; for s in 1 2 3; do mkdir -p "$OUT/seed$s"; for v in gf_bayes transformer gen8_frail; do
  src=$PREV; [[ $v == gen8_frail ]] && src=$GEN
  for sp in E1 T10 T20 Tamb; do [[ -e "$src/seed$s/${v}__$sp" && ! -e "$OUT/seed$s/${v}__$sp" ]] && ln -s "$(readlink -f "$src/seed$s/${v}__$sp")" "$OUT/seed$s/${v}__$sp"; done
  done; done; true; }

stage_main() {
  local runs=() s
  for s in E1 T10 T20 Tamb; do runs+=("$TP ${SPLIT[$s]} run_name=tp8__$s"); done
  RIPEN_SEEDS="1 2 3" RIPEN_TIME=20:00:00 RIPEN_POST_CMD="true" seed_jobs tp "$OUT" "${runs[@]}"
}
stage_summary() { link; JOBS[summary]=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=02:00:00 submit tp-summary "export JAX_PLATFORMS=cpu && $POST"); }
case "${1:-}" in main) stage_main ;; summary) stage_summary ;; *) echo "usage: $0 main|summary" >&2; exit 2 ;; esac
report_jobs
