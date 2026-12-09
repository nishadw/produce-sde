#!/usr/bin/env bash
# Rate features (2026-12-06): see plan.md.   bash run_umiacs.sh exp rate-features main | summary
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
OUT=outputs/2026-12-06_rate-features
PREV=outputs/2026-12-03_grid-filter
export RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --exclude=tron29"
GF="model=grid_filter train.select_on=crps 'train.select_n_obs=[1,3,5,8,12]' train.lr=1e-2 train.patience=40 train.epochs=120 model.clock=bayes_arrhenius train.clock_lr_mult=3"
declare -A FEAT=([gf_fruit]="data/features/avocado_fruit_resnet18.npz" [gf_colour]="data/features/avocado_colour_pub.npz")
declare -A SPLIT=([E1]="" [T10]="+experiment=logo splits.held_out=T10")
VARS='gf_pair="pair-trained encoder" gf_colour="calibrated colour" gf_fruit="ResNet, fruit only" gf_bayes="ResNet, full photo (12-03)"'
PAIRS="gf_pair:gf_bayes gf_colour:gf_bayes gf_fruit:gf_bayes gf_pair:gf_colour"
RUNS="gf_pair__E1 gf_colour__E1 gf_fruit__E1 gf_bayes__E1 gf_pair__T10 gf_colour__T10 gf_fruit__T10 gf_bayes__T10"
TI="for r in gf_pair gf_colour gf_fruit gf_bayes; do for s in 1 2 3; do $PY scripts/run/infer_temperature.py $OUT/seed\$s/\${r}__E1 --starts 0 2 --out $OUT/temperature/\${r}__E1/seed\$s; done; done"
POST="$PY scripts/analysis/recalibrate.py $OUT && $PY scripts/analysis/study_summary.py --root $OUT --title 'Rate features' --variants $VARS --splits E1 T10 --pair $PAIRS --out $OUT/tables && $PY scripts/analysis/same_age_cindex.py --root $OUT --runs $RUNS --out $OUT/tables/same_age.json && $TI && $PY scripts/analysis/temperature_summary.py --root $OUT/temperature --out $OUT/tables/temperature"

link() { local s sp; for s in 1 2 3; do mkdir -p "$OUT/seed$s"; for sp in E1 T10; do
  [[ -e "$OUT/seed$s/gf_bayes__$sp" ]] || ln -s "$(readlink -f "$PREV/seed$s/gf_bayes__$sp")" "$OUT/seed$s/gf_bayes__$sp"; done; done; }

stage_main() {
  link
  local runs=() v s enc=()
  for s in E1 T10; do
    enc+=("$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=04:00:00 submit "rf-pair-$s" "export JAX_PLATFORMS=cpu; $PY scripts/run/pair_encoder.py --split $s --out data/features/avocado_pair_$s.npz")")
  done
  for v in "${!FEAT[@]}"; do for s in E1 T10; do runs+=("$GF data.features_file=${FEAT[$v]} ${SPLIT[$s]} run_name=${v}__$s"); done; done
  RIPEN_SEEDS="1 2 3" RIPEN_TIME=16:00:00 RIPEN_POST_CMD="true" seed_jobs rf "$OUT" "${runs[@]}"
  local pr=("$GF data.features_file=data/features/avocado_pair_E1.npz run_name=gf_pair__E1"
            "$GF data.features_file=data/features/avocado_pair_T10.npz ${SPLIT[T10]} run_name=gf_pair__T10")
  local keep=("${AFTER[@]+"${AFTER[@]}"}"); AFTER=("${enc[@]}")  # pair-feature runs wait for their encoders
  RIPEN_SEEDS="1 2 3" RIPEN_TIME=16:00:00 RIPEN_POST_CMD="true" seed_jobs rfp "$OUT" "${pr[@]}"
  AFTER=("${keep[@]+"${keep[@]}"}")
  local deps=(); for k in "${!JOBS[@]}"; do [[ $k == rf_[0-9]* || $k == rfp_[0-9]* ]] && deps+=("${JOBS[$k]}"); done
  JOBS[summary]=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=06:00:00 RIPEN_SBATCH_ARGS="$RIPEN_SBATCH_ARGS --dependency=afterany:$(IFS=:; echo "${deps[*]}")" \
    submit rf-summary "export JAX_PLATFORMS=cpu && $POST")
}
stage_summary() { link; JOBS[summary]=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=06:00:00 submit rf-summary "export JAX_PLATFORMS=cpu && $POST"); }
case "${1:-}" in main) stage_main ;; summary) stage_summary ;; *) echo "usage: $0 main|summary" >&2; exit 2 ;; esac
report_jobs
