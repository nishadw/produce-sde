#!/usr/bin/env bash
# Grid filter (2026-12-03): see plan.md. 3 variants x {E1, T10, T20, Tamb} x seeds 1-5 -> outputs/<id>/seed<s>/<v>__<split>,
# with the 2026-11-30 baselines linked in, then recalibration + tables.
#   bash run_umiacs.sh exp grid-filter inspect      # clock posterior of the 2026-11-30 Bayesian-clock models (CPU, minutes)
#   bash run_umiacs.sh exp grid-filter smoke        # every variant, 2 optimiser steps, E1 + T10
#   bash run_umiacs.sh exp grid-filter main         # everything
#   bash run_umiacs.sh exp grid-filter summary
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
ID=2026-12-03_grid-filter
OUT=outputs/$ID
PREV=outputs/2026-11-30_frailty-clock

GF="model=grid_filter train.select_on=crps 'train.select_n_obs=[1,3,5,8,12]' train.lr=1e-2 train.patience=40 train.epochs=120"
declare -A VARIANT=(
  [gf_base]="$GF"
  [gf_bayes]="$GF model.clock=bayes_arrhenius train.clock_lr_mult=3"
  [gf_full]="$GF model.clock=bayes_arrhenius train.clock_lr_mult=3 model.frailty=true"
)
declare -A SPLIT=([E1]="" [T10]="+experiment=logo splits.held_out=T10" [T20]="+experiment=logo splits.held_out=T20"
                  [Tamb]="+experiment=logo splits.held_out=Tamb")
BASELINES=(transformer wiener sde_crps sde_full)

runs_for() { local v s; for v in "$@"; do for s in E1 T10 T20 Tamb; do echo "${VARIANT[$v]} ${SPLIT[$s]} run_name=${v}__${s}"; done; done; }

link_baselines() {  # the 2026-11-30 runs share splits and seeds: link them instead of retraining
  local s v sp
  for s in 1 2 3 4 5; do mkdir -p "$OUT/seed$s"; for v in "${BASELINES[@]}"; do for sp in E1 T10 T20 Tamb; do
    [[ -e "$OUT/seed$s/${v}__$sp" ]] || ln -s "$(pwd)/$PREV/seed$s/${v}__$sp" "$OUT/seed$s/${v}__$sp"
  done; done; done
}

VARS='gf_base="grid filter" gf_bayes="+ Bayesian clock" gf_full="+ per-fruit speed" transformer=transformer wiener="Wiener (reads labels)" sde_crps="latent SDE (CRPS-selected)" sde_full="latent SDE, full (2026-11-30)"'
PAIRS="gf_base:transformer gf_bayes:transformer gf_full:transformer gf_full:wiener gf_full:sde_full gf_base:sde_crps gf_bayes:gf_base gf_full:gf_bayes"
POST="$PY scripts/analysis/recalibrate.py $OUT && $PY scripts/analysis/study_summary.py --root $OUT --title 'Grid filter' --variants $VARS --pair $PAIRS --out $OUT/tables"

stage_inspect() {
  local r=$PREV
  JOBS[inspect]=$(RIPEN_GPU=none RIPEN_TIME=00:30:00 submit gf-inspect "export JAX_PLATFORMS=cpu && $PY scripts/analysis/inspect_clock.py $r/seed1/sde_bayes__E1 $r/seed2/sde_bayes__E1 $r/seed1/sde_bayes__T10 $r/seed1/sde_bayes__Tamb $r/seed1/sde_full__T10 $r/seed1/sde_frailty__E1")
}

stage_smoke() {
  local cmds=() v s
  for v in "${!VARIANT[@]}"; do for s in E1 T10; do
    cmds+=("$PY scripts/run/train.py data=avocado ${VARIANT[$v]} ${SPLIT[$s]} train=smoke 'train.select_n_obs=[1,3]' seed=1 run_name=${v}__${s} out_dir=$OUT/smoke/${v}__${s}")
  done; done
  JOBS[smoke]=$(RIPEN_GPU=none RIPEN_CPUS=4 RIPEN_TIME=02:00:00 submit gf-smoke "export JAX_PLATFORMS=cpu; set -e; $(printf '%s; ' "${cmds[@]}")")
}

stage_main() {
  link_baselines
  local runs; mapfile -t runs < <(runs_for gf_base gf_bayes gf_full)
  # the grid filter has no path sampling: matrix-vector products on a 160-node grid; run on GPU, 16 h for 5 seeds
  RIPEN_TIME=16:00:00 RIPEN_POST_CMD="true" seed_jobs gf "$OUT" "${runs[@]}"
  local deps=(); for k in "${!JOBS[@]}"; do [[ $k == gf_[0-9]* ]] && deps+=("${JOBS[$k]}"); done
  [[ $LOCAL -eq 1 ]] && { bash -c "$POST"; return; }
  JOBS[summary]=$(RIPEN_GPU=none RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --dependency=afterany:$(IFS=:; echo "${deps[*]}")" \
    submit gf-summary "export JAX_PLATFORMS=cpu && $POST")
}

stage_summary() { link_baselines; JOBS[summary]=$(RIPEN_GPU=none submit gf-summary "export JAX_PLATFORMS=cpu && $POST"); }

case "${1:-}" in
  inspect) stage_inspect ;;
  smoke) stage_smoke ;;
  main) stage_main ;;
  summary) stage_summary ;;
  *) echo "usage: $0 inspect|smoke|main|summary [--dry-run|--local]" >&2; exit 2 ;;
esac
report_jobs
