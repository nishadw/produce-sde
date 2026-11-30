#!/usr/bin/env bash
# Mango: photo vs microwave. Outputs: outputs/mango/.
# Run from anywhere: bash experiments/2026-11-06_mango-photo-vs-microwave/submit.sh <stage> [--dry-run|--local]   (or: bash run_umiacs.sh exp 2026-11-06_mango-photo-vs-microwave <stage>)
# Stages: mango-data mango
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"; parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"

# Mango study (docs: experiments/2026-11-06_mango-photo-vs-microwave/report.md): CPU jobs, one per model x input setting, each looping 3 seeds x 6 folds
# (one process per seed: XLA's CPU code cache grows with every fold's freshly-jitted train step)
MANGO_MODELS=(${RIPEN_MANGO_MODELS:-transformer latent_sde latent_ode})
MANGO_SETTINGS=(${RIPEN_MANGO_SETTINGS:-rgb mw both samd})
stage_mango_data() {
  JOBS[mango_data]=$(RIPEN_GPU=none submit mango-data \
    "$PY scripts/data/ingest_mango.py && $PY scripts/data/extract_features.py --data mango --out data/features/mango_resnet18.npz")
}
stage_mango() {
  local deps=() m s
  JOBS[mango_refs]=$(RIPEN_GPU=none submit mango-refs "$PY scripts/run/mango_cv.py --model refs --seeds 1 2 3"); deps+=("${JOBS[mango_refs]}")
  for m in "${MANGO_MODELS[@]}"; do for s in "${MANGO_SETTINGS[@]}"; do
    JOBS[mango_${m}_$s]=$(RIPEN_GPU=none submit "mango-$m-$s" \
      "for seed in 1 2 3; do JAX_PLATFORMS=cpu $PY scripts/run/mango_cv.py --model $m --setting $s --seeds \$seed || exit 1; done")
    deps+=("${JOBS[mango_${m}_$s]}")
  done; done
  local post="$PY scripts/analysis/mango_summary.py"
  if [[ $LOCAL -eq 1 ]]; then bash -c "$post"; return; fi
  JOBS[mango_summary]=$(sbatch --parsable --job-name=ripen-mango-summary --output="outputs/logs/%x-%j.out" --time=00:30:00 \
    --cpus-per-task=1 --mem=4G --account="$RIPEN_ACCOUNT" --partition="$RIPEN_PARTITION" --qos="$RIPEN_QOS" \
    --dependency=afterany:$(IFS=:; echo "${deps[*]}") \
    --wrap="cd '$RIPEN_ROOT' && source '$RIPEN_ENV/bin/activate' && $PY scripts/analysis/mango_summary.py")
}


case "${1:-}" in
  mango-data) stage_mango_data ;;
  mango) stage_mango ;;
  *) echo "usage: $0 <stage> [--dry-run|--local]; stages: mango-data mango" >&2; exit 2 ;;
esac
report_jobs
