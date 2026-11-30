#!/usr/bin/env bash
# Mango views / time series / AML (RIPEN_MANGO_RUNS, one run per line). Outputs: outputs/mango_views/.
# Run from anywhere: bash experiments/2026-11-12_views-time-series-models-and-aml/submit.sh <stage> [--dry-run|--local]   (or: bash run_umiacs.sh exp 2026-11-12_views-time-series-models-and-aml <stage>)
# Stages: mango-views
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"; parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"

# mango views / time series / AML (experiments/2026-11-12_views-time-series-models-and-aml/):
# RIPEN_MANGO_RUNS holds one mango_cv.py argument
# list per line, each its own 2-CPU job, into outputs/mango_views; RIPEN_MANGO_GPU=1 puts them on a GPU instead
stage_mango_views() {
  local deps=() j x
  while IFS= read -r x; do
    [[ -z "$x" ]] && continue
    local name="mv-$(echo "$x" | tr -s ' ' '-' | tr -d '+' | cut -c1-60)"
    if [[ "${RIPEN_MANGO_GPU:-0}" == 1 ]]; then
      j=$(submit "$name" "$PY scripts/run/mango_cv.py $x --out outputs/mango_views --seeds 1 2 3")
    else
      j=$(RIPEN_GPU=none RIPEN_CPUS=2 submit "$name" "JAX_PLATFORMS=cpu $PY scripts/run/mango_cv.py $x --out outputs/mango_views --seeds 1 2 3")
    fi
    deps+=("$j")
  done <<< "${RIPEN_MANGO_RUNS:-}"
  JOBS[mango_views_n]=${#deps[@]}
}


case "${1:-}" in
  mango-views) stage_mango_views ;;
  *) echo "usage: $0 <stage> [--dry-run|--local]; stages: mango-views" >&2; exit 2 ;;
esac
report_jobs
