#!/usr/bin/env bash
# Filter adjoint (2026-12-08): see plan.md. Every run writes under outputs/2026-12-08_filter-adjoint/.
#   bash run_umiacs.sh exp 2026-12-08_filter-adjoint <stage> [--dry-run|--local]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
OUT=outputs/2026-12-08_filter-adjoint

stage_main() {
  JOBS[gradient_cost]=$(RIPEN_GPU=none submit fa-gradient-cost \
    "JAX_PLATFORMS=cpu $PY scripts/analysis/gradient_cost.py --out $OUT/gradient_cost.json")
}

case "${1:-}" in
  main) stage_main ;;
  *) echo "usage: $0 main [--dry-run|--local]" >&2; exit 2 ;;
esac
report_jobs
