#!/usr/bin/env bash
# Multimodal filter (2026-12-05): see plan.md. Every run writes under outputs/2026-12-05_multimodal-filter/.
#   bash run_umiacs.sh exp 2026-12-05_multimodal-filter <stage> [--dry-run|--local]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
OUT=outputs/2026-12-05_multimodal-filter

stage_main() {
  # one job per run; seed_jobs loops seeds inside the job and adds a summary job
  seed_jobs main "$OUT" "model=latent_sde"
}

case "${1:-}" in
  main) stage_main ;;
  *) echo "usage: $0 main [--dry-run|--local]" >&2; exit 2 ;;
esac
report_jobs
