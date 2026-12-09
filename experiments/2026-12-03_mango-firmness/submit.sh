#!/usr/bin/env bash
# Mango: does the learned ripeness track firmness (2026-12-03)? See plan.md.
#   bash run_umiacs.sh exp mango-firmness data      # download + ingest the Fall 2026 batch, ResNet-18 features (CPU)
#   bash run_umiacs.sh exp mango-firmness main      # grid filter on the Spring batch, scored against firmness, seeds 1-5
#   bash run_umiacs.sh exp mango-firmness summary
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
ID=2026-12-03_mango-firmness
OUT=outputs/$ID

stage_data() {
  JOBS[data]=$(RIPEN_GPU=none RIPEN_CPUS=4 RIPEN_MEM=16G RIPEN_TIME=06:00:00 submit mango-fall-data \
    "export JAX_PLATFORMS=cpu && $PY scripts/data/download_mango_fall.py && $PY scripts/data/ingest_mango_fall.py --features")
}

stage_main() {
  local cmd="fail=0; for seed in 1 2 3 4 5; do $PY scripts/run/mango_firmness.py --seed \$seed --out $OUT || fail=1; done; \
$PY scripts/run/mango_firmness.py --summarize --out $OUT; $PY scripts/analysis/mango_ridge.py --out $OUT/tables; exit \$fail"
  JOBS[main]=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=12:00:00 submit mango-firmness "export JAX_PLATFORMS=cpu; $cmd")
}

stage_summary() {
  JOBS[summary]=$(RIPEN_GPU=none submit mango-summary "export JAX_PLATFORMS=cpu && $PY scripts/run/mango_firmness.py --summarize --out $OUT")
}

case "${1:-}" in
  data) stage_data ;;
  main) stage_main ;;
  summary) stage_summary ;;
  *) echo "usage: $0 data|main|summary [--dry-run|--local]" >&2; exit 2 ;;
esac
report_jobs
