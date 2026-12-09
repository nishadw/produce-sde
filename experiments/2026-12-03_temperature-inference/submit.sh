#!/usr/bin/env bash
# Temperature from photos (2026-12-03): see plan.md. Inverts the 2026-12-03_grid-filter runs; no training.
#   bash run_umiacs.sh exp temperature-inference main | summary
# RIPEN_AFTER=<grid-filter summary job id> makes main wait for the trained models.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
ID=2026-12-03_temperature-inference
OUT=outputs/$ID
GF=outputs/2026-12-03_grid-filter
POST="$PY scripts/analysis/temperature_summary.py --root $OUT --out $OUT/tables"

stage_main() {
  local deps=() v s j
  for v in gf_full gf_base; do for s in E1 T10 T20; do
    local cmd="fail=0; for seed in 1 2 3 4 5; do $PY scripts/run/infer_temperature.py $GF/seed\$seed/${v}__$s --out $OUT/${v}__$s/seed\$seed || fail=1; done; exit \$fail"
    j=$(RIPEN_GPU=none RIPEN_MEM=32G RIPEN_TIME=08:00:00 submit "ti-$v-$s" "export JAX_PLATFORMS=cpu; $cmd")
    JOBS[ti_${v}_$s]=$j; deps+=("$j")
  done; done
  [[ $LOCAL -eq 1 ]] && { bash -c "$POST"; return; }
  JOBS[summary]=$(RIPEN_GPU=none RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --dependency=afterany:$(IFS=:; echo "${deps[*]}")" \
    submit ti-summary "export JAX_PLATFORMS=cpu && $POST")
}

stage_summary() { JOBS[summary]=$(RIPEN_GPU=none submit ti-summary "export JAX_PLATFORMS=cpu && $POST"); }

case "${1:-}" in
  main) stage_main ;;
  summary) stage_summary ;;
  *) echo "usage: $0 main|summary [--dry-run|--local]" >&2; exit 2 ;;
esac
report_jobs
