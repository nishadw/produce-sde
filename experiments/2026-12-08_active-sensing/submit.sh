#!/usr/bin/env bash
# Active sensing (2026-12-08): see plan.md.   bash run_umiacs.sh exp active-sensing main   (after generative-emission)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
OUT=outputs/2026-12-08_active-sensing
GEN=outputs/2026-12-08_generative-emission
export RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --exclude=tron29"
stage_main() {
  local cmd="fail=0; for v in gen8_frail gen8; do for s in 1 2 3; do [ -e $GEN/seed\$s/\${v}__E1/model.eqx ] && { $PY scripts/run/active_sensing.py $GEN/seed\$s/\${v}__E1 --out $OUT/\$v/seed\$s.json || fail=1; }; done; done; exit \$fail"
  JOBS[sense]=$(RIPEN_TIME=12:00:00 submit as-sense "$cmd")
}
case "${1:-}" in main) stage_main ;; *) echo "usage: $0 main" >&2; exit 2 ;; esac
report_jobs
