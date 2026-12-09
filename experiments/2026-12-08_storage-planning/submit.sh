#!/usr/bin/env bash
# Storage planning (2026-12-08): see plan.md.   bash run_umiacs.sh exp storage-planning main|cost0   (after two-process)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
OUT=outputs/2026-12-08_storage-planning
TP=outputs/2026-12-08_two-process
export RIPEN_SBATCH_ARGS="${RIPEN_SBATCH_ARGS:-} --exclude=tron29"
stage_main() {
  local cmd="fail=0; for sp in E1 T10; do for s in 1 2 3; do [ -e $TP/seed\$s/tp8__\$sp/model.eqx ] && { $PY scripts/run/plan_storage.py $TP/seed\$s/tp8__\$sp --out $OUT/\$sp/seed\$s.json || fail=1; }; done; done; exit \$fail"
  JOBS[plan]=$(RIPEN_TIME=08:00:00 submit sp-plan "$cmd")
}
stage_cost0() {
  local cmd="fail=0; for sp in E1 T10; do for s in 1 2 3; do [ -e $TP/seed\$s/tp8__\$sp/model.eqx ] && { $PY scripts/run/plan_storage.py $TP/seed\$s/tp8__\$sp --cool-cost 0 --out $OUT/cost0/\$sp/seed\$s.json || fail=1; }; done; done; exit \$fail"
  JOBS[plan0]=$(RIPEN_TIME=08:00:00 submit sp-plan0 "$cmd")
}
case "${1:-}" in main) stage_main ;; cost0) stage_cost0 ;; *) echo "usage: $0 main|cost0" >&2; exit 2 ;; esac
report_jobs
