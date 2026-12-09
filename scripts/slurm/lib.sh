# shellcheck shell=bash
# Shared SLURM helpers. Sourced by run_umiacs.sh and by every experiments/<id>/submit*.sh.
#
# Flags (parse with `parse_flags "$@"; set -- "${ARGS[@]}"`):
#   --local    run each job inline in this shell instead of sbatch
#   --dry-run  print every sbatch command instead of submitting (also RIPEN_DRY_RUN=1); job ids come back as dry-N
# Per-job overrides: RIPEN_TIME (wall time, default 08:00:00), RIPEN_GPU, RIPEN_CPUS, RIPEN_MEM.
#
# SLURM identifiers: on UMIACS class accounts (nexusclass*) they default to account=class partition=class
# qos=default; elsewhere set RIPEN_ACCOUNT / RIPEN_PARTITION / RIPEN_QOS. Other overrides: RIPEN_ENV (venv),
# RIPEN_ROOT (repo), RIPEN_GPU (gres string, default gpu:1; "none" = CPU job), RIPEN_CPUS, RIPEN_MEM,
# RIPEN_PYTHON (interpreter for the venv), RIPEN_AFTER (job ids every submitted job waits for).
# Per-machine values live in .ripen.env (gitignored), sourced first.

RIPEN_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RIPEN_REPO"
# shellcheck disable=SC1091
[[ -f .ripen.env ]] && source .ripen.env
if [[ "$(hostname)" == nexusclass* ]]; then
  export RIPEN_ACCOUNT="${RIPEN_ACCOUNT:-class}" RIPEN_PARTITION="${RIPEN_PARTITION:-class}" RIPEN_QOS="${RIPEN_QOS:-default}"
fi
export RIPEN_ROOT="${RIPEN_ROOT:-$PWD}"
export RIPEN_ENV="${RIPEN_ENV:-$HOME/envs/ripen}"
export RIPEN_GPU="${RIPEN_GPU:-gpu:1}"
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
PY="${RIPEN_ENV}/bin/python"
read -r -a AFTER <<< "${RIPEN_AFTER:-}"
declare -A JOBS
LOCAL=0
DRY=0
ARGS=()
mkdir -p outputs/logs outputs/runs

die() { echo "error: $*" >&2; exit 1; }

parse_flags() {
  ARGS=()
  for a in "$@"; do
    case "$a" in
      --local) LOCAL=1 ;;
      --dry-run) DRY=1 ;;
      *) ARGS+=("$a") ;;
    esac
  done
  [[ "${RIPEN_DRY_RUN:-0}" == 1 ]] && DRY=1
  if [[ $DRY -eq 1 ]]; then
    # every sbatch call, including the ones a study script makes directly, prints instead of submitting
    # sbatch runs inside $(...) subshells, so the job-id counter lives in a file
    _DRY_FILE="${_DRY_FILE:-$(mktemp)}"; export _DRY_FILE; [[ -s "$_DRY_FILE" ]] || echo 0 > "$_DRY_FILE"
    sbatch() { local n; n=$(( $(cat "$_DRY_FILE") + 1 )); echo "$n" > "$_DRY_FILE"; echo "[dry-run] sbatch $*" >&2; echo "dry-$n"; }
    export RIPEN_ACCOUNT="${RIPEN_ACCOUNT:-ACCOUNT}" RIPEN_PARTITION="${RIPEN_PARTITION:-PARTITION}"
    export RIPEN_QOS="${RIPEN_QOS:-QOS}"
  fi
  return 0
}

# submit NAME "command" [dependency-job-ids...]  -> prints the job id (or runs inline with --local)
submit() {
  local name="$1" cmd="$2"; shift 2
  if [[ $LOCAL -eq 1 ]]; then echo "### $name" >&2; bash -c "$cmd" >&2; echo "local"; return; fi
  # PYTHONPATH: the code of this checkout, even if the venv's editable install points at another one
  submit_raw "$name" "source '$RIPEN_ENV/bin/activate' && cd '$RIPEN_ROOT' && export PYTHONPATH='$RIPEN_ROOT/src' && $cmd" \
    "${RIPEN_TIME:-08:00:00}" "$@"
}

# submit_raw NAME "command" TIME [dependency-job-ids...]  -> sbatch without activating the venv; prints the job id
submit_raw() {
  local name="$1" cmd="$2" time="$3"; shift 3
  [[ "${RIPEN_ACCOUNT:-CHANGE_ME}" == CHANGE_ME ]] && die "set RIPEN_ACCOUNT / RIPEN_PARTITION / RIPEN_QOS first"
  local deps=("${AFTER[@]}" "$@") dep=""
  local real=(); for d in "${deps[@]}"; do [[ -n "$d" && "$d" != local ]] && real+=("$d"); done
  [[ ${#real[@]} -gt 0 ]] && dep="--dependency=afterok:$(IFS=:; echo "${real[*]}")"
  local gres="--gres=$RIPEN_GPU"; [[ "$RIPEN_GPU" == none ]] && gres=""  # RIPEN_GPU=none: CPU-only job
  # RIPEN_SBATCH_ARGS: extra sbatch flags, e.g. "--exclude=tron29" to keep jobs off a broken node
  # shellcheck disable=SC2086
  sbatch --parsable --job-name="ripen-$name" --output="outputs/logs/%x-%j.out" --time="$time" \
    --cpus-per-task="${RIPEN_CPUS:-4}" --mem="${RIPEN_MEM:-16G}" \
    $gres --account="$RIPEN_ACCOUNT" --partition="$RIPEN_PARTITION" --qos="$RIPEN_QOS" $dep ${RIPEN_SBATCH_ARGS:-} \
    --wrap="cd '$RIPEN_ROOT' && $cmd"
}

# keep only run-args matching RIPEN_RUN_FILTER (an extended regex), if set; no args -> no output (not one empty run)
filter_runs() {
  [[ $# -eq 0 ]] && return 0
  if [[ -z "${RIPEN_RUN_FILTER:-}" ]]; then printf "%s\n" "$@"; else printf "%s\n" "$@" | grep -E -- "$RIPEN_RUN_FILTER" || true; fi
}

# seed_jobs TAG ROOT run-args... : one job per run looping over RIPEN_SEEDS (default 1-5) into ROOT/seed<s>/<run_name>,
# then one job (afterany, so one failed seed does not block the table) that recalibrates and writes summary.md and
# summary_recal.md under ROOT. RIPEN_SUMMARY_ARGS go to summarize_seeds.py; RIPEN_POST_CMD replaces that whole step.
seed_jobs() {
  local tag="$1" root="$2"; shift 2
  local runs; mapfile -t runs < <(filter_runs "$@"); set -- "${runs[@]}"
  local seeds="${RIPEN_SEEDS:-1 2 3 4 5}" i=0 deps=()
  for args in "$@"; do
    local data="data=avocado"; [[ " $args " == *" data="* ]] && data=""
    local cmd="fail=0; for s in $seeds; do $PY scripts/run/train.py $data $args seed=\$s +train.seed=\$s 'out_dir=$root/seed'\$s'/\${run_name}' || fail=1; done; exit \$fail"
    JOBS[${tag}_$i]=$(submit "$tag-$i" "$cmd"); [[ "${JOBS[${tag}_$i]}" != local ]] && deps+=("${JOBS[${tag}_$i]}"); i=$((i + 1))
  done
  local post="${RIPEN_POST_CMD:-$PY scripts/analysis/recalibrate.py $root && $PY scripts/analysis/summarize_seeds.py --root $root ${RIPEN_SUMMARY_ARGS:-} && $PY scripts/analysis/summarize_seeds.py --root $root --recal ${RIPEN_SUMMARY_ARGS:-}}"
  if [[ $LOCAL -eq 1 ]]; then bash -c "$post"; return; fi
  local dep=""; [[ ${#deps[@]} -gt 0 ]] && dep="--dependency=afterany:$(IFS=:; echo "${deps[*]}")"
  # shellcheck disable=SC2086
  JOBS[${tag}_summary]=$(sbatch --parsable --job-name="ripen-$tag-summary" --output="outputs/logs/%x-%j.out" --time=00:30:00 \
    --cpus-per-task=1 --mem=4G --account="$RIPEN_ACCOUNT" --partition="$RIPEN_PARTITION" --qos="$RIPEN_QOS" $dep \
    --wrap="cd '$RIPEN_ROOT' && source '$RIPEN_ENV/bin/activate' && $post")
}

# print the submitted job ids (call at the end of a study script)
report_jobs() {
  [[ $LOCAL -eq 1 ]] && return 0
  echo "submitted:"; for k in "${!JOBS[@]}"; do echo "  $k -> ${JOBS[$k]}"; done | sort
}
