#!/usr/bin/env bash
# Entry point on UMIACS (or any SLURM cluster, or a workstation with --local).
#
#   bash run_umiacs.sh setup                     # sbatch job: venv + editable install + CPU tests + smoke (run once)
#   bash run_umiacs.sh data                      # sbatch job: download avocado if incomplete, features, split files
#   bash run_umiacs.sh pipeline                  # setup -> data -> the first study's full run, chained with afterok
#   bash run_umiacs.sh list                      # every study, oldest first
#   bash run_umiacs.sh exp <id> [part] <stage>   # run experiments/<id>/submit[_<part>].sh <stage>
#
# <id> can be the full folder name (2026-11-30_frailty-clock) or any unique substring of it (frailty).
# Add --dry-run to print every sbatch command without submitting, --local to run inline (no sbatch).
# Helpers, SLURM defaults and env overrides: scripts/slurm/lib.sh. Experiment log: experiments/README.md.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/scripts/slurm/lib.sh"
parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"
CMD="${1:-}"; shift || true

# setup and data are whole stages; outside --local they resubmit this script as one sbatch job
self_job() { JOBS[$1]=$(submit_raw "$1" "bash run_umiacs.sh $1 --local" "$2" "${@:3}"); }

stage_setup() {
  [[ -d "$RIPEN_ENV" ]] || "${RIPEN_PYTHON:-python3}" -m venv "$RIPEN_ENV"
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q -e ".[dev,features]"
  if command -v nvidia-smi >/dev/null 2>&1; then "$PY" -m pip install -q -U "jax[cuda12]"; fi
  JAX_PLATFORMS=cpu "$PY" -m pytest -q -m "not slow"
  JAX_PLATFORMS=cpu "$PY" scripts/run/smoke_all.py
}

stage_data() {
  local n_img=0; [[ -d data/avocado/images ]] && n_img=$(find data/avocado/images -name '*.jpg' | wc -l)
  [[ $n_img -ge 14710 ]] || "$PY" scripts/data/download_avocado.py --workers 8 || die "avocado download incomplete; rerun data"
  "$PY" -c "from ripen.data.avocado import load_avocado; n = len(load_avocado('data/avocado')); print('avocado items', n); assert n == 478"
  [[ -d data/a2sl ]] && "$PY" scripts/data/ingest_a2sl.py || echo "note: data/a2sl not present; A2SL studies will be skipped"
  # the loaders read the feature caches, so extract them before the splits
  [[ -f data/features/avocado_resnet18.npz ]] || "$PY" scripts/data/extract_features.py --data avocado --root data/avocado --out data/features/avocado_resnet18.npz --device "$( [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && echo cuda || echo cpu )"
  if [[ -d data/a2sl && ! -f data/features/a2sl_resnet18.npz ]]; then "$PY" scripts/data/extract_features.py --data a2sl --out data/features/a2sl_resnet18.npz --device cpu; fi
  "$PY" scripts/data/make_splits.py data=avocado
  for g in T10 T20 Tamb; do "$PY" scripts/data/make_splits.py data=avocado splits.mode=logo splits.held_out=$g; done
}

# resolve a study id or unique substring to its folder name
study_dir() {
  local q="$1" hits=()
  [[ -d "experiments/$q" ]] && { echo "$q"; return; }
  for d in experiments/*/; do d="${d%/}"; d="${d#experiments/}"; [[ "$d" == *"$q"* ]] && hits+=("$d"); done
  [[ ${#hits[@]} -eq 1 ]] || die "'$q' matches ${#hits[@]} studies: ${hits[*]:-none} (bash run_umiacs.sh list)"
  echo "${hits[0]}"
}

flags=(); [[ $LOCAL -eq 1 ]] && flags+=(--local); [[ $DRY -eq 1 ]] && flags+=(--dry-run)
case "$CMD" in
  setup) if [[ $LOCAL -eq 1 ]]; then stage_setup; else self_job setup 02:00:00; fi ;;
  data) if [[ $LOCAL -eq 1 ]]; then stage_data; else self_job data 04:00:00; fi ;;
  pipeline)
    [[ $LOCAL -eq 1 ]] && die "pipeline is the sbatch chain; use setup/data --local and exp ... --local instead"
    self_job setup 02:00:00; self_job data 04:00:00 "${JOBS[setup]}"
    RIPEN_AFTER="${JOBS[data]}" bash experiments/2026-10-28_avocado-latent-sde-vs-baselines/submit.sh all "${flags[@]+"${flags[@]}"}" ;;
  list) for d in experiments/*/; do d="${d%/}"; s="${d#experiments/}"; printf "%s  %s\n" "$s" "$(ls "$d" | grep -E '^submit' | tr '\n' ' ')"; done; exit 0 ;;
  exp)
    [[ $# -ge 1 ]] || die "usage: bash run_umiacs.sh exp <id> [part] <stage>"
    sid="$(study_dir "$1")"; shift
    script="experiments/$sid/submit.sh"
    if [[ $# -ge 1 && -f "experiments/$sid/submit_$1.sh" ]]; then script="experiments/$sid/submit_$1.sh"; shift; fi
    [[ -f "$script" ]] || die "$script does not exist"
    exec bash "$script" "$@" "${flags[@]+"${flags[@]}"}" ;;
  *) die "usage: bash run_umiacs.sh setup|data|pipeline|list|exp <id> [part] <stage> [--dry-run|--local]" ;;
esac
report_jobs
