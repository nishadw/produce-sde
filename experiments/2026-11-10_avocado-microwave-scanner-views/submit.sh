#!/usr/bin/env bash
# A2SL microwave scanner views + first AML runs. Outputs: outputs/a2sl_views/, outputs/a2sl_aml{,_std}/.
# Run from anywhere: bash experiments/2026-11-10_avocado-microwave-scanner-views/submit.sh <stage> [--dry-run|--local]   (or: bash run_umiacs.sh exp 2026-11-10_avocado-microwave-scanner-views <stage>)
# Stages: a2sl-views a2sl-aml
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/slurm/lib.sh"; parse_flags "$@"; set -- "${ARGS[@]+"${ARGS[@]}"}"

# A2SL: which microwave view predicts best (experiments/2026-11-10_avocado-microwave-scanner-views/report.md). One job per model x input x view, each looping
# 3 seeds x 4 folds; inputs mw / photo_mw at every view (0..300, six pooled, six side by side), plus photo only and the
# no-sensor control. RIPEN_VIEW_LABELS=input reruns the presented setup (labels as inputs); default hidden. Jobs alternate
# GPU / 2-CPU so more run at once under the per-user caps (4 GPUs, 32 CPUs). RIPEN_SCAN_STD=1: z-scored microwave
# numbers (round 3), into labels_<mode>_std (and outputs/a2sl_aml_std for a2sl-aml).
VIEW_MODELS=(${RIPEN_VIEW_MODELS:-latent_ode latent_sde})
stage_a2sl_views() {
  local deps=() m i v j n=0 lab="${RIPEN_VIEW_LABELS:-hidden}" args=() std="" sfx=""
  if [[ "${RIPEN_SCAN_STD:-0}" == 1 ]]; then std="data.scan_standardize=true "; sfx="_std"; fi
  for m in "${VIEW_MODELS[@]}"; do
    for i in mw photo_mw; do for v in all concat 0+120+240 60+180+300 0 60 120 180 240 300; do args+=("--model $m --input $i --view $v"); done; done
    # photo-only / time-only runs do not read scans: in the _std root reuse the raw-root runs when they exist
    for i in photo time; do [[ -z "$sfx" || ! -d outputs/a2sl_views/labels_$lab/seed1/${m}_$i ]] && args+=("--model $m --input $i"); done
  done
  local root="outputs/a2sl_views/labels_$lab$sfx"
  for a in "${args[@]}"; do
    local name="views-${lab}${sfx}-$(echo "$a" | awk '{print $2"-"$4"-"$6}')"
    if (( n % 2 )); then
      j=$(RIPEN_GPU=none RIPEN_CPUS=2 submit "$name" "JAX_PLATFORMS=cpu $PY scripts/run/a2sl_views.py $std$a --labels $lab --out $root --seeds 1 2 3")
    else
      j=$(submit "$name" "$PY scripts/run/a2sl_views.py $std$a --labels $lab --out $root --seeds 1 2 3")
    fi
    deps+=("$j"); n=$((n + 1))
  done
  if [[ -n "$sfx" ]]; then  # photo-only and time-only runs do not read scans: reuse them
    for m in "${VIEW_MODELS[@]}"; do for d in outputs/a2sl_views/labels_$lab/seed*/${m}_photo outputs/a2sl_views/labels_$lab/seed*/${m}_time; do [[ -d "$d" ]] || continue
      mkdir -p "$root/$(basename "$(dirname "$d")")"; ln -sfn "$(realpath "$d")" "$root/$(basename "$(dirname "$d")")/$(basename "$d")"
    done; done
  fi
  local post="$PY scripts/analysis/a2sl_views_summary.py --root $root && $PY scripts/analysis/a2sl_views_summary.py --root $root --recal"
  if [[ $LOCAL -eq 1 ]]; then JAX_PLATFORMS=cpu bash -c "$post"; return; fi
  JOBS[views_summary]=$(sbatch --parsable --job-name=ripen-views-summary --output="outputs/logs/%x-%j.out" --time=00:30:00 \
    --cpus-per-task=1 --mem=8G --account="$RIPEN_ACCOUNT" --partition="$RIPEN_PARTITION" --qos="$RIPEN_QOS" \
    --dependency=afterany:$(IFS=:; echo "${deps[*]}") \
    --wrap="cd '$RIPEN_ROOT' && source '$RIPEN_ENV/bin/activate' && export JAX_PLATFORMS=cpu && $PY scripts/analysis/a2sl_views_summary.py --root $root && $PY scripts/analysis/a2sl_views_summary.py --root $root --recal")
  JOBS[views_n]=${#deps[@]}
}

# AML on A2SL (experiments/2026-11-10_avocado-microwave-scanner-views/report.md): photo + microwave teacher (RIPEN_AML_VIEW, default all = six pooled, the best photo + microwave input in the hidden-label view study) -> photo-only
# students; one job per model x method, 3 seeds x 4 folds; alternating GPU / 2-CPU like a2sl-views
stage_a2sl_aml() {
  local deps=() m me j n=0 v="${RIPEN_AML_VIEW:-all}" args=() std="" out="outputs/a2sl_aml"
  if [[ "${RIPEN_SCAN_STD:-0}" == 1 ]]; then std="data.scan_standardize=true "; out="outputs/a2sl_aml_std"; fi
  for m in "${VIEW_MODELS[@]}"; do
    for me in ${RIPEN_AML_METHODS:-photo teacher kd feat kd_feat samd}; do args+=("--model $m --method $me"); done
    [[ -z "${RIPEN_AML_METHODS:-}" ]] && args+=("--model $m --method kd --alpha 0.5 --temp 1 --gamma 0.5 --tag _a05_t1")
    while IFS= read -r x; do [[ -n "$x" ]] && args+=("--model $m $x"); done <<< "${RIPEN_AML_EXTRA:-}"  # one variant per line
  done
  for a in "${args[@]}"; do
    local name="aml-$(echo "$a" | awk '{print $2"-"$4}')$(echo "$a" | grep -o -- '--tag [^ ]*' | cut -d' ' -f2 || true)"
    if (( n % 2 )); then
      j=$(RIPEN_GPU=none RIPEN_CPUS=2 submit "$name" "JAX_PLATFORMS=cpu $PY scripts/run/a2sl_aml.py $std$a --view $v --out $out --seeds 1 2 3")
    else
      j=$(submit "$name" "$PY scripts/run/a2sl_aml.py $std$a --view $v --out $out --seeds 1 2 3")
    fi
    deps+=("$j"); n=$((n + 1))
  done
  local post="$PY scripts/analysis/a2sl_aml_summary.py --root $out && $PY scripts/analysis/a2sl_aml_summary.py --root $out --recal"
  if [[ $LOCAL -eq 1 ]]; then JAX_PLATFORMS=cpu bash -c "$post"; return; fi
  JOBS[aml_summary]=$(sbatch --parsable --job-name=ripen-aml-summary --output="outputs/logs/%x-%j.out" --time=00:30:00 \
    --cpus-per-task=1 --mem=8G --account="$RIPEN_ACCOUNT" --partition="$RIPEN_PARTITION" --qos="$RIPEN_QOS" \
    --dependency=afterany:$(IFS=:; echo "${deps[*]}") \
    --wrap="cd '$RIPEN_ROOT' && source '$RIPEN_ENV/bin/activate' && export JAX_PLATFORMS=cpu && $PY scripts/analysis/a2sl_aml_summary.py --root $out && $PY scripts/analysis/a2sl_aml_summary.py --root $out --recal")
  JOBS[aml_n]=${#deps[@]}
}


case "${1:-}" in
  a2sl-views) stage_a2sl_views ;;
  a2sl-aml) stage_a2sl_aml ;;
  *) echo "usage: $0 <stage> [--dry-run|--local]; stages: a2sl-views a2sl-aml" >&2; exit 2 ;;
esac
report_jobs
