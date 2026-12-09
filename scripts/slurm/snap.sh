# shellcheck shell=bash
# Source after scripts/slurm/lib.sh (and parse_flags) from a study's submit script: jobs run from a frozen copy of HEAD,
# so editing the repo while they run cannot change their code (the drivers start a fresh train.py per fold, which
# re-imports ripen). The copy is a plain `git archive` export (no git worktree) in ../produce-sde-runs/<sha>;
# data/, outputs/ and .ripen.env are symlinked from the repo, and PYTHONPATH puts the snapshot's src first, ahead of
# the editable install. Commit first: uncommitted changes are not in the snapshot.
REPO="$RIPEN_REPO"
SHA="$(git -C "$REPO" rev-parse --short HEAD)"
SNAP="$(dirname "$REPO")/produce-sde-runs/$SHA"
if [[ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]]; then echo "warning: uncommitted changes are not in snapshot $SHA" >&2; fi
if [[ $DRY -eq 0 && ! -d "$SNAP" ]]; then
  mkdir -p "$SNAP"
  git -C "$REPO" archive --format=tar HEAD | tar -x -C "$SNAP"
  rm -rf "$SNAP/data"
  ln -s "$REPO/data" "$SNAP/data"; ln -s "$REPO/outputs" "$SNAP/outputs"; ln -s "$REPO/.ripen.env" "$SNAP/.ripen.env"
fi
SNAP_ENV="cd '$SNAP' && source ./.ripen.env && source \$RIPEN_ENV/bin/activate && export PYTHONPATH='$SNAP/src' JAX_PLATFORMS=cpu"
# sub NAME "command" [sbatch args...]  -> job id; runs in the snapshot, 2 CPUs / 16 GB / 12 h unless overridden
sub() { local name="$1" cmd="$2"; shift 2
  sbatch --parsable -p class -A class -q default -c 2 --mem=16G -t 12:00:00 -J "ripen-$name" \
    -o "$REPO/outputs/logs/%x-%j.out" "$@" --wrap "$SNAP_ENV && $cmd"; }
