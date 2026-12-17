#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-embed-clips
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/embed-clips.%j.out
#
# Build the regular-tier find_clips index (`lfvqa embed.clips`) on <partition>, where
# the data tree is local. One SigLIP-2 pass per film: ffmpeg samples the source
# video at 0.3 fps, the frames are embedded, and the vectors are mean-pooled per
# 10 s window into data/embeddings/<film>/clips.<model>.npz.
#
#   sbatch slurm/experiments/embed-clips.sbatch                    # every film with video
#   FILMS="anora-2024 sinners-2025" sbatch slurm/experiments/embed-clips.sbatch
#
# History: slurm/experiments/embed-staged.sbatch tried this on kilian/nikola from
# a staged copy of the videos (2026-09-04); both attempts (510345, 510355) were
# cancelled before writing a single film and data/embeddings stayed empty, which
# is why the regular arm had never run as of 2026-09-09. This one reads the tree
# directly. `lfvqa embed.clips` is idempotent per film, so a requeued job picks up
# where it stopped.
set -uo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner

# ffmpeg: no module or system binary exists on the cluster; the env carries a
# static build via imageio-ffmpeg, symlinked at ~/bin/ffmpeg.
export PATH="$HOME/bin:$PATH"
command -v ffmpeg >/dev/null || { echo "ffmpeg not on PATH (expected ~/bin/ffmpeg)" >&2; exit 1; }
# Weights on node-local scratch, never $HOME (quota'd).
export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"
mkdir -p "$HF_HOME" logs

EMB="$(python -c 'from lfvqa import paths; print(paths.EMBEDDINGS_DIR)')"
echo "videos : $(python -c 'from lfvqa.experiments.embeddings import films_with_video as f; print(len(f()))')"
echo "out    : $EMB"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [ -n "${FILMS:-}" ]; then
  for f in $FILMS; do
    python -m lfvqa.experiments.embeddings --film "$f" || echo "!! $f failed"
  done
else
  python -m lfvqa.experiments.embeddings --all
fi
STATUS=$?

echo; echo "built:"
for d in "$EMB"/*/; do
  [ -d "$d" ] && echo "  $(basename "$d"): $(ls "$d" | tr '\n' ' ')"
done
exit $STATUS
