#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-segments
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/segments.%j.out
#
# Baseline stages 1-2: cut each film into segments (BOTH strategies), then
# extract the media the captioner will see. CPU-bound ffmpeg work — no GPU.
# Needs films in data/video/ (the repo ships none).
#
#   sbatch slurm/baselines/segments.sbatch --film sinners-2025
#   MODE=keyframes sbatch slurm/baselines/segments.sbatch
# Find slurm/_lib.sh whether this was submitted from the repo root, from a
# subdirectory, or run directly. Slurm copies the batch script to a node-local
# spool dir, so $BASH_SOURCE is NOT the file you submitted — $SLURM_SUBMIT_DIR is.
_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner
python -m lfvqa.baselines.segments.detect "$@"
exec python -m lfvqa.baselines.segments.media --mode "${MODE:-video}" "$@"
