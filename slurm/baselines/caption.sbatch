#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-caption
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=48:00:00
#SBATCH --output=logs/caption.%j.out
#
# Baseline stage 3: describe every segment. No GPU of its own — it talks to the
# VLM served by slurm/serve/caption-vlm.sbatch over HTTP, so the server survives
# a captioning run being killed and restarted.
#
#   sbatch slurm/serve/caption-vlm.sbatch          # once
#   export VLLM_BASE_URL=http://<node>:8857/v1
#   sbatch slurm/baselines/caption.sbatch --film sinners-2025
# Find slurm/_lib.sh whether this was submitted from the repo root, from a
# subdirectory, or run directly. Slurm copies the batch script to a node-local
# spool dir, so $BASH_SOURCE is NOT the file you submitted — $SLURM_SUBMIT_DIR is.
_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner
: "${VLLM_BASE_URL:?set it to the caption-vlm server, e.g. http://<node>:8857/v1}"
exec python -m lfvqa.baselines.captions.caption "$@"
