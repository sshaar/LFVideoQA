#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-asr
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/asr-vllm.%j.out
#SBATCH --requeue
#
# Serve the ASR model behind Tier-1's transcribe / subtitle_search.
#
# Tier-1 does NOT read data/subtitles — a video-only agent has no shipped .srt,
# and answering from one would make Tier-1 a relabelled Tier-0. So the speech
# tools need a real ASR model over the film's own audio.
#
#   sbatch slurm/serve/asr-vllm.sbatch
#   export LFVQA_ASR_BASE_URL=http://<node>:8858/v1
#
# Port 8858: not 8854 (belief), 8855 (teacher), 8856 (judge) or 8857 (captioner),
# so Tier-1's two models can be served alongside everything else.
# Find slurm/_lib.sh whether this was submitted from the repo root, from a
# subdirectory, or run directly. Slurm copies the batch script to a node-local
# spool dir, so $BASH_SOURCE is NOT the file you submitted — $SLURM_SUBMIT_DIR is.
_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner
MODEL="${MODEL:-Qwen/Qwen3-ASR}"
echo "serving $MODEL on $(hostname):8858"
exec vllm serve "$MODEL" \
  --host 0.0.0.0 --port 8858 \
  --dtype bfloat16 --api-key EMPTY \
  --download-dir /scratch/$USER/huggingface/hub \
  --served-model-name "$MODEL" \
  --enforce-eager -O0
