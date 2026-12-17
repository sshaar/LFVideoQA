#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-caption-vlm
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --cpus-per-task=8
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/caption-vlm.%j.out
#SBATCH --requeue
#
# Serve the captioner VLM. Default Qwen/Qwen3.6-27B, which is video-capable —
# that is what makes `lfvqa caption --mode video` possible rather than sampling
# stills. Not in the local HF cache, so the FIRST run downloads ~55GB.
#
#   sbatch slurm/serve/caption-vlm.sbatch
#   MODEL=Qwen/Qwen3.6-27B-FP8 sbatch slurm/serve/caption-vlm.sbatch
#   # then, from the login node:
#   export VLLM_BASE_URL=http://<node>:8857/v1 VLLM_API_KEY=EMPTY
#
# Port 8857: not 8854 (belief server), 8855 (qagen teacher) or 8856 (judge), so
# the captioner can run alongside any of them.
#
# NO --language-model-only here. That flag drops the vision tower, and the
# server would then accept every request and silently ignore the video.
# Find slurm/_lib.sh whether this was submitted from the repo root, from a
# subdirectory, or run directly. Slurm copies the batch script to a node-local
# spool dir, so $BASH_SOURCE is NOT the file you submitted — $SLURM_SUBMIT_DIR is.
_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner
MODEL="${MODEL:-Qwen/Qwen3.6-27B}"
echo "serving $MODEL on $(hostname):8857"
exec vllm serve "$MODEL" \
  --host 0.0.0.0 --port 8857 \
  --tensor-parallel-size "${TP:-1}" --dtype bfloat16 \
  --max-model-len "${MAX_LEN:-32768}" --max-num-seqs "${MAX_SEQS:-16}" \
  --gpu-memory-utilization 0.92 \
  --api-key EMPTY \
  --download-dir /scratch/$USER/huggingface/hub \
  --served-model-name "$MODEL" \
  --reasoning-parser qwen3 \
  --allowed-local-media-path ${LFVQA_DATA_ROOT:-$PWD/data}/media \
  --enforce-eager -O0
# --allowed-local-media-path lets a future run pass file:// URLs instead of
# base64, which for tens of thousands of clips is a large saving in request size.
# -O0 because vllm017's triton is broken on this box (see slurm/serve/README.md).
