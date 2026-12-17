#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-judge
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/judge-vllm.%j.out
#SBATCH --requeue
#
# The FROZEN judge for eval and GRPO, on its own endpoint.
#
# Its own endpoint is not a convenience — lfvqa.experiments.reward.judge REFUSES to
# score when the judge URL or model equals the policy's. A policy graded by
# itself has no independent signal, and the failure is invisible in the loss.
#
#   sbatch slurm/serve/judge-vllm.sbatch
#   # then, from the login node:
#   export LFVQA_JUDGE_BASE_URL=http://<node>:8856/v1
#   export LFVQA_JUDGE_MODEL=Qwen/Qwen3.5-27B
#
# Port 8856: deliberately not 8854 (the belief server) or 8855 (the qagen
# teacher), so this can never collide with either.
# Find slurm/_lib.sh whether this was submitted from the repo root, from a
# subdirectory, or run directly. Slurm copies the batch script to a node-local
# spool dir, so $BASH_SOURCE is NOT the file you submitted — $SLURM_SUBMIT_DIR is.
_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner
exec vllm serve Qwen/Qwen3.5-27B \
  --host 0.0.0.0 --port 8856 \
  --tensor-parallel-size 1 --dtype bfloat16 \
  --max-model-len 22000 --max-num-seqs 256 \
  --gpu-memory-utilization 0.95 \
  --api-key EMPTY \
  --download-dir /scratch/$USER/huggingface/hub \
  --served-model-name Qwen/Qwen3.5-27B \
  --reasoning-parser qwen3 --language-model-only \
  --enforce-eager -O0
