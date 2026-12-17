#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-prefetch
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/prefetch.%j.out
#
# Download every captioner's weights WITHOUT holding a GPU.
#
#   sbatch slurm/baselines/prefetch-weights.sbatch              # every model with min_gpus<=2
#   sbatch slurm/baselines/prefetch-weights.sbatch qwen3-vl-32b internvl3.5-38b
#
# Why this is its own job: the sweep job serves a model on 2 A100s and vLLM
# downloads the weights itself, on the GPU's clock. The last --all-video attempt
# spent 85 minutes of A100 time on Qwen3.6-35B-A3B's download-and-load and then
# died without captioning anything. Weights are a CPU/network problem; paying for
# them with GPU-hours is the most expensive way to solve it.
#
# Ordered smallest-first on purpose: a partial run still leaves several complete
# models to sweep with, rather than one 77GB checkpoint half fetched.
_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner

# == paths.HF_HOME. $HOME is quota'd and one sweep's worth of weights is several
# times the quota; a full $HOME fails every process at once, including the shell
# you would use to clean it up.
export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"
mkdir -p "$HF_HOME"

# hf_transfer is a large speed-up and an outright FAILURE when the flag is set
# without the package: huggingface_hub raises rather than falling back, so every
# download in the queue dies instantly. Enable it only if it imports.
if python -c "import hf_transfer" 2>/dev/null; then
  export HF_HUB_ENABLE_HF_TRANSFER=1
  echo "hf_transfer: enabled"
else
  unset HF_HUB_ENABLE_HF_TRANSFER
  echo "hf_transfer: not installed — using the standard downloader"
fi

echo "cache: $HF_HOME  ($(df -BG --output=avail "$HF_HOME" | tail -1 | tr -dc '0-9')GB free)"
exec python -m lfvqa.baselines.prefetch "$@"
