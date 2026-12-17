#!/usr/bin/env bash
#SBATCH --job-name=dvu-serve
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/serve_qwen.%j.out
#
# Serve the Qwen orchestrator (tool-calling enabled) on a GPU node.
#   sbatch scripts/sbatch/serve_qwen.sbatch                       # default model
#   MODEL=outputs/sft/qwen3.5-trails/merged sbatch scripts/sbatch/serve_qwen.sbatch
# Then read the node from logs/serve_qwen.<jobid>.out and export LFVQA_MAIN_BASE_URL.
set -euo pipefail
source ${CONDA_EXE%/bin/conda}/etc/profile.d/conda.sh
conda activate vllm017
cd "$SLURM_SUBMIT_DIR"
exec bash scripts/serve_qwen.sh "${MODEL:-}"
