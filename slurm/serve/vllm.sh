#!/usr/bin/env bash
# Dispatcher: launch the local vLLM OpenAI-compatible server sized for 1 or 2 GPUs.
#
# Usage:
#   slurm/serve/vllm.sh [MODEL]            # 2 GPUs (default)
#   GPUS=1 slurm/serve/vllm.sh [MODEL]     # 1 GPU
#
# All positional args and env overrides (MODEL, PORT, TP_SIZE, MAX_MODEL_LEN,
# DTYPE, QUANT, CUDA_VISIBLE_DEVICES, EXTRA_ARGS, ...) are forwarded to the
# sized launcher. See vllm_1gpu.sh / vllm_2gpu.sh for the full
# list of env overrides and the per-model presets.
#
# The pipeline clients (src/lfvqa/common/qwen/client.py) connect to this server via the
# VLLM_BASE_URL env var (default http://localhost:8000/v1).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPUS="${GPUS:-2}"

case "$GPUS" in
    1) exec "$HERE/vllm_1gpu.sh" "$@" ;;
    2) exec "$HERE/vllm_2gpu.sh" "$@" ;;
    *)
        echo "GPUS must be 1 or 2 (got '$GPUS')." >&2
        echo "For >2 GPUs, set TP_SIZE and CUDA_VISIBLE_DEVICES and run vllm_2gpu.sh directly." >&2
        exit 1
        ;;
esac
