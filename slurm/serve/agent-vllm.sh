#!/usr/bin/env bash
# Bring up the Qwen orchestrator as an OpenAI-compatible vLLM server, with native
# tool-calling enabled. Thin wrapper over the Code repo's slurm/serve/vllm.sh.
#
# Run this ON a GPU node (e.g. inside `sbatch scripts/sbatch/serve_qwen.sbatch`,
# or an salloc), under the vllm017 env.
#
#   scripts/serve_qwen.sh [MODEL]
#   GPUS=2 PORT=8000 scripts/serve_qwen.sh outputs/sft/qwen3.5-trails/merged
#
# After it prints "host:port", point the agent at it from the login node:
#   export LFVQA_MAIN_BASE_URL=http://<that-host>:<port>/v1
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_REPO="$(cd "$HERE/../.." && pwd)"            # deep-video-understanding lives inside the Code repo
START="$CODE_REPO/slurm/serve/vllm.sh"
[[ -x "$START" ]] || { echo "ERROR: $START not found/executable" >&2; exit 1; }

MODEL="${1:-${LFVQA_MAIN_MODEL:-Qwen/Qwen3.5-4B}}"
export PORT="${PORT:-8000}"
export GPUS="${GPUS:-1}"
# Native function-calling for the agent's tools=[...] field (Qwen3.5 parser).
export EXTRA_ARGS="${EXTRA_ARGS:-} --enable-auto-tool-choice --tool-call-parser qwen3_coder"

echo "Serving '$MODEL' on $(hostname):$PORT — from the login node, run:"
echo "  export LFVQA_MAIN_BASE_URL=http://$(hostname):$PORT/v1"
echo "  export LFVQA_MAIN_MODEL=$MODEL"
exec "$START" "$MODEL"
