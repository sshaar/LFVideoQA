#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-policy-serve
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:2
#SBATCH --mem=256G
#SBATCH --cpus-per-task=16
#SBATCH --time=8:00:00
#SBATCH --output=logs/policy-serve.%j.out
#
# Serve the agent policy EXACTLY as slurm/experiments/zeroshot-gran.sbatch does
# (same parser, same absent reasoning parser, same prefix caching) but with no
# sweep attached, so a turn can be replayed by hand:
#
#   sbatch slurm/serve/policy-vllm.sbatch                 # text-only (gold / fast)
#   MM=1 sbatch slurm/serve/policy-vllm.sbatch            # multimodal (regular)
#   export LFVQA_MAIN_BASE_URL=http://127.0.0.1:<port>/v1   # port is in the log
#
# 127.0.0.1 reaches it only from the same node; otherwise use the node's
# hostname. It idles until the time limit or scancel; nothing here writes under
# data/.
set -uo pipefail
_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner
export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"
mkdir -p "$HF_HOME" logs

POLICY="${POLICY:-Qwen/Qwen3.6-35B-A3B}"
TP="${TP:-2}"
MAX_LEN="${MAX_LEN:-131072}"
PORT="${LFVQA_PORT:-$(( 8600 + SLURM_JOB_ID % 300 ))}"
MEDIA="$(python -c 'from lfvqa import paths; print(paths.MEDIA_DIR)')"
if [[ "${MM:-0}" == "1" ]]; then
  MM_FLAG="--allowed-local-media-path $MEDIA"
  export VLLM_VIDEO_LOADER_BACKEND="${VLLM_VIDEO_LOADER_BACKEND:-opencv_dynamic}"
else
  MM_FLAG="--language-model-only"
fi
echo "serving $POLICY  TP=$TP  port=$PORT  $MM_FLAG"
echo "export LFVQA_MAIN_BASE_URL=http://127.0.0.1:$PORT/v1 LFVQA_TOOL_BASE_URL=http://127.0.0.1:$PORT/v1"
# shellcheck disable=SC2086
exec vllm serve "$POLICY" --port "$PORT" --tensor-parallel-size "$TP" \
     --gpu-memory-utilization "${LFVQA_GPU_UTIL:-0.90}" --served-model-name "$POLICY" \
     --max-model-len "$MAX_LEN" \
     --enable-prefix-caching \
     --enable-auto-tool-choice --tool-call-parser qwen3_xml \
     $MM_FLAG \
     --download-dir "$HF_HOME/hub"
