#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-evgiven-video
#SBATCH --nodes=1
#SBATCH --mem=200G
#SBATCH --cpus-per-task=16
#SBATCH --time=48:00:00
#SBATCH --requeue
#
# Setting C (cited_scenes_video). The server is brought up EXACTLY as
# slurm/baselines/filmqa.sbatch brings it up for the published "Video w/o audio
# + subtitles" arm film.0.2fps.288p.evs00.srt.<model>: same env, same serve plan
# and flags (from filmqa.run --print-serve-plan / --print-serve-flags with the
# same arm args), same slurm/serve/vllm.sh launcher, same loader backend, prefix
# caching, MM cache, GPU memory and local-media path. Only the answering step is
# ours (experiments/evidence_given/video.py answer).
#
#   MODEL=qwen3.6-35b-a3b SMOKE=1 sbatch --gres=gpu:nvidia_a100-sxm4-80gb:2 \
#     --output=experiments/evidence_given/logs/%x.%j.out experiments/evidence_given/run_video.sbatch
set -euo pipefail
_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
source "$_d/slurm/_lib.sh"
MODEL_KEY="${MODEL:?set MODEL}"
ARM_ARGS=(--model "$MODEL_KEY" --fps 0.2 --height 288 --evs 0)
SMOKE_ARG=""; [ "${SMOKE:-0}" = "1" ] && SMOKE_ARG="--smoke"
ENV_NAME="$(PYTHONPATH="$_d/src" python -c "
from lfvqa.baselines import models
print(models.serving_env('$MODEL_KEY'))" 2>/dev/null)"
lfvqa_activate "${ENV_NAME:-vllm017}"
lfvqa_banner
export PATH="$HOME/bin:$PATH"
RUN="python -m lfvqa.baselines.filmqa.run"
SCRATCH="${LFVQA_SCRATCH:-/scratch/$USER}"
eval "$($RUN --print-serve-plan "${ARM_ARGS[@]}")"
export LFVQA_FILMQA_SERVE_FLAGS
echo "published arm: $LFVQA_FILMQA_ARM   model $LFVQA_FILMQA_MODEL  TP $LFVQA_FILMQA_GPUS  len $LFVQA_FILMQA_MAX_LEN"
echo "flags: $LFVQA_FILMQA_SERVE_FLAGS"
LOGDIR="$REPO/experiments/evidence_given/logs"; mkdir -p "$LOGDIR"
FLAGS_FILE="$LOGDIR/video.${SLURM_JOB_ID:-local}.flags"
$RUN --print-serve-flags "${ARM_ARGS[@]}" > "$FLAGS_FILE"
export VLLM_PORT="${VLLM_PORT:-$(bash "$REPO/slurm/serve/pick_free_port.sh" $(( 8001 + ${SLURM_JOB_ID:-0} % 1000 )))}"
export VLLM_BASE_URL="http://localhost:$VLLM_PORT/v1"
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"
GPUS="$LFVQA_FILMQA_GPUS" PORT="$VLLM_PORT" API_KEY="$VLLM_API_KEY" \
MAX_MODEL_LEN="$LFVQA_FILMQA_MAX_LEN" LANGUAGE_MODEL_ONLY=0 \
MM_CACHE_GB="${MM_CACHE_GB:-16}" GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.93}" \
VLLM_VIDEO_LOADER_BACKEND="$LFVQA_FILMQA_VIDEO_BACKEND" ENABLE_PREFIX_CACHING=1 \
ALLOWED_LOCAL_MEDIA_PATH="$SCRATCH" EXTRA_ARGS_FILE="$FLAGS_FILE" \
    bash "$REPO/slurm/serve/vllm.sh" "$LFVQA_FILMQA_MODEL" \
    > "$LOGDIR/server.video.$MODEL_KEY.${SLURM_JOB_ID:-local}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
# Clips are cached on scratch; this only builds the ones missing (CPU, while weights load).
python "$REPO/experiments/evidence_given/video.py" build $SMOKE_ARG --workers 12 2>&1 | grep -v "CACHE" | tail -3 || true
ready=0
for _ in $(seq 1 240); do
  curl -sf "http://localhost:$VLLM_PORT/health" >/dev/null 2>&1 && { ready=1; break; }
  kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM died during startup"; exit 1; }
  sleep 10
done
[[ "$ready" == "1" ]] || { echo "vLLM not ready within 40 min"; exit 1; }
echo "server ready $(date +%H:%M:%S)"
python "$REPO/experiments/evidence_given/video.py" answer --model "$MODEL_KEY" \
    --base-url "$VLLM_BASE_URL" --concurrency "${CONCURRENCY:-16}" $SMOKE_ARG 2>&1 \
  | grep --line-buffered -aviE "CACHE (HIT|MISS)"
