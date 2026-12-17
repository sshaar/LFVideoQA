#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-filmqa-both
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=48:00:00
#SBATCH --output=logs/filmqa-both.%j.out
#SBATCH --requeue
#
# Both subtitle arms of one film arm, against ONE server.
#
#   sbatch slurm/baselines/filmqa-both.sbatch --model qwen3.6-35b-a3b --fps 0.15 ...
#
# Everything after the script name is the arm MINUS the subtitle axis: this job
# supplies `--no-subtitles` itself for the silent pass and omits it for the srt
# pass. Passing --no-subtitles here is refused, because the whole point is that
# this job owns that flag.
#
# Why one server is correct and not a shortcut: `FilmArm.serve_flags` is built
# from `max_pixels` (the measured pixel ceiling), the model, the EVS rate and
# the loader. `subtitles` is not referenced anywhere in it — the subtitles ride
# in the PROMPT, not in the server. So both arms compare equal against the same
# exported LFVQA_FILMQA_SERVE_FLAGS, and reloading 33 GiB of weights between them
# would buy nothing. The reel is likewise shared: ReelSpec has no subtitle axis.
#
# The arms still differ where it matters — the run filters films that overflow
# the window once subtitles are added (oppenheimer, killers), so the srt pass
# legitimately answers fewer films than the silent one.
set -euo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"

for _a in "$@"; do
    [[ "$_a" == "--no-subtitles" ]] && {
        echo "--no-subtitles is this job's to set: it runs BOTH arms." >&2; exit 2; }
done

MODEL_KEY=""
_prev=""
for _a in "$@"; do
    [[ "$_prev" == "--model" ]] && MODEL_KEY="$_a"
    _prev="$_a"
done
ENV_NAME="$(PYTHONPATH="$_d/src" python -c "
from lfvqa.baselines import models
from lfvqa.baselines.filmqa.arms import DEFAULT_MODEL
print(models.serving_env('${MODEL_KEY:-}' or DEFAULT_MODEL))" 2>/dev/null)"
[ -n "$ENV_NAME" ] || ENV_NAME=vllm017
lfvqa_activate "$ENV_NAME"
lfvqa_banner
echo "env    : $ENV_NAME (model ${MODEL_KEY:-default})"

RUN="python -m lfvqa.baselines.filmqa.run"
SCRATCH="${LFVQA_SCRATCH:-/scratch/$USER}"

# Reels first, so the serve plan measures what exists rather than falling back
# to a theoretical worst case. At a NEW fps no reel exists yet, and that
# fallback is what asked for a 596,160-token profile and OOMed at startup.
echo "Building reels ..."
python -m lfvqa.baselines.filmqa.run --prebuild-reels --no-subtitles "$@"

# The silent arm names the server; the srt arm compares equal to it (see above).
eval "$($RUN --print-serve-plan --no-subtitles "$@")"
export LFVQA_FILMQA_SERVE_FLAGS
echo "model  : $LFVQA_FILMQA_MODEL  (TP $LFVQA_FILMQA_GPUS, max-model-len $LFVQA_FILMQA_MAX_LEN)"
echo "flags  : $LFVQA_FILMQA_SERVE_FLAGS"

SRT_FLAGS="$($RUN --print-serve-plan "$@" | sed -n 's/^LFVQA_FILMQA_SERVE_FLAGS=//p' | tr -d "'")"
if [[ "$SRT_FLAGS" != "$LFVQA_FILMQA_SERVE_FLAGS" ]]; then
    echo "the two arms want different servers; this job cannot host both." >&2
    echo "  silent: $LFVQA_FILMQA_SERVE_FLAGS" >&2
    echo "  srt   : $SRT_FLAGS" >&2
    exit 3
fi
echo "both arms agree on the server."

FLAGS_FILE="$REPO/logs/filmqa-both.${SLURM_JOB_ID:-local}.flags"
$RUN --print-serve-flags --no-subtitles "$@" > "$FLAGS_FILE"

export VLLM_PORT="${VLLM_PORT:-$(bash "$REPO/slurm/serve/pick_free_port.sh" $(( 8001 + ${SLURM_JOB_ID:-0} % 1000 )))}"
export VLLM_BASE_URL="http://localhost:$VLLM_PORT/v1"
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

GPUS="$LFVQA_FILMQA_GPUS" \
PORT="$VLLM_PORT" \
API_KEY="$VLLM_API_KEY" \
MAX_MODEL_LEN="$LFVQA_FILMQA_MAX_LEN" \
LANGUAGE_MODEL_ONLY=0 \
MM_CACHE_GB="${MM_CACHE_GB:-16}" \
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.93}" \
VLLM_VIDEO_LOADER_BACKEND="$LFVQA_FILMQA_VIDEO_BACKEND" \
ENABLE_PREFIX_CACHING=1 \
ALLOWED_LOCAL_MEDIA_PATH="$SCRATCH" \
EXTRA_ARGS_FILE="$FLAGS_FILE" \
    bash "$REPO/slurm/serve/vllm.sh" "$LFVQA_FILMQA_MODEL" \
    > "$REPO/logs/filmqa-both-vllm.${SLURM_JOB_ID:-local}.out" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "Waiting for vLLM at $VLLM_BASE_URL ..."
ready=0
for _ in $(seq 1 240); do
    if curl -sf "http://localhost:$VLLM_PORT/health" >/dev/null 2>&1; then
        echo "vLLM is up."; ready=1; break
    fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "vLLM died during startup; see logs/filmqa-both-vllm.${SLURM_JOB_ID:-local}.out" >&2
        exit 1
    fi
    sleep 10
done
[[ "$ready" == "1" ]] || { echo "vLLM not ready within 40 min." >&2; exit 1; }

# One pass per subtitle setting. The engine is checked between them: a dead
# server still answers /health never, but the run itself exits 0 after skipping
# every film, so without this the second arm would burn a full pass proving the
# same thing the first one just proved.
status=0
for mode in silent srt; do
    echo; echo "===================== arm: $mode ====================="
    if ! curl -sf "http://localhost:$VLLM_PORT/health" >/dev/null 2>&1; then
        echo "vLLM is not healthy before the $mode arm; stopping." >&2
        status=1; break
    fi
    extra=()
    [[ "$mode" == "silent" ]] && extra=(--no-subtitles)
    if ! $RUN "${extra[@]}" "$@"; then
        echo "the $mode arm exited non-zero." >&2
        status=1
    fi
done

echo
echo "done (status $status)"
exit $status
