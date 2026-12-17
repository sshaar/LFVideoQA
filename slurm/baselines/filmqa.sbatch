#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-filmqa
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=48:00:00
#SBATCH --output=logs/filmqa.%j.out
#SBATCH --requeue
#
# --requeue because this job is long (~1.5 h) and preemptible, and because it is
# genuinely resumable: every answer is written to the response cache the moment
# it is produced, keyed by arm and question TEXT. A requeued run rebuilds no
# reels (cached on scratch), reloads the weights, and replays every question it
# already answered for free — it reports "N of M already cached" per film. The
# only cost of being preempted is the ~18 min of vLLM startup.
#
# Baseline 2b: put the WHOLE film in the context, then answer its questions.
#
#   sbatch slurm/baselines/filmqa.sbatch                       # every film, default arm
#   sbatch slurm/baselines/filmqa.sbatch --film sinners-2025
#   sbatch slurm/baselines/filmqa.sbatch --fps 0.5 --no-subtitles
#
# Everything after the script name is the ARM, and it is forwarded verbatim to
# three consumers: the serve plan, the reel prebuild, and the run. One argv, one
# arm — the server cannot end up configured for a different arm than the one
# whose name the answers are filed under. See lfvqa.baselines.filmqa.arms.
#
# Why 2 GPUs and this much host RAM:
#   * Qwen3-VL-30B-A3B is 31B MoE (3B active), ~61 GB bf16 -> TP 2 on A100-80GB.
#     Its KV is 96 KB/token, so the full 262144 window is 25 GB and still leaves
#     ~58 GB free. The MoE is the point: a 130k-token prefill is compute-bound,
#     and 3B active does it at roughly a tenth of a dense 32B's FLOPs.
#   * --mem is large because vLLM's multimodal processor cache holds the DECODED
#     reel in host RAM (a 2h reel at 512x288 is ~3 GB of pixels). That cache is
#     what stops the two-hour decode and the vision tower re-running per question.
set -euo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
# The env comes from the model, not from a constant: Gemma 4 lives in vllm019
# (ModelSpec.conda_env) and everything else in vllm017. Read off --model before
# activating, with the base python — models.py imports nothing that needs an env.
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

# ── Build the reels FIRST ──────────────────────────────────────────────────
# Not for speed — for correctness. The serve plan measures the built reels to
# size the pixel ceiling, and vLLM turns that ceiling into its vision-tower
# profile (budget = longest_edge / 1024). With no reels to measure the arm falls
# back to its theoretical worst case, which asked for a 596,160-token profile and
# died with a 10.23 GiB CUDA OOM before the server finished starting.
# Reels are cached on scratch, so this is instant on every run after the first.
echo "Building reels ..."
python -m lfvqa.baselines.filmqa.run --prebuild-reels "$@"

# ── The arm decides the server, not the other way round ────────────────────
# `--print-serve-plan` emits the checkpoint, the window, the GPU count and the
# flags as shell assignments, all computed from the same FilmArm that computes
# the arm id. Nothing below names a model or a context length of its own.
eval "$($RUN --print-serve-plan "$@")"
export LFVQA_FILMQA_SERVE_FLAGS
echo "arm    : $LFVQA_FILMQA_ARM"
echo "model  : $LFVQA_FILMQA_MODEL  (TP $LFVQA_FILMQA_GPUS, max-model-len $LFVQA_FILMQA_MAX_LEN)"
echo "flags  : $LFVQA_FILMQA_SERVE_FLAGS"
echo "loader : $LFVQA_FILMQA_VIDEO_BACKEND"

# One flag per line, in a file. NOT a shell variable: the flags carry JSON, and
# vLLM's launcher expands $EXTRA_ARGS unquoted, so bash would brace-expand
# {"max_pixels":...,"max_frames":...} on its commas into two broken words.
FLAGS_FILE="$REPO/logs/filmqa.${SLURM_JOB_ID:-local}.flags"
$RUN --print-serve-flags "$@" > "$FLAGS_FILE"

# ── Bring the server up ────────────────────────────────────────────────────
# A distinct port per job: vLLM binds with SO_REUSEPORT, so two jobs on one node
# both "succeed" at :8000 and the kernel then splits traffic between them.
export VLLM_PORT="${VLLM_PORT:-$(bash "$REPO/slurm/serve/pick_free_port.sh" $(( 8001 + ${SLURM_JOB_ID:-0} % 1000 )))}"
export VLLM_BASE_URL="http://localhost:$VLLM_PORT/v1"
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

# 0.93, not vLLM's 0.85 default: at 262144 positions the KV cache comes out
# NEGATIVE after the weights and the video-tower profile (-0.69 GiB in job
# 119414, -2.49 GiB in 633280) and the server dies at startup, after the reels
# and the queue wait. 0.93 left 5.65 GiB (147,840 tokens) in job 196460, which
# answered 2,406 questions without an OOM. Override with GPU_MEM_UTIL=... .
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
    > "$REPO/logs/filmqa-vllm.${SLURM_JOB_ID:-local}.out" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

# ── Wait for it ────────────────────────────────────────────────────────────
# /health, not /v1/models: /health is unauthenticated and sits at the server
# root, while /v1/models is behind --api-key and 401s an unauthenticated curl
# forever, so the server would never be detected as ready.
echo "Waiting for vLLM at $VLLM_BASE_URL ..."
ready=0
for _ in $(seq 1 240); do
    if curl -sf "http://localhost:$VLLM_PORT/health" >/dev/null 2>&1; then
        echo "vLLM is up."; ready=1; break
    fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "vLLM died during startup; see logs/filmqa-vllm.${SLURM_JOB_ID:-local}.out" >&2
        exit 1
    fi
    sleep 10
done
[[ "$ready" == "1" ]] || { echo "vLLM not ready within 40 min." >&2; exit 1; }

# ── Answer ─────────────────────────────────────────────────────────────────
# LFVQA_FILMQA_SERVE_FLAGS is exported, so the run refuses to answer if the flags
# it needs are not the flags this job started the server with.
$RUN "$@"

echo
echo "Grade it with:"
echo "  lfvqa qa.claims --grade data/runs/<run-name>/$LFVQA_FILMQA_ARM/answers.jsonl"
