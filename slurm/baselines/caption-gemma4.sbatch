#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-cap-gemma4
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH --nodes=1
#SBATCH --mem=200G
#SBATCH --cpus-per-task=16
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --output=logs/cap-gemma4.%j.out
#
# Caption a list of films with Gemma 4: one job serves the captioner on its own
# card and drives the whole list through it, tier by tier.
#
#   FILMS_FILE=slurm/generated/gemma4-2026-09-09/lane1.txt \
#     sbatch slurm/baselines/caption-gemma4.sbatch
#
# Caption with Gemma 4. Same shape as caption.sbatch, same staging story (none —
# /scratch is node-local to the compute node, so a job on that node reads the
# real data tree and the real clips directly), three differences that all follow
# from the model:
#
#   1. The conda env comes from the registry, not a literal. Gemma 4 needs
#      vllm019; vLLM 0.17.0 has no Gemma4 architecture at all and fails at
#      server startup with a message that blames the checkpoint. See
#      ModelSpec.conda_env and slurm/setup_vllm_gemma4.sh.
#   2. One GPU, not two. gemma4-26b-a4b is 51.6 GB of bf16 weights with ~40
#      KB/token of KV, so it fits ONE 80GB A100 with ~20 GB of pool left. That is
#      the whole argument for it over gemma4-31b (160 KB/token, min_gpus=2):
#      five single-card lanes instead of two TP-2 ones, at 4B active parameters.
#      TP still comes from the registry, so MODEL=gemma4-31b TP=2 also works.
#   3. Three Gemma-specific serve flags, explained at the serve call.
#
# Preemption-safe exactly as its twin is: every caption is content-cached and the
# JSONL is appended per film, so a requeued job re-reads the cache and pays only
# for the calls that were in flight.
set -uo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"

MODEL_KEY="${MODEL:-gemma4-26b-a4b}"

# Resolved BEFORE activating anything: a pure-python registry lookup with no
# vLLM import, so whatever python the batch shell starts with can answer it.
ENV_NAME="$(PYTHONPATH="$REPO/src" python -c "
from lfvqa.baselines import models
print(models.serving_env('$MODEL_KEY'))" 2>/dev/null)"
[ -n "$ENV_NAME" ] || ENV_NAME=vllm019
lfvqa_activate "$ENV_NAME"
lfvqa_banner

read -r HF_ID TP_DEFAULT MAX_LEN_DEFAULT <<<"$(python -c "
from lfvqa.baselines import models
s = models.resolve('$MODEL_KEY')
print(s.hf_id, s.min_gpus, s.serve_max_len or s.context)")"

TP="${TP:-$TP_DEFAULT}"
MAX_LEN="${MAX_LEN:-$MAX_LEN_DEFAULT}"
# Tiers run in ORDER inside one server load: `none faces` pays the model load
# once instead of twice, and `faces` needs `lfvqa identity` to have landed first.
TIERS="${TIERS:-${TIER:-none faces}}"
STRATEGY="${STRATEGY:-uniform}"
MODE="${MODE:-video}"
CONCURRENCY="${CONCURRENCY:-16}"
# Anything else for `lfvqa caption`, verbatim — e.g. CAPTION_EXTRA=--force to
# ignore the content cache for a film whose clips were rebuilt on purpose.
CAPTION_EXTRA="${CAPTION_EXTRA:-}"
FILMS="${FILMS:-$(cat "${FILMS_FILE:-/dev/null}" 2>/dev/null)}"
[ -n "$FILMS" ] || { echo "no films: set FILMS or FILMS_FILE" >&2; exit 1; }

# $HOME is quota'd and a full one fails every process on the node, not just this
# job — the weights live on scratch. Same rule as every other job here.
export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"
mkdir -p "$HF_HOME" logs

# ~/.local/lib/python3.12/site-packages precedes every env on sys.path, and pip
# therefore SKIPS installing anything it already holds. vllm019 was briefly
# missing torch's own libcusparseLt that way. A batch job depends only on its env.
export PYTHONNOUSERSITE=1

PORT="${LFVQA_PORT:-$(( 8800 + ${SLURM_JOB_ID:-0} % 150 ))}"
SERVER_LOG="logs/cap-gemma4-server.${SLURM_JOB_ID:-local}.log"

echo "node    : $(hostname -s)"
echo "env     : $ENV_NAME"
echo "gpus    : ${CUDA_VISIBLE_DEVICES:-?}  (TP=$TP)"
echo "model   : $MODEL_KEY -> $HF_ID   max-model-len: $MAX_LEN"
echo "tiers   : $TIERS   strategy: $STRATEGY   mode: $MODE   concurrency: $CONCURRENCY"
echo "films   : $(echo $FILMS | wc -w)"
python -c "import vllm, transformers, torch; print(f'vllm {vllm.__version__} | transformers {transformers.__version__} | torch {torch.__version__}')"

# The three Gemma-specific flags:
#
# --limit-mm-per-prompt: image=24 is what the identity round-2 path needs and
#   costs nothing here; video=1 is one clip per call. audio=0 is the Gemma
#   addition — all four checkpoints declare an audio_config, so vLLM's default
#   limit of 1 would size the memory profile against a dummy audio clip this
#   pipeline never sends.
# --media-io-kwargs num_frames: vLLM's video backends default to num_frames=-1,
#   meaning EVERY decoded frame is sent, while gemma4_mm profiles memory against
#   32. Our uniform clips are 10s at 2fps = 20 frames and fit under it either
#   way, but leaving it unbounded makes the memory profile a promise the input
#   can break.
# --reasoning-parser gemma4: Gemma 4 emits thinking blocks. Without the parser
#   they arrive inside message.content and every caption opens with the model's
#   deliberation. vLLM 0.19.1 has no gemma4 TOOL parser (that landed later), so
#   there is deliberately no --tool-call-parser here.
vllm serve "$HF_ID" --port "$PORT" --tensor-parallel-size "$TP" \
     --gpu-memory-utilization "${LFVQA_GPU_UTIL:-0.90}" --served-model-name "$HF_ID" \
     --max-model-len "$MAX_LEN" --dtype bfloat16 \
     --limit-mm-per-prompt '{"image": 24, "video": 1, "audio": 0}' \
     --media-io-kwargs '{"video": {"num_frames": '"${NUM_FRAMES:-32}"'}}' \
     --reasoning-parser gemma4 \
     --download-dir "$HF_HOME/hub" > "$SERVER_LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

echo "waiting for vLLM on :$PORT  (log: $SERVER_LOG)"
until curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "${HF_ID##*/}"; do
  kill -0 $SERVER 2>/dev/null || {
    echo "server exited during startup — last 40 lines:" >&2
    tail -40 "$SERVER_LOG" >&2; exit 1; }
  sleep 20
done
echo "server ready at $(date +%H:%M:%S)"
export VLLM_BASE_URL="http://127.0.0.1:$PORT/v1"

rc=0
for tier in $TIERS; do
  echo; echo "############ TIER $tier  ($(date +%H:%M:%S)) ############"
  for film in $FILMS; do
    echo; echo "=== $tier / $film  ($(date +%H:%M:%S)) ==="
    python -m lfvqa.baselines.captions.caption \
        --film "$film" --model "$HF_ID" --identity "$tier" \
        --strategy "$STRATEGY" --mode "$MODE" --concurrency "$CONCURRENCY" ${CAPTION_EXTRA:-} 2>&1 \
      | grep --line-buffered -aviE "CACHE (HIT|MISS)" || { rc=1; echo "!! $tier/$film FAILED"; }
  done
done

echo; echo "CAPTIONS ($TIERS) exited $rc"
SLUG="$(python -c "
from lfvqa.baselines import models
print(models.artifact_slug('$HF_ID'))" 2>/dev/null || echo "${HF_ID##*/}")"
CAPDIR="$(python -c "from lfvqa import paths; print(paths.CAPTIONS_DIR)")"
for tier in $TIERS; do
  SUFFIX=""; [ "$tier" != "none" ] && SUFFIX=".$tier"
  echo "-- $tier"
  for film in $FILMS; do
    f="$CAPDIR/$film/captions.$STRATEGY.$MODE.$SLUG$SUFFIX.jsonl"
    [ -f "$f" ] && echo "  $(wc -l < "$f") captions  $film" || echo "  MISSING     $film"
  done
done
exit $rc
