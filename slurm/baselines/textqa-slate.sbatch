#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-textqa-slate
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:2
#SBATCH --mem=200G
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=logs/textqa-slate.%j.out
#
# The text-transcript baseline over the WHOLE corpus, one model end to end:
# it captions every film (per identity tier) and then answers from its own
# transcript on the three fair sources.
#
#   srt        the film's subtitles. No vision — the text floor. Every film
#              with questions (34), video or not.
#   vlm        this model's segment captions. Films with video (24).
#   vlm+srt    those captions with the subtitle lines interleaved verbatim.
#
#   sbatch slurm/baselines/textqa-slate.sbatch                 # 35B-A3B, tiers none+faces
#   TIERS=faces sbatch slurm/baselines/textqa-slate.sbatch
#
# Two GPUs, never more: the 35B-A3B is ~65 GiB bf16 and needs TP=2 to leave a
# KV cache; the job-level cap on this cluster is two cards per job.
#
# --requeue is safe: captions are cached per segment and answers per question,
# so a preempted job replays what it already produced and pays only the
# ~15 min of weight loading again.
set -uo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner

# $HOME is quota'd; a bare vllm serve fills it. Weights live on scratch.
export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"
mkdir -p "$HF_HOME" logs

MODEL_KEY="${MODEL_KEY:-qwen3.6-35b-a3b}"
RUN_NAME="${RUN_NAME:-baseline-textqa}"
SOURCES="${SOURCES:-srt vlm vlm+srt}"
TIERS="${TIERS:-none faces}"          # caption identity tiers for the vlm sources

# The question set is the LIVE corpus — what the grader reads.
QUESTIONS="${QUESTIONS:-$(python -c "
from lfvqa import paths; print(paths.ANSWERS_DIR / 'answers.jsonl')")}"
[[ -f "$QUESTIONS" ]] || { echo "no question file at $QUESTIONS" >&2; exit 1; }

# vlm arms: films with BOTH questions and video, from the same function the
# sweep uses. The srt arm is NOT restricted to these — subtitles exist for every
# film with questions, and the floor should cover the whole corpus; filter to
# the 24 at grading time when comparing against a vlm arm.
VLM_FILMS="${VLM_FILMS:-$(python -c "
from lfvqa.baselines import sweep; print(' '.join(sweep.default_films()))")}"
[ -n "$VLM_FILMS" ] || { echo "no film has both questions and video" >&2; exit 1; }

read -r HF_ID MIN_GPUS MODE REG_MAXLEN SERVE_EXTRA < <(python - "$MODEL_KEY" <<'PY'
import sys
from lfvqa.baselines import models
s = models.resolve(sys.argv[1])
print(s.hf_id, s.min_gpus, "video" if s.video else "keyframes",
      s.serve_max_len or "-", " ".join(s.serve_extra) or "-")
PY
)
[ -n "${HF_ID:-}" ] || { echo "unknown model key: $MODEL_KEY" >&2; exit 1; }
[ "$SERVE_EXTRA" = "-" ] && SERVE_EXTRA=""

GPUS="$(nvidia-smi -L | wc -l)"
if [ "$GPUS" -lt "$MIN_GPUS" ]; then
  echo "FATAL: $MODEL_KEY needs >= $MIN_GPUS GPU(s), allocation has $GPUS." >&2; exit 1
fi
TP="${TP:-$GPUS}"

# Serve and PLAN against the same window (commit 3cac24f): the registry's
# serve_max_len, minus the 8000 tokens the prompt scaffolding and the answer
# take out of the same window.
MAX_LEN="${MAX_LEN:-}"
if [ -z "$MAX_LEN" ]; then
  [ "$REG_MAXLEN" != "-" ] && MAX_LEN="$REG_MAXLEN" || MAX_LEN=131072
fi
ANSWER_CTX=$(( MAX_LEN - 8000 ))

echo "model     : $MODEL_KEY  ($HF_ID)"
echo "gpus      : $GPUS visible, TP=$TP, node=$(hostname)"
echo "window    : serve $MAX_LEN, plan transcripts against $ANSWER_CTX"
echo "questions : $QUESTIONS  ($(wc -l < "$QUESTIONS") records)"
echo "run name  : $RUN_NAME"
# Only print the caption axes when a caption-bearing source is actually in the
# run. A `script`- or `srt`-only job has no captioner, no identity tier and no
# film restriction, and printing them anyway invites a later reader to believe
# captions were in the path.
if [[ " $SOURCES " == *" vlm"* ]]; then
  echo "sources   : $SOURCES    tiers: $TIERS    (strategy=uniform, mode=$MODE)"
  echo "vlm films : $(echo $VLM_FILMS | wc -w)  (srt/script arms answer every film with questions)"
else
  echo "sources   : $SOURCES    (no captions in this run — every film with questions)"
fi

PORT="${LFVQA_PORT:-$(( 8600 + SLURM_JOB_ID % 300 ))}"
BASE="http://127.0.0.1:$PORT/v1"
SERVER_LOG="logs/textqa-slate-server.${SLURM_JOB_ID:-local}.log"

# NO --language-model-only: the caption stage sends video. --limit-mm-per-prompt
# because vLLM's default is one image per prompt and it DROPS the excess
# silently. --enable-prefix-caching is load-bearing: a film's ~100 questions
# share one long transcript prefix.
# shellcheck disable=SC2086
vllm serve "$HF_ID" --port "$PORT" --tensor-parallel-size "$TP" \
     --gpu-memory-utilization "${LFVQA_GPU_UTIL:-0.90}" --served-model-name "$HF_ID" \
     --max-model-len "$MAX_LEN" \
     --limit-mm-per-prompt '{"image": 24, "video": 1}' \
     --enable-prefix-caching \
     --allowed-local-media-path "${LFVQA_DATA_ROOT:-$PWD/data}/media" \
     --download-dir "$HF_HOME/hub" \
     $SERVE_EXTRA > "$SERVER_LOG" 2>&1 &
SERVER=$!
trap 'echo "stopping vLLM ($SERVER)"; kill $SERVER 2>/dev/null || true' EXIT

echo "waiting for vLLM on :$PORT  (log: $SERVER_LOG)"
until curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "${HF_ID##*/}"; do
  kill -0 $SERVER 2>/dev/null || {
    echo "server exited during startup — last 40 lines:" >&2
    tail -40 "$SERVER_LOG" >&2; exit 1; }
  sleep 20
done
echo "server ready at $(date +%H:%M:%S)"

CCS="python -m lfvqa.cli"
quiet() { grep --line-buffered -aviE "CACHE (HIT|MISS)"; }
step()  { echo; echo "=== $* ($(date +%H:%M:%S)) ==="; }

# --- caption, per tier -------------------------------------------------------
# Cached per segment, so films already captioned at a tier cost nothing and a
# one-segment hole (marty-supreme none: 898/899) is filled for the price of one
# call. Run over every vlm film rather than deciding which need it.
if [[ " $SOURCES " == *" vlm"* ]]; then
  for tier in $TIERS; do
    step "caption --identity $tier  ($MODEL_KEY, $MODE)"
    $CCS caption --film $VLM_FILMS --strategy uniform --mode "$MODE" \
        --model "$MODEL_KEY" --identity "$tier" --base-url "$BASE" --concurrency 12 2>&1 \
        | quiet | tail -30
  done
fi

# --- answer, one arm at a time ----------------------------------------------
# Sequential: every arm shares one endpoint, so running them together only
# queues the same requests behind each other while doubling KV pressure.
answer() {  # answer <source> [tier]
  local source="$1" tier="${2:-}"
  local args=(--source "$source" --answer-model "$MODEL_KEY" --answerer local
              --base-url "$BASE" --questions "$QUESTIONS" --run-name "$RUN_NAME"
              --max-context "$ANSWER_CTX" --concurrency 8)
  case "$source" in
    vlm*) args+=(--film $VLM_FILMS --identity "$tier" --strategy uniform --mode "$MODE"
                 --caption-model "$MODEL_KEY") ;;
    *)    ;;   # srt: every film with questions — no --film, no captioner axes
  esac
  $CCS textqa.run "${args[@]}" 2>&1 | quiet | tail -8 || echo "!! arm failed: $source $tier"
}

for source in $SOURCES; do
  case "$source" in
    vlm*) for tier in $TIERS; do step "answer  $source / $tier  (self)"; answer "$source" "$tier"; done ;;
    *)    step "answer  $source  (self, no captions)"; answer "$source" ;;
  esac
done

echo; echo "================ answers written ================"
find "data/runs/$RUN_NAME" -name answers.jsonl \
     -exec sh -c 'echo "$(wc -l < "$1") $1"' _ {} \; 2>/dev/null | sort -k2
echo
echo "TEXTQA SLATE DONE  $MODEL_KEY  sources=$SOURCES tiers=$TIERS"
echo "grade an arm:  lfvqa qa.claims --grade data/runs/$RUN_NAME/<arm>/answers.jsonl"
