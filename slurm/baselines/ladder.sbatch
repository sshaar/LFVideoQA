#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-ladder
#SBATCH --mem=200G
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=logs/ladder.%j.out
#
# Everything one served VLM can do, in one allocation: recognise, harvest, caption
# every requested identity tier, build every transcript, and answer with itself.
#
# Submit through `lfvqa baselines submit`, which reads --gres from the registry.
# Directly:
#   sbatch --gres=gpu:1 slurm/baselines/ladder.sbatch qwen3.6-27b \
#          --tiers none roster identify identify2 dialogue speakers --rounds 2 \
#          --films blink-twice-2024 challengers-2024
#
# The header carries NO --gres on purpose: the right number is a property of the
# model, not of this script. A 38B submitted into a one-card allocation does not
# fail at submit — it waits in the queue, pulls 77GB of weights, and only then
# dies partway through loading.
#
# One model per job, rather than one job that serves several: Slurm then packs as
# many of these onto the node as its GPUs allow, and co-scheduling is the
# scheduler's problem instead of a hand-written GPU-splitting script.
set -uo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner

# == paths.HF_HOME, never $HOME: $HOME is under a per-user QUOTA rather than a
# disk limit, so it fails with EDQUOT while df still reports terabytes free — and
# it fails for every process at once, including the shell you would use to clean
# up. Sharing the canonical path also reuses whatever `lfvqa baselines.prefetch`
# already pulled.
export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"
mkdir -p "$HF_HOME"

MODEL_KEY="${1:?usage: ladder.sbatch <registry-key> [--tiers ...] [--rounds N] [--films ...]}"
shift

TIERS=()
ROUNDS=1
FILMS=()
LIMIT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --tiers)  shift; while [ $# -gt 0 ] && [[ "$1" != --* ]]; do TIERS+=("$1"); shift; done ;;
    --rounds) ROUNDS="$2"; shift 2 ;;
    --limit)  LIMIT="$2"; shift 2 ;;
    --films)  shift; while [ $# -gt 0 ] && [[ "$1" != --* ]]; do FILMS+=("$1"); shift; done ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ "${#TIERS[@]}" -gt 0 ] || TIERS=(none identify)
[ "${#FILMS[@]}" -gt 0 ] || { echo "FATAL: --films is required" >&2; exit 2; }

# --limit caps segments per film. For smoke tests only: it produces a TRUNCATED
# transcript, so an arm built with it is not comparable to a full one. The limit
# is echoed in the banner below so a log cannot hide it.
LIMIT_ARG=""
[ "$LIMIT" != "0" ] && LIMIT_ARG="--limit $LIMIT"

# Every per-model fact comes from the registry, so this script holds no model
# knowledge and adding a model stays one entry in models.py.
read -r HF_ID TP MODE MAXLEN SERVE_EXTRA < <(python - "$MODEL_KEY" <<'PY'
import sys
from lfvqa.baselines import models
s = models.resolve(sys.argv[1])
print(s.hf_id, s.min_gpus, "video" if s.video else "keyframes",
      s.serve_max_len or "-", " ".join(s.serve_extra) or "-")
PY
)
[ -n "${HF_ID:-}" ] || { echo "unknown model key: $MODEL_KEY" >&2; exit 1; }
[ "$SERVE_EXTRA" = "-" ] && SERVE_EXTRA=""
MAXLEN_ARG=""
[ "$MAXLEN" != "-" ] && MAXLEN_ARG="--max-model-len $MAXLEN"

GPUS="$(nvidia-smi -L | wc -l)"
echo "model=$MODEL_KEY hf=$HF_ID tp=$TP mode=$MODE tiers=${TIERS[*]} rounds=$ROUNDS"
echo "films=${FILMS[*]}  limit=${LIMIT} (0 = every segment)"
echo "gpus_visible=$GPUS node=$(hostname)"
if [ "$GPUS" -lt "$TP" ]; then
  echo "FATAL: $MODEL_KEY needs $TP GPU(s), allocation has $GPUS." >&2
  echo "       Submit via \`lfvqa baselines submit\`, or add --gres=gpu:$TP." >&2
  exit 1
fi

# A port derived from the job id: two ladders co-scheduled on one node would
# otherwise both bind the same one (vLLM sets SO_REUSEPORT, so both "succeed" and
# the kernel splits traffic between them — which looks like a flaky model).
#
# LFVQA_PORT overrides it, for running this script directly inside an allocation you
# already hold rather than through sbatch. Two instances in ONE job id would
# otherwise derive the SAME port and quietly share traffic; set LFVQA_PORT and
# CUDA_VISIBLE_DEVICES per instance to put one model on each card.
PORT="${LFVQA_PORT:-$(( 8600 + SLURM_JOB_ID % 300 ))}"
BASE="http://127.0.0.1:$PORT/v1"
GPU_UTIL="${LFVQA_GPU_UTIL:-0.90}"

# --limit-mm-per-prompt: the round-2 identifier sends one reference still per
# character (3 x 6 = 18) plus the clip in the same request. vLLM's default is 1
# image per prompt and it DROPS the excess silently, so the model would be shown
# one reference, decline to recognise anyone, and the whole coreference ablation
# would read as "the in-film stills did not help".
# --enable-prefix-caching is load-bearing here, not a tuning knob. The answering
# prompt is "FILM DESCRIPTION:\n<~60k-token transcript>\n\nQUESTION:\n<question>",
# so the ~100 questions of one film share an identical 60k prefix. Without caching
# each of them re-prefills it, and on a single 80GB card a 27B's weights leave
# roughly 17GB of KV — one or two 60k sequences resident at a time. That is the
# difference between this stage taking half an hour and taking a day.
vllm serve "$HF_ID" --port "$PORT" --tensor-parallel-size "$TP" \
     --gpu-memory-utilization 0.90 --served-model-name "$HF_ID" \
     --limit-mm-per-prompt '{"image": 24, "video": 1}' \
     --enable-prefix-caching \
     $MAXLEN_ARG $SERVE_EXTRA > "logs/ladder_server.$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT

# Weight load off a shared filesystem is minutes to tens of minutes. The only real
# failure is the server exiting, so watch the process rather than a clock — a
# deadline here just throws away the queue wait and the download.
until curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "${HF_ID##*/}"; do
  kill -0 $SERVER 2>/dev/null || {
    echo "server exited during startup" >&2
    tail -40 "logs/ladder_server.$SLURM_JOB_ID.log" >&2; exit 1; }
  sleep 20
done
echo "server ready at $(date +%H:%M:%S)"

CCS="python -m lfvqa.cli"
quiet() { grep --line-buffered -aviE "CACHE (HIT|MISS)"; }
step()  { echo; echo "=== $* ==="; }

needs_identify=0
for t in "${TIERS[@]}"; do
  case "$t" in identify|identify2) needs_identify=1 ;; esac
done

if [ "$needs_identify" = 1 ]; then
  step "identify round 1 (TMDB headshots)"
  $CCS identify --film "${FILMS[@]}" --strategy uniform --mode "$MODE" \
      --model "$MODEL_KEY" --base-url "$BASE" --concurrency 8 $LIMIT_ARG 2>&1 | quiet | tail -20

  # The no-faces control: how much of any gain came from the reference
  # photographs rather than from the model already knowing the film. Cheap, and
  # the identify numbers are uninterpretable without it.
  step "identify round 1 control (no reference photographs)"
  $CCS identify --film "${FILMS[@]}" --strategy uniform --mode "$MODE" \
      --model "$MODEL_KEY" --base-url "$BASE" --concurrency 8 --no-faces $LIMIT_ARG 2>&1 \
      | quiet | tail -12

  if [ "$ROUNDS" -ge 2 ]; then
    step "harvest in-film exemplar stills"
    $CCS exemplars --film "${FILMS[@]}" --strategy uniform --mode "$MODE" \
        --model "$MODEL_KEY" 2>&1 | tail -30

    step "identify round 2 (in-film stills)"
    $CCS identify --film "${FILMS[@]}" --strategy uniform --mode "$MODE" \
        --model "$MODEL_KEY" --base-url "$BASE" --concurrency 6 --round 2 $LIMIT_ARG 2>&1 \
        | quiet | tail -25
  fi
fi

for tier in "${TIERS[@]}"; do
  case "$tier" in
    identify2) [ "$ROUNDS" -ge 2 ] || { echo "skipping identify2 (--rounds 1)"; continue; } ;;
  esac
  step "caption --identity $tier"
  $CCS caption --film "${FILMS[@]}" --strategy uniform --mode "$MODE" \
      --model "$MODEL_KEY" --identity "$tier" --base-url "$BASE" --concurrency 12 $LIMIT_ARG 2>&1 \
      | quiet | tail -12
done

# Transcripts and self-answering, while the server is still up. Doing this here
# rather than in a later job means the arm is complete when the job ends: a
# captioning run whose answers were never produced is indistinguishable on disk
# from one that was never captioned.
for tier in "${TIERS[@]}"; do
  case "$tier" in
    identify2) [ "$ROUNDS" -ge 2 ] || continue ;;
  esac
  for source in vlm vlm+srt vlm+srt-speaker; do
    step "answer  $source / $tier  (self)"
    $CCS textqa.run --film "${FILMS[@]}" --source "$source" --identity "$tier" \
        --strategy uniform --mode "$MODE" \
        --caption-model "$MODEL_KEY" --answer-model "$MODEL_KEY" \
        --answerer local --base-url "$BASE" --concurrency 8 2>&1 | quiet | tail -6
  done
done

# The subtitle floor needs no captions, so any served model can produce it. Run it
# from the primary ladder only (it is identical whoever asks) — but answering it
# with THIS model is a real arm, because the reader is the axis.
for source in srt srt-speaker; do
  step "answer  $source  (self, no captions involved)"
  $CCS textqa.run --film "${FILMS[@]}" --source "$source" \
      --answer-model "$MODEL_KEY" --answerer local --base-url "$BASE" \
      --concurrency 8 2>&1 | quiet | tail -6
done

echo
echo "LADDER DONE $MODEL_KEY  tiers=${TIERS[*]}  rounds=$ROUNDS"
