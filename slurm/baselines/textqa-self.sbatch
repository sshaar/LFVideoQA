#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-textqa-self
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH --nodes=1
#SBATCH --mem=120G
#SBATCH --cpus-per-task=16
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --output=logs/textqa-self.%j.out
#
# The self-answered baseline: ONE model serves as both captioner and answerer,
# and answers every question of the corpus from each of its five transcripts.
#
#   MODEL=keye-vl-1.5-8b sbatch slurm/baselines/textqa-self.sbatch
#   slurm/generated/textqa-self-2026-09-09/submit.sh      # all five models
#
# One job per model: the server is loaded once and the five sources run
# through it in order —
#
#   vlm:none         the model's own captions, no identity        (movie-transcript)
#   vlm:faces        its captions with the face-spine identities  (movie-transcript+face)
#   srt              the film's subtitles, no vision at all
#   script           the screenplay itself — the ceiling
#   script-summary   the screenplay at one paragraph per scene
#
# The answerer is NEVER a different model from the captioner. That is the
# design of this sweep, not a shortcut: each arm measures what one model can do
# end to end, so a captioner is compared only against its own reading.
#
# ── the two things this job must get right ───────────────────────────────────
# 1. Serve length. The answer stage plans full-context vs map-reduce against
#    models.context_window(model) and REJECTS nothing itself — a request over
#    the served window is a 400 per question, and an arm short by a film looks
#    on disk exactly like an interrupted lane. So the server here is brought up
#    at context_window(), not the 32768 the caption lanes used. Serving lower
#    (MAX_LEN=...) is allowed and passes --max-context so the plan follows.
# 2. Questions. `data/qa/answers/answers.jsonl` is the 34-film v1 file and is
#    what textqa.run reads by default. The converged dataset is
#    data/qa/claims/dataset.jsonl (tools/converge_dataset.py) — 94 films, of
#    which the 55 with video are this sweep. Both are passed explicitly.
#
# Preemption-safe: every call is content-cached under the arm's cache_tag, so a
# requeued job replays what it already answered and pays only for calls that
# were in flight. Results land in data/runs/$RUN_NAME/<arm>/answers.jsonl;
# grade with `lfvqa qa.claims --grade <that file>`.
set -uo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"

MODEL_KEY="${MODEL:?set MODEL to a registry key, e.g. keye-vl-1.5-8b}"

# Resolved BEFORE activating anything: a pure-python registry lookup with no
# vLLM import, so whatever python the batch shell starts with can answer it.
# Gemma 4 lives in vllm019; everything else in vllm017 (ModelSpec.conda_env).
ENV_NAME="$(PYTHONPATH="$REPO/src" python -c "
from lfvqa.baselines import models
print(models.serving_env('$MODEL_KEY'))" 2>/dev/null)"
[ -n "$ENV_NAME" ] || ENV_NAME=vllm017
lfvqa_activate "$ENV_NAME"
lfvqa_banner

# ~/.local precedes every env on sys.path; a batch job depends only on its env.
export PYTHONNOUSERSITE=1

read -r HF_ID TP_DEFAULT CTX <<<"$(python -c "
from lfvqa.baselines import models
s = models.resolve('$MODEL_KEY')
print(s.hf_id, s.min_gpus, models.context_window('$MODEL_KEY'))")"
SERVE_EXTRA="$(python -c "
from lfvqa.baselines import models
print(' '.join(models.resolve('$MODEL_KEY').serve_extra))")"

TP="${TP:-$TP_DEFAULT}"
MAX_LEN="${MAX_LEN:-$CTX}"
# Serving below the planner's window: tell the planner, or every over-long
# transcript is sent whole and 400s. RESERVE_TOKENS (8000) is the planner's own
# headroom for the prompt and the answer.
# MAX_CONTEXT overrides the planner budget outright, independently of MAX_LEN.
# Needed because the 8000-token reserve is a FIXED margin and the planner counts
# with tiktoken, not the served model's tokenizer. Those disagree by up to 32% on
# subtitle transcripts (timecodes): gemma4 estimated oppenheimer's srt at 49,902
# and really wanted 64,413, so a "full" plan 400'd on all 160 questions. The
# chunker also fills chunk 1 TO the budget rather than splitting evenly, so the
# first chunk carries the whole error. Set MAX_CONTEXT to budget x worst ratio
# below the served window when a source is timecode-dense.
MAX_CONTEXT_ARG=""
if [ -n "${MAX_CONTEXT:-}" ]; then
  MAX_CONTEXT_ARG="--max-context $MAX_CONTEXT"
elif [ "$MAX_LEN" -lt "$CTX" ]; then
  MAX_CONTEXT_ARG="--max-context $(( MAX_LEN - 8000 ))"
fi

SOURCES="${SOURCES:-vlm:none vlm:faces srt script script-summary}"
RUN_NAME="${RUN_NAME:-textqa-self}"
CONCURRENCY="${CONCURRENCY:-12}"
FILMS_FILE="${FILMS_FILE:-$REPO/slurm/generated/textqa-self-2026-09-09/films.txt}"
FILMS="${FILMS:-$(cat "$FILMS_FILE" 2>/dev/null)}"
[ -n "$FILMS" ] || { echo "no films: set FILMS or FILMS_FILE" >&2; exit 1; }
QUESTIONS="${QUESTIONS:-$(python -c "from lfvqa import paths; print(paths.CLAIMS_DIR / 'dataset.jsonl')")}"
[ -f "$QUESTIONS" ] || { echo "no questions at $QUESTIONS" >&2; exit 1; }

# $HOME is quota'd and a full one fails every process on the node, not just this
# job — the weights live on scratch.
export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"
mkdir -p "$HF_HOME" logs

PORT="${LFVQA_PORT:-$(( 8800 + ${SLURM_JOB_ID:-0} % 150 ))}"
SERVER_LOG="logs/textqa-self-server.${SLURM_JOB_ID:-local}.log"

# Gemma 4 declares an audio_config, so vLLM's default limit of 1 would size the
# memory profile against a dummy audio clip; and its video backend defaults to
# sending every decoded frame. Same three flags the caption lane is proven on.
MM_FLAGS=()
case "$MODEL_KEY" in
  gemma4*) MM_FLAGS=(--limit-mm-per-prompt '{"image": 24, "video": 1, "audio": 0}'
                     --media-io-kwargs '{"video": {"num_frames": 32}}') ;;
esac
# Anything else to hand the server, e.g. EXTRA_SERVE=--enable-prefix-caching:
# vLLM 0.17 turns prefix caching OFF by default for hybrid (linear-attention)
# models, and the Qwen3.5-arch checkpoints here are hybrids. Without it every
# question re-pays its whole transcript's prefill.
EXTRA_SERVE="${EXTRA_SERVE:-}"

echo "node      : $(hostname -s)"
echo "env       : $ENV_NAME"
echo "gpus      : ${CUDA_VISIBLE_DEVICES:-?}  (TP=$TP)"
echo "model     : $MODEL_KEY -> $HF_ID"
echo "serve len : $MAX_LEN  (planner window $CTX) ${MAX_CONTEXT_ARG:+ [$MAX_CONTEXT_ARG]}"
echo "extra     : ${SERVE_EXTRA:-(none)} ${MM_FLAGS[*]:-} $EXTRA_SERVE"
echo "sources   : $SOURCES"
echo "films     : $(echo $FILMS | wc -w)   questions: $QUESTIONS"
echo "run       : data/runs/$RUN_NAME   concurrency: $CONCURRENCY"
python -c "import vllm, torch; print(f'vllm {vllm.__version__} | torch {torch.__version__}')"

vllm serve "$HF_ID" --port "$PORT" --tensor-parallel-size "$TP" \
     --gpu-memory-utilization "${LFVQA_GPU_UTIL:-0.90}" --served-model-name "$HF_ID" \
     --max-model-len "$MAX_LEN" --dtype bfloat16 \
     $SERVE_EXTRA ${MM_FLAGS[@]+"${MM_FLAGS[@]}"} $EXTRA_SERVE \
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
BASE_URL="http://127.0.0.1:$PORT/v1"

rc=0
for spec in $SOURCES; do
  src="${spec%%:*}"
  ARM_ARGS=(--source "$src")
  if [ "$src" != "$spec" ]; then       # vlm:<tier> — the model's OWN captions
    ARM_ARGS+=(--identity "${spec#*:}" --caption-model "$MODEL_KEY")
  fi
  echo; echo "############ $spec  ($(date +%H:%M:%S)) ############"
  python -m lfvqa.baselines.textqa.run "${ARM_ARGS[@]}" \
      --answerer local --answer-model "$MODEL_KEY" --base-url "$BASE_URL" \
      --questions "$QUESTIONS" --run-name "$RUN_NAME" \
      --concurrency "$CONCURRENCY" $MAX_CONTEXT_ARG \
      --film $FILMS 2>&1 \
    | grep --line-buffered -aviE "CACHE (HIT|MISS)" || { rc=1; echo "!! $spec FAILED"; }
done

echo; echo "ANSWERS exited $rc"
# Report what landed against what was asked, per arm — a short file is a hole,
# and nothing downstream can tell a hole from a small sample.
python - "$RUN_NAME" "$MODEL_KEY" "$QUESTIONS" "$SOURCES" $FILMS <<'PY'
import json, sys
from lfvqa import paths
from lfvqa.baselines.arms import Arm
run, key, questions, sources, *films = sys.argv[1:]
films = set(films)
asked = sum(1 for l in open(questions) if l.strip()
            and json.loads(l).get("film_id") in films)
for spec in sources.split():
    src, _, tier = spec.partition(":")
    arm = Arm(source=src, answerer=key, captioner=key, identity=tier or "none")
    f = paths.run_dir(run) / arm.id / "answers.jsonl"
    n = sum(1 for _ in open(f)) if f.exists() else 0
    print(f"  {n:5}/{asked} answers  {arm.id}" + ("" if n >= asked else "   <- SHORT"))
PY
exit $rc
