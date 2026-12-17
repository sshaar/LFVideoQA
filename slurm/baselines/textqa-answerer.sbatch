#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-textqa-answerer
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:2
#SBATCH --nodes=1
#SBATCH --mem=200G
#SBATCH --cpus-per-task=16
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --output=logs/textqa-answerer.%j.out
#
# The FIXED-ANSWERER baseline: one model reads every VLM's transcript.
#
#   ANSWERER=qwen3.6-35b-a3b sbatch slurm/baselines/textqa-answerer.sbatch
#
# This is the other half of textqa-self.sbatch, and it exists because that one
# confounds two things on purpose. There, captioner and answerer are the same
# model, so an arm's score is "how well did this model describe the film" times
# "how well does this model read a description", and a weak arm cannot be
# attributed to either. Holding the reader fixed across all 15 VLM transcripts
# separates them: whatever moves between arms is the DESCRIPTION, because the
# reader is the same weights answering the same questions every time.
#
# The 15 arms are 5 captioners x 3 transcript shapes:
#
#   vlm:none        the captions alone, no identity
#   vlm:faces       the captions with the face-spine identities
#   vlm+srt:faces   those captions with the subtitle lines interleaved verbatim
#
# Three of the 15 (captioner == answerer) are already in data/runs/textqa-self.
# They are re-run here anyway and cost nothing: Arm.cache_tag() is
# `<answerer>:<transcript_id>`, identical for both runs, so they replay from
# cache into this run's directory and make it self-contained.
#
# ── why qwen3.6-35b-a3b is the reader that makes this work ───────────────────
# It is the only checkpoint in the slate that serves at 262,144 and therefore
# reads nearly every transcript in ONE call. That matters more than its quality
# here: the captioners disagree about transcript LENGTH by a factor of four
# (measured, 2026-09-10 — median tiktoken tokens for vlm:faces: qwen3.6-35b-a3b
# 36k, gemma4-26b 47k, qwen3.8-27b 64k, internvl3.5-8b 74k, keye-vl-1.5-8b
# 170k), so a shorter-window reader would map-reduce the verbose captioners and
# answer the terse ones whole. The chunking would then track the captioner, and
# "which description is better" would be unanswerable all over again. At 240k
# only 13 of the 825 film x arm transcripts chunk, all of them Keye's, and each
# one says so in its answer record's `context_strategy`.
#
# ── the two numbers that are not guesses ─────────────────────────────────────
# MAX_CONTEXT=240000. The planner counts with tiktoken; the server bills with
# Qwen's tokenizer, and on these timecode-dense transcripts the two disagree by
# 1.04x-1.14x (measured across all five captioners, 2026-09-10 — the ratio is
# worst on the SHORT transcripts, where timecodes are a larger share). The
# chunker fills chunk 1 to the budget rather than splitting evenly, so the whole
# error lands in the first chunk. 240,000 x 1.05 (the ratio in the size class
# that actually approaches the budget) leaves ~10k of headroom under 262,144.
# Getting this wrong is not a slow run, it is a 400 on every question of the
# film — a hole indistinguishable on disk from an interrupted lane.
#
# --enable-prefix-caching. vLLM 0.17 turns prefix caching OFF by default for
# hybrid (linear-attention) models, and every Qwen3.5-arch checkpoint here is
# one. The answer prompt is `FILM DESCRIPTION:\n<transcript>\n\nQUESTION:\n<q>`
# — transcript first, question last — so all ~72 questions of a film share a
# 36k-190k token prefix. With the flag the film is prefilled once; without it
# every question re-pays it, which is the difference between 198 completions per
# 4 minutes and 4 per 3 (2026-09-09).
#
# Preemption-safe: every call is content-cached under the arm's cache_tag, so a
# requeued job replays what it already answered and pays only for calls that
# were in flight.
set -uo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"

ANSWERER="${ANSWERER:?set ANSWERER to a registry key, e.g. qwen3.6-35b-a3b}"

# Resolved BEFORE activating anything: a pure-python registry lookup with no
# vLLM import, so whatever python the batch shell starts with can answer it.
ENV_NAME="$(PYTHONPATH="$REPO/src" python -c "
from lfvqa.baselines import models
print(models.serving_env('$ANSWERER'))" 2>/dev/null)"
[ -n "$ENV_NAME" ] || ENV_NAME=vllm017
lfvqa_activate "$ENV_NAME"
lfvqa_banner

# ~/.local precedes every env on sys.path; a batch job depends only on its env.
export PYTHONNOUSERSITE=1

read -r HF_ID TP_DEFAULT CTX <<<"$(python -c "
from lfvqa.baselines import models
s = models.resolve('$ANSWERER')
print(s.hf_id, s.min_gpus, models.context_window('$ANSWERER'))")"
SERVE_EXTRA="$(python -c "
from lfvqa.baselines import models
print(' '.join(models.resolve('$ANSWERER').serve_extra))")"

TP="${TP:-$TP_DEFAULT}"
MAX_LEN="${MAX_LEN:-$CTX}"
MAX_CONTEXT="${MAX_CONTEXT:-240000}"
[ "$MAX_CONTEXT" -lt "$MAX_LEN" ] || MAX_CONTEXT=$(( MAX_LEN - 8000 ))

#: `<source>:<identity>:<captioner>` per arm. The default is the 15 that carry a
#: VLM; the eight that do not (srt, script, script-summary) have no captioner to
#: attribute anything to and are already run once per reader by textqa-self.
CAPTIONERS="${CAPTIONERS:-qwen3.6-35b-a3b qwen3.8-27b gemma4-26b-a4b internvl3.5-8b keye-vl-1.5-8b}"
SHAPES="${SHAPES:-vlm:none vlm:faces vlm+srt:faces}"
ARMS="${ARMS:-}"
if [ -z "$ARMS" ]; then
  for cap in $CAPTIONERS; do for sh in $SHAPES; do ARMS="$ARMS $sh:$cap"; done; done
fi

RUN_NAME="${RUN_NAME:-textqa-answerer}"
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

# ── the port ─────────────────────────────────────────────────────────────────
# NOT `8800 + JOB_ID % 150`. Two jobs whose ids are 150 apart get the same port,
# and the readiness check below — which greps the served model name — then finds
# the OTHER job's server, healthy and serving the same checkpoint, and answers
# every question against it. Nothing on disk records that it happened. So: take
# a port only if nothing is listening on it, and say which one it was.
port_free() { ! timeout 1 bash -c "</dev/tcp/127.0.0.1/$1" 2>/dev/null; }
if [ -n "${LFVQA_PORT:-}" ]; then
  port_free "$LFVQA_PORT" || { echo "port $LFVQA_PORT is already in use" >&2; exit 1; }
  PORT="$LFVQA_PORT"
else
  PORT=""
  for p in $(seq 8800 8950); do port_free "$p" && { PORT="$p"; break; }; done
  [ -n "$PORT" ] || { echo "no free port in 8800-8950" >&2; exit 1; }
fi
SERVER_LOG="logs/textqa-answerer-server.${SLURM_JOB_ID:-local}.log"

# See the header. Auto-applied rather than left to the caller because forgetting
# it does not fail, it just runs ~50x slower.
EXTRA_SERVE="${EXTRA_SERVE-}"
case "$ANSWERER" in
  qwen3.5-*|qwen3.6-*|qwen3.8-*) EXTRA_SERVE="$EXTRA_SERVE --enable-prefix-caching" ;;
esac

echo "node      : $(hostname -s)"
echo "env       : $ENV_NAME"
echo "gpus      : ${CUDA_VISIBLE_DEVICES:-?}  (TP=$TP)"
echo "answerer  : $ANSWERER -> $HF_ID   (fixed for every arm)"
echo "serve len : $MAX_LEN  (planner budget $MAX_CONTEXT)"
echo "extra     : ${SERVE_EXTRA:-(none)} $EXTRA_SERVE"
echo "port      : $PORT"
echo "arms      : $(echo $ARMS | wc -w)"
for a in $ARMS; do echo "            $a"; done
echo "films     : $(echo $FILMS | wc -w)   questions: $QUESTIONS"
echo "run       : data/runs/$RUN_NAME   concurrency: $CONCURRENCY"
python -c "import vllm, torch; print(f'vllm {vllm.__version__} | torch {torch.__version__}')"

vllm serve "$HF_ID" --port "$PORT" --tensor-parallel-size "$TP" \
     --gpu-memory-utilization "${LFVQA_GPU_UTIL:-0.90}" --served-model-name "$HF_ID" \
     --max-model-len "$MAX_LEN" --dtype bfloat16 \
     $SERVE_EXTRA $EXTRA_SERVE \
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
for spec in $ARMS; do
  src="${spec%%:*}"; rest="${spec#*:}"
  tier="${rest%%:*}"; cap="${rest#*:}"
  echo; echo "############ $spec  ($(date +%H:%M:%S)) ############"
  python -m lfvqa.baselines.textqa.run \
      --source "$src" --identity "$tier" --caption-model "$cap" \
      --answerer local --answer-model "$ANSWERER" --base-url "$BASE_URL" \
      --questions "$QUESTIONS" --run-name "$RUN_NAME" \
      --concurrency "$CONCURRENCY" --max-context "$MAX_CONTEXT" \
      --film $FILMS 2>&1 \
    | grep --line-buffered -aviE "CACHE (HIT|MISS)" || { rc=1; echo "!! $spec FAILED"; }
done

echo; echo "ANSWERS exited $rc"
# Report what landed against what was asked, per arm — a short file is a hole,
# and nothing downstream can tell a hole from a small sample.
python - "$RUN_NAME" "$ANSWERER" "$QUESTIONS" "$ARMS" $FILMS <<'PY'
import json, sys
from lfvqa import paths
from lfvqa.baselines.arms import Arm
run, answerer, questions, arms, *films = sys.argv[1:]
films = set(films)
asked = sum(1 for l in open(questions) if l.strip()
            and json.loads(l).get("film_id") in films)
for spec in arms.split():
    src, tier, cap = spec.split(":")
    arm = Arm(source=src, answerer=answerer, captioner=cap, identity=tier)
    f = paths.run_dir(run) / arm.id / "answers.jsonl"
    n = sum(1 for _ in open(f)) if f.exists() else 0
    chunked = 0
    if f.exists():
        chunked = sum(1 for l in open(f)
                      if (json.loads(l).get("context_strategy") or "").startswith("chunked"))
    print(f"  {n:5}/{asked} answers  {arm.id}"
          + (f"   [{chunked} chunked]" if chunked else "")
          + ("" if n >= asked else "   <- SHORT"))
PY
exit $rc
