#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-textqa-closedbook
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH --nodes=1
#SBATCH --mem=120G
#SBATCH --cpus-per-task=16
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --output=logs/textqa-closedbook.%j.out
#
# Closed-book baselines for ONE model. The model is served once and runs both
# arms through it, in order:
#
#   title           title + year + question; answer from what it knows of the film
#   title-summary   step 1: the model writes a plot summary from title + year alone
#                   step 2: it answers every question from that summary ONLY
#
# A third arm is opt-in (ARMS="question"): the question alone, with no title —
# the guessing floor that `title` has to be read against.
#   MODEL=qwen3.8-27b ARMS=question sbatch ... slurm/baselines/textqa-closedbook.sbatch
#
# Each model answers for itself (and summarises for itself). Neither arm reads
# video, captions, subtitles or the screenplay, so every film in the dataset is
# answered — including the ones with no video. See lfvqa.baselines.textqa.closedbook.
#
#   MODEL=qwen3.8-27b sbatch --gres=gpu:nvidia_a100-sxm4-80gb:1 \
#       slurm/baselines/textqa-closedbook.sbatch
#   (the five submit lines: (removed with the rebuttal drafts))
#
# Submit from the repo root. --gres must give the model's min_gpus (2 for
# qwen3.6-35b-a3b, 1 for the rest); TP follows the registry unless TP= is set.
#
# Answers: data/runs/$RUN_NAME/{title,title-summary}.<model>/answers.jsonl
# Summaries: data/runs/$RUN_NAME/title-summary.<model>/summaries-<ver>/<film>.{txt,json}
#   (.json records completion_tokens and a `truncated` flag: hit max_tokens)
# Grade with `lfvqa qa.claims --grade <answers.jsonl>` (OpenAI judge: needs the
# user's sign-off; this job makes NO OpenAI call).
#
# Preemption-safe: summaries and answers are content-cached under their own
# closed-book namespace, so a requeued job replays what it already did.
set -uo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
set +e          # a failed arm is reported, not fatal to the next one

MODEL_KEY="${MODEL:?set MODEL to a registry key, e.g. qwen3.8-27b}"

# Registry lookup before activating anything (gemma4 lives in vllm019).
ENV_NAME="$(PYTHONPATH="$REPO/src" python -c "
from lfvqa.baselines import models
print(models.serving_env('$MODEL_KEY'))" 2>/dev/null)"
[ -n "$ENV_NAME" ] || ENV_NAME=vllm017
lfvqa_activate "$ENV_NAME"
lfvqa_banner

# ~/.local precedes every env on sys.path; a batch job depends only on its env.
export PYTHONNOUSERSITE=1

read -r HF_ID TP_DEFAULT <<<"$(python -c "
from lfvqa.baselines import models
s = models.resolve('$MODEL_KEY')
print(s.hf_id, s.min_gpus)")"
SERVE_EXTRA="$(python -c "
from lfvqa.baselines import models
print(' '.join(models.resolve('$MODEL_KEY').serve_extra))")"
[ -n "$HF_ID" ] || { echo "unknown model $MODEL_KEY" >&2; exit 1; }

TP="${TP:-$TP_DEFAULT}"
# The longest prompt either arm sends is a ~1.5k-word summary plus a question,
# and the longest output is the summary itself (3072 tokens max). 16k is ample
# and leaves the KV pool to concurrency instead of to a window nobody uses.
MAX_LEN="${MAX_LEN:-16384}"
ARMS="${ARMS:-title title-summary}"
RUN_NAME="${RUN_NAME:-textqa-closedbook}"
CONCURRENCY="${CONCURRENCY:-32}"
QUESTIONS="${QUESTIONS:-$(python -c "from lfvqa import paths; print(paths.CLAIMS_DIR / 'dataset.jsonl')")}"
[ -f "$QUESTIONS" ] || { echo "no questions at $QUESTIONS" >&2; exit 1; }
# Every film that has a question — all 94, video or not. Derived from the
# questions file so the film list and the question set cannot disagree.
FILMS="${FILMS:-$(python -c "
import json, sys
seen = []
for l in open(sys.argv[1]):
    if l.strip():
        f = json.loads(l).get('film_id')
        if f and f not in seen: seen.append(f)
print(' '.join(sorted(seen)))" "$QUESTIONS")}"
[ -n "$FILMS" ] || { echo "no films in $QUESTIONS" >&2; exit 1; }

# $HOME is quota'd and a full one locks up the node — weights live on scratch.
export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"
mkdir -p "$HF_HOME" logs

# ── the port ─────────────────────────────────────────────────────────────────
# vLLM binds with SO_REUSEPORT, so a second server of OURS on a taken port does
# not fail — it starts, and the kernel spreads connections across both. That is
# how `8800 + JOB_ID % 150` answered one job's questions with another's model.
# Three guards:
#   1. a range (20000-31999) disjoint from every other lane's (8800-8950 and
#      the explicit 10360+ ones) and below the kernel's ephemeral range, offset
#      by the job id, stepping past anything already listening;
#   2. a served-model alias unique to this job, which the readiness check needs
#      to see — another job's server cannot answer to it;
#   3. once ready, exactly ONE listening socket on the port, or the job aborts.
port_listeners() { ss -Hltn "sport = :$1" 2>/dev/null | wc -l; }
if [ -n "${LFVQA_PORT:-}" ]; then
  PORT="$LFVQA_PORT"
  [ "$(port_listeners "$PORT")" -eq 0 ] || { echo "port $PORT already in use" >&2; exit 1; }
else
  PORT=""
  base=$(( 20000 + ${SLURM_JOB_ID:-$$} % 12000 ))
  for i in $(seq 0 199); do
    p=$(( 20000 + (base - 20000 + i) % 12000 ))
    [ "$(port_listeners "$p")" -eq 0 ] && { PORT="$p"; break; }
  done
  [ -n "$PORT" ] || { echo "no free port near $base" >&2; exit 1; }
fi
ALIAS="lfvqa-closedbook-${SLURM_JOB_ID:-local$$}"
SERVER_LOG="logs/textqa-closedbook-server.${SLURM_JOB_ID:-local}.log"

# Gemma 4 declares an audio_config, so vLLM would profile memory against a dummy
# audio clip without these; same flags every gemma lane is served with.
MM_FLAGS=()
case "$MODEL_KEY" in
  gemma4*) MM_FLAGS=(--limit-mm-per-prompt '{"image": 24, "video": 1, "audio": 0}'
                     --media-io-kwargs '{"video": {"num_frames": 32}}') ;;
esac
# Prefix caching is off by default for the hybrid Qwen3.5-arch checkpoints; the
# summary arm re-sends one summary per film for every question, so turn it on.
EXTRA_SERVE="${EXTRA_SERVE-}"
case "$MODEL_KEY" in
  qwen3.6-*|qwen3.8-*) [[ " $EXTRA_SERVE " == *" --enable-prefix-caching "* ]] \
                         || EXTRA_SERVE="$EXTRA_SERVE --enable-prefix-caching" ;;
esac

N_FILMS=$(echo $FILMS | wc -w)
echo "node      : $(hostname -s)"
echo "env       : $ENV_NAME"
echo "gpus      : ${CUDA_VISIBLE_DEVICES:-?}  (TP=$TP)"
echo "model     : $MODEL_KEY -> $HF_ID   (alias $ALIAS)"
echo "serve len : $MAX_LEN   port: $PORT"
echo "extra     : ${SERVE_EXTRA:-(none)} ${MM_FLAGS[*]:-} $EXTRA_SERVE"
echo "arms      : $ARMS"
echo "films     : $N_FILMS   questions: $QUESTIONS"
echo "run       : data/runs/$RUN_NAME   concurrency: $CONCURRENCY"
python -c "import vllm, torch; print(f'vllm {vllm.__version__} | torch {torch.__version__}')"

vllm serve "$HF_ID" --host 127.0.0.1 --port "$PORT" --tensor-parallel-size "$TP" \
     --gpu-memory-utilization "${LFVQA_GPU_UTIL:-0.90}" \
     --served-model-name "$HF_ID" "$ALIAS" \
     --max-model-len "$MAX_LEN" --dtype bfloat16 \
     $SERVE_EXTRA ${MM_FLAGS[@]+"${MM_FLAGS[@]}"} $EXTRA_SERVE \
     --download-dir "$HF_HOME/hub" > "$SERVER_LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

echo "waiting for vLLM on :$PORT  (log: $SERVER_LOG)"
until curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "$ALIAS"; do
  kill -0 $SERVER 2>/dev/null || {
    echo "server exited during startup — last 40 lines:" >&2
    tail -40 "$SERVER_LOG" >&2; exit 1; }
  sleep 20
done
n_listen="$(port_listeners "$PORT")"
if [ "$n_listen" -ne 1 ]; then
  echo "port $PORT has $n_listen listeners — another server shares it; aborting" >&2
  exit 1
fi
echo "server ready at $(date +%H:%M:%S)"
BASE_URL="http://127.0.0.1:$PORT/v1"

rc=0
for src in $ARMS; do
  echo; echo "############ $src  ($(date +%H:%M:%S)) ############"
  python -m lfvqa.baselines.textqa.run --source "$src" \
      --answerer local --answer-model "$MODEL_KEY" --base-url "$BASE_URL" \
      --questions "$QUESTIONS" --run-name "$RUN_NAME" \
      --concurrency "$CONCURRENCY" --film $FILMS 2>&1 \
    | grep --line-buffered -aviE "CACHE (HIT|MISS)"
  py=${PIPESTATUS[0]}
  [ "$py" -eq 0 ] || { rc=1; echo "!! $src FAILED (exit $py)"; }
done

echo; echo "ANSWERS exited $rc"
# What landed against what was asked, per arm — a short file is a hole.
python - "$RUN_NAME" "$MODEL_KEY" "$QUESTIONS" "$ARMS" $FILMS <<'PY'
import json, sys
from lfvqa import paths
from lfvqa.baselines.arms import Arm
from lfvqa.baselines.textqa import closedbook
run, key, questions, arms, *films = sys.argv[1:]
films = set(films)
asked = sum(1 for l in open(questions) if l.strip()
            and json.loads(l).get("film_id") in films)
for src in arms.split():
    arm = Arm(source=src, answerer=key)
    f = paths.run_dir(run) / arm.id / "answers.jsonl"
    n = sum(1 for _ in open(f)) if f.exists() else 0
    print(f"  {n:5}/{asked} answers  {arm.id}" + ("" if n >= asked else "   <- SHORT"))
    if src == "title-summary":
        d = closedbook.summary_dir(key, run)
        recs = [json.load(open(p)) for p in sorted(d.glob("*.json"))] if d.is_dir() else []
        k = sum(1 for r in recs if r.get("film_id") in films)
        print(f"  {k:5}/{len(films)} summaries {d}" + ("" if k >= len(films) else "   <- SHORT"))
        cut = [r["film_id"] for r in recs if r.get("truncated")]
        if cut:
            print(f"  {len(cut):5} summaries hit max_tokens (likely cut off): {' '.join(cut)}")
PY
exit $rc
