#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-zeroshot
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:2
#SBATCH --mem=256G
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=logs/zeroshot-%x.%j.out
#
# The zero-shot agentic baseline at ONE granularity, over every film the tier can
# serve. Submit one job per granularity:
#
#   GRAN=gold    sbatch -J zs-gold slurm/experiments/zeroshot-gran.sbatch
#   GRAN=fast    sbatch -J zs-fast slurm/experiments/zeroshot-gran.sbatch
#   GRAN=regular sbatch -J zs-reg  slurm/experiments/zeroshot-gran.sbatch
#
# <partition> is PriorityTier=20 against gpu's 15 and default_partition's 10, and the
# cluster runs preempt/partition_prio with PreemptMode=REQUEUE — so this job
# preempts lower-tier work on the shared node and that work requeues rather than
# dying. That is the sanctioned route to the GPUs; nothing here cancels a job.
#
# ── what each granularity costs, and why the flags differ ────────────────────
#
#   gold     Every film with an alignment index. Four tools are index lookups
#            over the time-stamped screenplay and cost nothing; `vqa` reads
#            scene text through the tool model and, since 2026-09-10,
#            `browse_timeline` has the tool model summarise the window's script
#            text. Both are TEXT calls, so the server stays text-only
#            (--language-model-only), which skips the vision tower and leaves
#            the whole KV pool to the policy.
#
#   fast     Every film with captions + face spine. Precomputed lookups behind
#            every tool except `browse_timeline`, which since 2026-09-10 has the
#            tool model summarise the window's 10 s captions (a text call) —
#            so the server is text-only here too, but the tool endpoint IS
#            called.
#
#   regular  Every film with video. `browse_timeline`, `vqa` and time-keyed
#            `character_presence` cut a clip and ask the tool VLM, so the
#            server must be MULTIMODAL and must accept clips by path:
#            --allowed-local-media-path over the clip cache, because the
#            in-memory decode of a base64 clip segfaults cv2 5.0 after ~80
#            opens (1,173 of 1,228 rollouts died that way on 2026-09-01).
#            `transcribe` and `subtitle_search` read the SRT here as well — the
#            subtitle track stands in for ASR (user decision 2026-09-09).
#
# ── one server, both roles, deliberately ─────────────────────────────────────
# The policy and the tool endpoint are the same model here, so serving a second
# copy would burn two GPUs to run identical weights. One server at TP=2 is the
# default (2026-09-10): the 35B-A3B weights are ~70 GB in BF16, which leaves
# ~75 GB of KV across the pair — enough for 16 rollouts at 131k. For a full
# sweep, ask for the node's throughput explicitly:
#   TP=4 sbatch --gres=gpu:nvidia_a100-sxm4-80gb:4 --mem=512G --cpus-per-task=32 ...
# The roles stay distinct in the arm id, which
# records the tool model separately (tm-…) — so pointing the tools at a different
# model later changes the arm rather than silently reusing this one's directory.
#
# ── the Qwen rule ────────────────────────────────────────────────────────────
# Experiments run on the local Qwen stack; only S4 trace generation is hosted.
# LFVQA_TOOL_BASE_URL is pinned to this job's own server below, and `lfvqa zeroshot`
# refuses outright if a tool endpoint resolves to api.openai.com.
set -uo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner

# $HOME is quota'd and a bare `vllm serve` fills it; weights live on scratch.
export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"
mkdir -p "$HF_HOME" logs

GRAN="${GRAN:?set GRAN=gold, fast or regular}"
POLICY="${POLICY:-Qwen/Qwen3.6-35B-A3B}"
TOOL_MODEL="${TOOL_MODEL:-$POLICY}"
BUDGET="${BUDGET:-16}"
# Thinking ON by default (2026-09-09): off, a turn is the bare tool call and the
# trail records no reasoning — the first sweeps' traces were empty on 24% of
# steps for exactly that reason. THINKING=0 for the ablation; the arm id
# carries +think so the two never share a directory. The per-turn cap rises
# with it: a think block that hits the cap is never closed, and that turn then
# holds no tool call at all.
THINKING="${THINKING:-1}"
if [[ "$THINKING" == "1" ]]; then THINK_FLAG="--thinking"; TURN_TOKENS="${TURN_TOKENS:-4096}"
else THINK_FLAG=""; TURN_TOKENS="${TURN_TOKENS:-2048}"; fi
MAX_LEN="${MAX_LEN:-131072}"
TP="${TP:-2}"
CAPTIONER="${CAPTIONER:-qwen3.6-35b-a3b}"
IDENTITY="${IDENTITY:-faces}"
# Anything else for `lfvqa zeroshot`, verbatim — a smoke run is
#   EXTRA_ARGS="--film past-lives-2023 --limit 13 --out data/runs/agent-smoke/g-gold"
EXTRA_ARGS="${EXTRA_ARGS:-}"
# The claims dataset, not the retired v1 corpus: it is what every baseline is
# graded on, so it is the only file an agent number can be compared against.
QUESTIONS="${QUESTIONS:-$(python -c 'from lfvqa import paths; print(paths.CLAIMS_DIR / "dataset.jsonl")')}"
MEDIA="$(python -c 'from lfvqa import paths; print(paths.MEDIA_DIR)')"

case "$GRAN" in
  gold)    CONCURRENCY="${CONCURRENCY:-16}"; MM_FLAG="--language-model-only" ;;
  fast)    CONCURRENCY="${CONCURRENCY:-16}"; MM_FLAG="--language-model-only" ;;
  regular) CONCURRENCY="${CONCURRENCY:-8}"
           MM_FLAG="--allowed-local-media-path $MEDIA"
           # The dynamic opencv loader is the one that reads a file:// clip
           # cleanly; filmqa.sbatch runs on the same setting.
           export VLLM_VIDEO_LOADER_BACKEND="${VLLM_VIDEO_LOADER_BACKEND:-opencv_dynamic}"
           export LFVQA_VIDEO_TRANSPORT=file ;;
  *)       echo "GRAN must be gold, fast or regular (got '$GRAN')" >&2; exit 1 ;;
esac

[[ -f "$QUESTIONS" ]] || { echo "no question file at $QUESTIONS" >&2; exit 1; }

PORT="${LFVQA_PORT:-$(( 8600 + SLURM_JOB_ID % 300 ))}"
BASE="http://127.0.0.1:$PORT/v1"
SERVER_LOG="logs/zeroshot-${GRAN}-server.${SLURM_JOB_ID:-local}.log"

# Both roles point at this job's own server. Exported as well as passed, so any
# code path that reads the environment cannot fall through to a hosted default.
export LFVQA_MAIN_BASE_URL="$BASE"
export LFVQA_TOOL_BASE_URL="$BASE"
export LFVQA_TOOL_MODEL="$TOOL_MODEL"

echo "granularity : $GRAN"
echo "policy      : $POLICY   (TP=$TP on :$PORT, max-model-len $MAX_LEN)"
echo "tool model  : $TOOL_MODEL @ $BASE  ($MM_FLAG)"
echo "questions   : $QUESTIONS ($(wc -l < "$QUESTIONS") records)"
echo "budget      : $BUDGET calls/question, concurrency $CONCURRENCY, thinking=$THINKING ($TURN_TOKENS tok/turn)"
[[ -n "$EXTRA_ARGS" ]] && echo "extra args  : $EXTRA_ARGS"
echo "index spec  : captions=$CAPTIONER identity=$IDENTITY"

# --- what will actually run, before a GPU is touched ------------------------- #
python -m lfvqa.cli zeroshot --gran "$GRAN" --dry-run \
    --policy-model "$POLICY" --policy-base-url "$BASE" \
    --tool-model "$TOOL_MODEL" --tool-base-url "$BASE" \
    --caption-model "$CAPTIONER" --identity-tier "$IDENTITY" \
    --budget "$BUDGET" --questions "$QUESTIONS" --max-tokens "$TURN_TOKENS" $THINK_FLAG $EXTRA_ARGS || exit 1

# --- serve -------------------------------------------------------------------
# Two flags required and one deliberately ABSENT:
#   --tool-call-parser qwen3_xml   Qwen emits tool calls as XML; `hermes` parses
#       nothing and the raw call text lands in content, where the loop mistakes
#       it for a final answer.
#   NO --reasoning-parser          On a long trail the model does not close
#       </think>, the reasoning parser swallows the whole generation including
#       the tool call, and every turn returns empty. agent/client.py strips think
#       blocks itself, so the parser buys nothing and costs the run.
# shellcheck disable=SC2086
vllm serve "$POLICY" --port "$PORT" --tensor-parallel-size "$TP" \
     --gpu-memory-utilization "${LFVQA_GPU_UTIL:-0.90}" --served-model-name "$POLICY" \
     --max-model-len "$MAX_LEN" \
     --enable-prefix-caching \
     --enable-auto-tool-choice --tool-call-parser qwen3_xml \
     $MM_FLAG \
     --download-dir "$HF_HOME/hub" > "$SERVER_LOG" 2>&1 &
SERVER=$!
trap 'echo "stopping vLLM ($SERVER)"; kill $SERVER 2>/dev/null || true' EXIT

echo "waiting for vLLM on :$PORT  (log: $SERVER_LOG)"
until curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "${POLICY##*/}"; do
  kill -0 $SERVER 2>/dev/null || {
    echo "server exited during startup — last 40 lines:" >&2
    tail -40 "$SERVER_LOG" >&2; exit 1; }
  sleep 20
done
echo "server ready at $(date +%H:%M:%S)"

# --- run ---------------------------------------------------------------------
# Resumes by default: a question this arm already answered is not re-rolled, so a
# preempted-and-requeued job continues instead of paying for the sweep twice.
python -m lfvqa.cli zeroshot --gran "$GRAN" \
    --questions "$QUESTIONS" \
    --policy-model "$POLICY" --policy-base-url "$BASE" \
    --tool-model "$TOOL_MODEL" --tool-base-url "$BASE" \
    --caption-model "$CAPTIONER" --caption-identity none --identity-tier "$IDENTITY" \
    --budget "$BUDGET" --concurrency "$CONCURRENCY" --max-tokens "$TURN_TOKENS" $THINK_FLAG $EXTRA_ARGS 2>&1 \
  | grep --line-buffered -aviE "CACHE (HIT|MISS)"
STATUS=${PIPESTATUS[0]}

echo
echo "ZEROSHOT ($GRAN) exited $STATUS"
# _lib.sh sets -e, and `find` over a directory that does not exist yet returns
# 1 — which ended job 768804 as FAILED after a clean sweep (2026-09-10).
for d in data/runs/agent-zeroshot data/runs/agent-smoke; do
  [[ -d "$d" ]] && find "$d" -name answers.jsonl \
       -exec sh -c 'echo "$(wc -l < "$1") $1"' _ {} \; 2>/dev/null
done | sort -k2 || true
echo "grade it:  lfvqa qa.claims --grade <arm>/answers.jsonl"
exit $STATUS
