#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-zeroshot
#SBATCH --mem=200G
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=logs/zeroshot-policy.%j.out
#
# The zero-shot agentic arm for ANY registry policy: an untrained model driving
# the simulation environment's tools over the v2 questions, answering the same
# set the text arms answer.
#
#   sbatch --gres=gpu:nvidia_a100-sxm4-80gb:2 \
#          slurm/experiments/zeroshot-policy.sbatch qwen3.6-35b-a3b
#   sbatch --gres=gpu:nvidia_a100-sxm4-80gb:1 \
#          slurm/experiments/zeroshot-policy.sbatch qwen3.5-4b     # the shipped arm
#
# The header carries NO --gres on purpose (GPUs are requested at submit time):
# the right number of cards is a property of the model, not of this script, and a
# model submitted into too small an allocation does not fail at submit — it waits
# in the queue, loads tens of GB of weights, and only then dies. The guard below
# turns that into an immediate error instead.
#
# Every axis except the policy is pinned to the arm already on disk
# (env.uniform.video.qwen3.6-27b.id-cluster.vqa-index.qwen3.5-4b.b16), so two
# policies differ in the policy and nothing else:
#
#   --vqa index          every tool reads the offline perception index; no tool
#                        reaches a model, so the allocation serves the policy alone.
#   --caption-model      qwen3.6-27b, identity none — the index the first result
#                        was measured on.
#   --identity-tier      cluster: face clustering over the film, no VLM. NOT the
#                        broken character identifier the text arms were told to
#                        avoid (that is the captioner's `identify` tier); it is
#                        the only route character_presence and identify_speaker
#                        have to a name, and dropping it would not make the arm
#                        cleaner, it would make those two tools return nothing.
#   budget 16, thinking off — both are in the arm id, so a change to either
#                        lands in its own directory rather than mixing two runs.
#
# Known and unfixed here: poker-face has no character bank, so its identity table
# names nobody and character_presence / identify_speaker are dead on its 76
# questions. A data gap, not a flag — recorded so per-film numbers are read with
# it in mind.
set -uo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner

# Never $HOME: it is under a per-user QUOTA rather than a disk limit, so it fails
# with EDQUOT while df still reports terabytes free — and it fails for every
# process at once, including the shell you would clean up with.
export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"
mkdir -p "$HF_HOME"

MODEL_KEY="${1:?usage: zeroshot-policy.sbatch <registry-key>   (e.g. qwen3.6-35b-a3b)}"
BUDGET="${BUDGET:-16}"
# Which captions the perception index is built from. An axis of the arm id, so a
# change here lands in its own directory. Defaults to the captioner the first
# arms were measured with; set it to the policy's own key for a run where one
# model captions and then answers.
CAPTION_MODEL="${CAPTION_MODEL:-qwen3.6-27b}"
CONCURRENCY="${CONCURRENCY:-8}"
RUN_NAME="${RUN_NAME:-agent-zeroshot-v2}"

# The question set is the LIVE CORPUS, not a frozen file. `zeroshot` intersects it
# with the films that have a built index, which is the five films with video, and
# that intersection is byte-identical to the 343 every v2 arm already answered
# (326 of them still live after the retirement pass). The predecessor script
# defaulted to data/qa/v2-drafts/curated-343.jsonl, which the v1 retirement moved
# out from under it — a frozen path is exactly the thing that rots, so this reads
# the corpus the grader reads. Set QUESTIONS=<file> to override.
QUESTIONS="${QUESTIONS:-}"
Q_ARGS=()
if [ -n "$QUESTIONS" ]; then
  [[ -f "$QUESTIONS" ]] || { echo "no question file at $QUESTIONS" >&2; exit 1; }
  Q_ARGS=(--questions "$QUESTIONS")
fi

# Every per-model fact comes from the registry, so this script holds no model
# knowledge and adding a policy stays one entry in lfvqa/baselines/models.py.
#
# serve_extra is deliberately NOT read. For qwen3.6 it is `--reasoning-parser
# qwen3`, which is right for captioning and wrong here — see the serve block.
read -r HF_ID MIN_GPUS REG_MAXLEN < <(python - "$MODEL_KEY" <<'PY'
import sys
from lfvqa.baselines import models
s = models.resolve(sys.argv[1])
print(s.hf_id, s.min_gpus, s.serve_max_len or "-")
PY
)
[ -n "${HF_ID:-}" ] || { echo "unknown model key: $MODEL_KEY" >&2; exit 1; }

GPUS="$(nvidia-smi -L 2>/dev/null | wc -l)"
if [ "$GPUS" -lt "$MIN_GPUS" ]; then
  echo "FATAL: $MODEL_KEY needs >= $MIN_GPUS GPU(s), allocation has $GPUS." >&2
  echo "       Resubmit with --gres=gpu:nvidia_a100-sxm4-80gb:$MIN_GPUS." >&2
  exit 1
fi
# TP follows the ALLOCATION, not the registry: min_gpus is the floor that makes
# the weights fit, and a model handed two cards should use both.
TP="${TP:-$GPUS}"

MAX_LEN="${MAX_LEN:-}"
if [ -z "$MAX_LEN" ]; then
  [ "$REG_MAXLEN" != "-" ] && MAX_LEN="$REG_MAXLEN" || MAX_LEN=131072
fi

# --out is REQUIRED, not a convenience. The arm id is a function of the axes
# (index spec, policy, vqa mode, budget) and the question SET is not one of them,
# so left to default this run would append into whatever directory the same axes
# produced before and the arm would become a mixture of two question sets that
# provenance.json reports as one result. A named run directory keeps them apart,
# exactly as the text arms get their own --run-name.
ARM_ID="$(python - "$HF_ID" "$BUDGET" "$CAPTION_MODEL" <<'ARMID'
import sys
from lfvqa.experiments.zeroshot import Arm
from lfvqa.experiments.backends.index import IndexSpec
print(Arm(spec=IndexSpec(caption_model=sys.argv[3], caption_identity="none",
                         identity_tier="cluster"),
          policy=sys.argv[1], vqa_mode="index", budget=int(sys.argv[2])).id)
ARMID
)"
[ -n "$ARM_ID" ] || { echo "could not compute the arm id" >&2; exit 1; }
OUT="${OUT:-data/runs/$RUN_NAME/$ARM_ID}"

PORT="${LFVQA_PORT:-$(( 8600 + SLURM_JOB_ID % 300 ))}"
BASE="http://127.0.0.1:$PORT/v1"
SERVER_LOG="logs/zeroshot-policy-server.${SLURM_JOB_ID:-local}.log"

echo "policy    : $MODEL_KEY  ($HF_ID)"
echo "index     : captions from $CAPTION_MODEL, identity none, tier cluster"
echo "gpus      : $GPUS visible, TP=$TP, min_gpus=$MIN_GPUS, node=$(hostname)"
echo "window    : serve $MAX_LEN, port $PORT"
echo "questions : ${QUESTIONS:-<live corpus: data/qa/answers/answers.jsonl>}"
echo "budget    : $BUDGET tool calls/question, concurrency $CONCURRENCY"
echo "arm       : $ARM_ID"
echo "out       : $OUT"

# --- preflight ---------------------------------------------------------------
# Costs nothing and calls nothing, but it resolves the index, the films and the
# question set — every way this run can be misconfigured except the server
# itself. Worth doing BEFORE spending twenty minutes loading weights.
echo
echo "=== preflight (nothing is called) ==="
python -m lfvqa.cli zeroshot --dry-run \
    "${Q_ARGS[@]}" \
    --policy-model "$HF_ID" --policy-base-url "$BASE" \
    --vqa index \
    --caption-model "$CAPTION_MODEL" --caption-identity none --identity-tier cluster \
    --budget "$BUDGET" --out "$OUT" || {
  echo "preflight failed — nothing served, nothing spent." >&2; exit 1; }

# --- serve -------------------------------------------------------------------
# Two flags required and one deliberately ABSENT (docs/experiments-env.md):
#
#   --tool-call-parser qwen3_xml   Qwen3.5's and Qwen3.6's chat templates both
#       emit calls as XML (<tool_call><function=...><parameter=...>), so `hermes`
#       parses nothing and the raw call text lands in content, where the agent
#       loop mistakes it for a final answer.
#   NO --reasoning-parser          Worse than useless here: on a long trail the
#       model does not close </think>, so the reasoning parser claims the whole
#       generation — tool call included — and the turn returns empty content,
#       empty reasoning and no tool calls. Measured: 53 completion tokens
#       generated and all discarded, the sweep going from 15/15 answered to 0/10.
#       agent/client.py strips think blocks itself, so the parser buys nothing.
#       This is why the registry's serve_extra is not read here.
#   --language-model-only          The agent reads tool OBSERVATIONS, never
#       pixels: with --vqa index no tool sends an image to this endpoint. Dropping
#       the vision tower is free memory for a VLM policy. (The captioning jobs
#       must NOT pass it — there the server would accept every request and
#       silently ignore the video.)
#
# --enable-prefix-caching is load-bearing, not tuning: every rollout shares one
# long system prompt and tool schema, and within a rollout each turn re-sends the
# whole trail so far. Without it the environment re-prefills that on every step.
vllm serve "$HF_ID" --port "$PORT" --tensor-parallel-size "$TP" \
     --gpu-memory-utilization "${LFVQA_GPU_UTIL:-0.90}" --served-model-name "$HF_ID" \
     --max-model-len "$MAX_LEN" \
     --enable-prefix-caching \
     --enable-auto-tool-choice --tool-call-parser qwen3_xml \
     --language-model-only \
     --download-dir "$HF_HOME/hub" > "$SERVER_LOG" 2>&1 &
SERVER=$!
# Kill the server on ANY exit — including a failed sweep — or the job holds its
# cards until walltime expires for nothing.
trap 'echo "stopping vLLM ($SERVER)"; kill $SERVER 2>/dev/null || true' EXIT

# Weight load off a shared filesystem is minutes to tens of minutes. The only real
# failure is the server exiting, so watch the process rather than a clock — a
# deadline here just throws away the queue wait and the load.
echo
echo "waiting for vLLM on :$PORT  (log: $SERVER_LOG)"
until curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "${HF_ID##*/}"; do
  kill -0 $SERVER 2>/dev/null || {
    echo "server exited during startup — last 40 lines:" >&2
    tail -40 "$SERVER_LOG" >&2; exit 1; }
  sleep 20
done
echo "server ready at $(date +%H:%M:%S)"

# --- run ---------------------------------------------------------------------
# Resumes by default: a question this arm already answered is not re-rolled, so a
# requeued job continues rather than paying for the whole sweep again.
python -m lfvqa.cli zeroshot \
    "${Q_ARGS[@]}" \
    --policy-model "$HF_ID" --policy-base-url "$BASE" \
    --vqa index \
    --caption-model "$CAPTION_MODEL" --caption-identity none --identity-tier cluster \
    --budget "$BUDGET" --concurrency "$CONCURRENCY" --out "$OUT" 2>&1 \
  | grep --line-buffered -aviE "CACHE (HIT|MISS)"

echo
echo "ZEROSHOT DONE  policy=$MODEL_KEY  arm=$ARM_ID"
find "data/runs/$RUN_NAME" -name answers.jsonl \
     -exec sh -c 'echo "$(wc -l < "$1") $1"' _ {} \; 2>/dev/null | sort -k2
echo
echo "free diagnostics:  lfvqa qa.lexical --run-dir data/runs/$RUN_NAME"
echo "the metric:        lfvqa qa.claims --grade $OUT/answers.jsonl"
