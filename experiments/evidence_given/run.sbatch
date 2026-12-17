#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-evgiven
#SBATCH --nodes=1
#SBATCH --mem=120G
#SBATCH --cpus-per-task=16
#SBATCH --time=48:00:00
#SBATCH --requeue
#
# Evidence-given text QA. Serves MODEL exactly as slurm/baselines/textqa-self.sbatch
# served it for the published Screenplay rows (same checkpoint, TP from the
# registry, served window = models.context_window, bf16, --reasoning-parser qwen3,
# per-model flags as below), then answers each SETTING in order.
#
#   MODEL=qwen3.6-35b-a3b SETTINGS="cited_scenes_text" SMOKE=1 LFVQA_PORT=8811 \
#     sbatch --gres=gpu:nvidia_a100-sxm4-80gb:2 --output=experiments/evidence_given/logs/%x.%j.out \
#     experiments/evidence_given/run.sbatch
set -uo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
source "$_d/slurm/_lib.sh"

MODEL_KEY="${MODEL:?set MODEL}"
SETTINGS="${SETTINGS:-cited_scenes_text verifier_view_text}"
SMOKE_ARG=""; [ "${SMOKE:-0}" = "1" ] && SMOKE_ARG="--smoke"
# Gemma 4 lives in vllm019, everything else in vllm017 (ModelSpec.conda_env), as textqa-self.sbatch.
ENV_NAME="$(PYTHONPATH="$REPO/src" python -c "
from lfvqa.baselines import models
print(models.serving_env('$MODEL_KEY'))" 2>/dev/null)"
lfvqa_activate "${ENV_NAME:-vllm017}"
export PYTHONNOUSERSITE=1
export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"

read -r HF_ID TP_DEFAULT CTX <<<"$(python -c "
from lfvqa.baselines import models
s = models.resolve('$MODEL_KEY')
print(s.hf_id, s.min_gpus, models.context_window('$MODEL_KEY'))")"
SERVE_EXTRA="$(python -c "
from lfvqa.baselines import models
print(' '.join(models.resolve('$MODEL_KEY').serve_extra))")"
TP="${TP:-$TP_DEFAULT}"
MAX_LEN="${MAX_LEN:-$CTX}"
PORT="${LFVQA_PORT:?set LFVQA_PORT (distinct per job: 8800+JOB_ID%150 can collide)}"
# Exactly the per-model serve flags of the published textqa-self run: Gemma 4 gets
# the multimodal limits textqa-self.sbatch gives it; prefix caching was passed only
# for qwen3.6/3.8 (slurm/generated/textqa-self-2026-09-09/submit.sh).
MM_FLAGS=(); PREFIX=()
case "$MODEL_KEY" in
  gemma4*) MM_FLAGS=(--limit-mm-per-prompt '{"image": 24, "video": 1, "audio": 0}'
                     --media-io-kwargs '{"video": {"num_frames": 32}}') ;;
  qwen3.6-*|qwen3.8-*) PREFIX=(--enable-prefix-caching) ;;
esac
LOGDIR="$REPO/experiments/evidence_given/logs"; mkdir -p "$LOGDIR"
SERVER_LOG="$LOGDIR/server.$MODEL_KEY.${SLURM_JOB_ID:-local}.log"

echo "node $(hostname -s) gpus ${CUDA_VISIBLE_DEVICES:-?} TP=$TP model $MODEL_KEY -> $HF_ID len $MAX_LEN port $PORT"
echo "settings: $SETTINGS ${SMOKE_ARG}"

vllm serve "$HF_ID" --port "$PORT" --tensor-parallel-size "$TP" \
     --gpu-memory-utilization "${LFVQA_GPU_UTIL:-0.90}" --served-model-name "$HF_ID" \
     --max-model-len "$MAX_LEN" --dtype bfloat16 $SERVE_EXTRA ${MM_FLAGS[@]+"${MM_FLAGS[@]}"} ${PREFIX[@]+"${PREFIX[@]}"} \
     --download-dir "$HF_HOME/hub" > "$SERVER_LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "${HF_ID##*/}"; do
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -40 "$SERVER_LOG"; exit 1; }
  sleep 20
done
echo "server ready $(date +%H:%M:%S)"

rc=0
for s in $SETTINGS; do
  echo "######## $s $(date +%H:%M:%S)"
  python "$REPO/experiments/evidence_given/answer.py" --setting "$s" --model "$MODEL_KEY" \
      --base-url "http://127.0.0.1:$PORT/v1" --concurrency "${CONCURRENCY:-32}" $SMOKE_ARG ${ANSWER_EXTRA:-} 2>&1 \
    | grep --line-buffered -aviE "CACHE (HIT|MISS)" || rc=1
done
echo "done rc=$rc $(date +%H:%M:%S)"
exit $rc
