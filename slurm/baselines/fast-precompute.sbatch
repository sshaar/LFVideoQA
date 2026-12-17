#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-fast-precompute
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:2
#SBATCH --mem=256G
#SBATCH --cpus-per-task=16
#SBATCH --time=48:00:00
#SBATCH --output=logs/fast-precompute.%j.out
#
# Caption films for the agent's FAST granularity (captions with --identity none
# from Qwen3.6-35B-A3B). Stage 2 of the chain:
#
#   sbatch slurm/baselines/segments.sbatch --film <each>        # stage 1 (CPU)
#   sbatch --dependency=afterok:<A> slurm/baselines/fast-precompute.sbatch
#   sbatch --dependency=afterok:<A> -p <partition> --gres=gpu:1 \
#          slurm/baselines/identity.sbatch --films <each>       # stage 3, parallel
#
# ── why TWO GPUs and not one ─────────────────────────────────────────────────
# The captioner is pinned to Qwen3.6-35B-A3B because the agent's environment
# resolves captions by exact model slug
# (`captions.uniform.video.qwen3.6-35b-a3b.jsonl`); captioning some films with a
# different model would create a second, disjoint arm. 35B in bf16 is ~70GB,
# which leaves an 80GB card no room for a KV cache. So: two GPUs, one captioner,
# one arm.
#
# Identity is a separate job on purpose: it reads the SOURCE video rather than
# the captioner's clips, so it does not wait for this, and its onnxruntime would
# contend with vLLM for the same card if it ran here.
set -uo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner

export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"
mkdir -p "$HF_HOME" logs

MODEL="${MODEL:-Qwen/Qwen3.6-35B-A3B}"
TP="${TP:-2}"
PORT="${LFVQA_PORT:-$(( 8700 + SLURM_JOB_ID % 200 ))}"
BASE="http://127.0.0.1:$PORT/v1"
SERVER_LOG="logs/fast-precompute-server.${SLURM_JOB_ID:-local}.log"
FILMS="${FILMS:?set FILMS to a space-separated list of film slugs}"

echo "captioner : $MODEL (TP=$TP on :$PORT)"
echo "films     : $FILMS"

vllm serve "$MODEL" --port "$PORT" --tensor-parallel-size "$TP" \
     --gpu-memory-utilization "${LFVQA_GPU_UTIL:-0.90}" --served-model-name "$MODEL" \
     --max-model-len "${MAX_LEN:-32768}" --dtype bfloat16 \
     --download-dir "$HF_HOME/hub" > "$SERVER_LOG" 2>&1 &
SERVER=$!
trap 'echo "stopping vLLM ($SERVER)"; kill $SERVER 2>/dev/null || true' EXIT

echo "waiting for vLLM on :$PORT  (log: $SERVER_LOG)"
until curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "${MODEL##*/}"; do
  kill -0 $SERVER 2>/dev/null || {
    echo "server exited during startup — last 40 lines:" >&2
    tail -40 "$SERVER_LOG" >&2; exit 1; }
  sleep 20
done
echo "server ready at $(date +%H:%M:%S)"

export VLLM_BASE_URL="$BASE"

# One film at a time, and a failure does not take the batch down: each film's
# captions are an independent artifact, and one film with a bad container
# should not cost the others.
rc=0
for film in $FILMS; do
  echo; echo "=== captioning $film  ($(date +%H:%M:%S)) ==="
  python -m lfvqa.baselines.captions.caption \
      --film "$film" --model "$MODEL" --identity none \
      --strategy uniform --mode video 2>&1 \
    | grep --line-buffered -aviE "CACHE (HIT|MISS)" || { rc=1; echo "!! $film FAILED"; }
done

echo
echo "FAST PRECOMPUTE (captions) exited $rc"
for film in $FILMS; do
  f="data/captions/$film/captions.uniform.video.qwen3.6-35b-a3b.jsonl"
  [ -f "$f" ] && echo "  $(wc -l < "$f") captions  $film" || echo "  MISSING     $film"
done
exit $rc
