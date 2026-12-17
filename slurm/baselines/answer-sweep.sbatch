#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-answer-sweep
#SBATCH --mem=200G
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=logs/answer_sweep.%j.out
#
# The cross-answerer slice: hold the transcript fixed, vary the READER.
#
#   sbatch --gres=gpu:1 slurm/baselines/answer-sweep.sbatch --films <slug>...
#   READERS="qwen3.6-27b qwen3.5-27b" sbatch ... slurm/baselines/answer-sweep.sbatch --films ...
#
# The cheapest slice in the matrix and the most diagnostic one. Every transcript
# already exists, so this costs answering alone — and it separates "the
# description is poor" from "the model reading the description is poor". A
# baseline reported without it cannot tell those apart, and the two call for
# opposite next steps.
#
# One reader at a time, serving each in turn on this job's own GPU: a reader is a
# text-only call over a ~60k-token document, so a single card is plenty and the
# weights are the only reason to hold one at all.
set -uo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner

export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"   # == paths.HF_HOME
mkdir -p "$HF_HOME"

FILMS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --films) shift; while [ $# -gt 0 ] && [[ "$1" != --* ]]; do FILMS+=("$1"); shift; done ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ "${#FILMS[@]}" -gt 0 ] || { echo "FATAL: --films is required" >&2; exit 2; }

# Readers to try, strongest-first so a job that runs out of time has produced the
# numbers that matter. Text-only serving, so --language-model-only where the
# checkpoint supports it: it skips loading the vision tower, which is memory and
# minutes spent on an encoder no answering call will use.
READERS="${READERS:-qwen3.6-27b qwen3.5-27b qwen3.6-27b-fp8 qwen3.5-4b}"

CCS="python -m lfvqa.cli"
quiet() { grep --line-buffered -aviE "CACHE (HIT|MISS)"; }

# WHICH transcripts to cross with which readers.
#
# `primary` (the default) holds ONE transcript fixed and varies the reader, which is
# the shape of the question this slice actually asks: how much of the gap is the
# reader rather than the description? Crossing every transcript with every reader
# answers that same question many times over — measured at ~17h on two cards against
# ~1.5h for this, which on a machine that has already lost an allocation mid-run is
# the difference between having the answer and not.
#
# The subtitle sources are always included. They cost no GPU to build, they are the
# floor every VLM arm has to clear, and "does the reader matter more on subtitles
# than on captions" is a real comparison that falls out for free.
#
# `all` restores the full cross-product for when there is time for it.
SCOPE="${LFVQA_SWEEP_SCOPE:-primary}"
PRIMARY="${LFVQA_PRIMARY:-qwen3.6-27b}"
echo "sweep scope: $SCOPE (primary captioner: $PRIMARY)"

# Discovered rather than listed: the lanes decide what got captioned, and a
# hard-coded list here would silently skip a captioner that ran or ask for one that
# did not.
mapfile -t TRANSCRIPTS < <(SCOPE="$SCOPE" PRIMARY="$PRIMARY" python - "${FILMS[@]}" <<'PY'
import os
import sys
from lfvqa import paths
from lfvqa.baselines import models
from lfvqa.baselines.captions.identity import TIERS

films = sys.argv[1:]
scope = os.environ.get("SCOPE", "primary")
primary = models.artifact_slug(os.environ.get("PRIMARY", "qwen3.6-27b"))
seen = []
for film in films:
    d = paths.CAPTIONS_DIR / film
    if not d.is_dir():
        continue
    for f in sorted(d.glob("captions.*.jsonl")):
        # captions.<strategy>.<mode>.<model>[.<tier>].jsonl
        parts = f.name[len("captions."):-len(".jsonl")].split(".")
        if len(parts) < 3:
            continue
        strategy, mode = parts[0], parts[1]
        tier = parts[-1] if parts[-1] in TIERS else "none"
        model = ".".join(parts[2:] if tier == "none" else parts[2:-1])
        if scope == "primary":
            # One captioner, and only the tiers a model that watches the film could
            # actually have. The screenplay tiers are upper bounds, and the reader
            # axis is not asking about them.
            if model != primary or tier not in ("identify", "identify2"):
                continue
            sources = ("vlm",)
        else:
            sources = ("vlm", "vlm+srt", "vlm+srt-speaker")
        for source in sources:
            key = (source, strategy, mode, model, tier)
            if key not in seen:
                seen.append(key)
for source, strategy, mode, model, tier in seen:
    print(f"{source}|{strategy}|{mode}|{model}|{tier}")
# The subtitle sources need no captions at all, and are the floor every VLM arm
# has to clear, so they are always in the sweep.
print("srt|-|-|-|none")
print("srt-speaker|-|-|-|none")
PY
)
echo "${#TRANSCRIPTS[@]} transcript(s) to read, readers: $READERS"
printf '  %s\n' "${TRANSCRIPTS[@]}"

for reader in $READERS; do
  read -r HF_ID TP MAXLEN < <(python - "$reader" <<'PY'
import sys
from lfvqa.baselines import models
s = models.resolve(sys.argv[1])
print(s.hf_id, s.min_gpus, s.serve_max_len or "-")
PY
)
  GPUS="$(nvidia-smi -L | wc -l)"
  if [ "$GPUS" -lt "$TP" ]; then
    echo "SKIP $reader: needs $TP GPU(s), allocation has $GPUS."
    continue
  fi
  # 65536 covers the longest transcript in the corpus (~57k tokens) on the
  # single-call path. Serving less would quietly move a film to the map-reduce
  # path and change what its arm measures, which the record would report but the
  # comparison across readers would not survive.
  MAXLEN_ARG="--max-model-len ${MAXLEN}"
  [ "$MAXLEN" = "-" ] && MAXLEN_ARG="--max-model-len 65536"

  PORT=$(( 8900 + (SLURM_JOB_ID + RANDOM) % 90 ))
  BASE="http://127.0.0.1:$PORT/v1"
  echo; echo "################ reader $reader ($HF_ID, tp=$TP, port $PORT)"
  # --enable-prefix-caching: the ~100 questions of one film share an identical
  # ~60k-token transcript prefix, so it is computed once per film instead of once
  # per question. Without it this stage is KV-bound at one or two resident
  # sequences and takes a day per reader. --language-model-only skips the vision
  # tower, which no answering call touches and which is memory the KV cache needs.
  vllm serve "$HF_ID" --port "$PORT" --tensor-parallel-size "$TP" \
       --gpu-memory-utilization 0.90 --served-model-name "$HF_ID" \
       --language-model-only --enable-prefix-caching $MAXLEN_ARG \
       > "logs/answer_server.$SLURM_JOB_ID.$reader.log" 2>&1 &
  SERVER=$!
  ok=1
  until curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "${HF_ID##*/}"; do
    kill -0 $SERVER 2>/dev/null || {
      echo "server for $reader exited during startup; moving on" >&2
      tail -25 "logs/answer_server.$SLURM_JOB_ID.$reader.log" >&2; ok=0; break; }
    sleep 20
  done
  if [ "$ok" = 0 ]; then continue; fi
  echo "$reader ready at $(date +%H:%M:%S)"

  for t in "${TRANSCRIPTS[@]}"; do
    IFS='|' read -r source strategy mode model tier <<< "$t"
    if [ "$source" = "srt" ] || [ "$source" = "srt-speaker" ]; then
      $CCS textqa.run --film "${FILMS[@]}" --source "$source" \
          --answer-model "$reader" --answerer local --base-url "$BASE" \
          --concurrency 8 2>&1 | quiet | tail -3
    else
      $CCS textqa.run --film "${FILMS[@]}" --source "$source" --identity "$tier" \
          --strategy "$strategy" --mode "$mode" --caption-model "$model" \
          --answer-model "$reader" --answerer local --base-url "$BASE" \
          --concurrency 8 2>&1 | quiet | tail -3
    fi
  done

  # Free the card before the next reader loads, and WAIT for it: vLLM does not
  # release GPU memory until the process is reaped, so starting the next serve
  # immediately would OOM against weights that are on their way out.
  kill $SERVER 2>/dev/null
  wait $SERVER 2>/dev/null
  sleep 10
done

echo
echo "ANSWER SWEEP DONE"
