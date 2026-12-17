#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-judge-score
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/judge_score.%j.out
#
# Serve the judge, calibrate the rubrics, and score every baseline arm — all in
# one batch job.
#
#   sbatch slurm/baselines/judge-and-score.sbatch
#   sbatch slurm/baselines/judge-and-score.sbatch --film blink-twice-2024
#
# This is a BATCH job rather than something run from an interactive shell on
# purpose. An interactive allocation is torn down and recreated whenever the
# client reconnects, which kills every process inside it — including a vLLM
# server 15 minutes into loading 27B weights, which is exactly long enough to
# lose the work every time. A batch job outlives the session that submitted it.
set -uo pipefail

source ${CONDA_EXE%/bin/conda}/etc/profile.d/conda.sh
conda activate vllm017
cd "$SLURM_SUBMIT_DIR"

# See caption-sweep.sbatch: $HOME is quota-limited and a 27B judge is ~52GB.
export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"   # == paths.HF_HOME
mkdir -p "$HF_HOME"

PORT="${LFVQA_JUDGE_PORT:-8858}"
JUDGE="${LFVQA_JUDGE_MODEL:-Qwen/Qwen3.5-27B}"
FILMS="${LFVQA_FILMS:-poker-face-101-dead-mans-hand-2023 blink-twice-2024 challengers-2024}"
CALIBRATE="${LFVQA_CALIBRATE:-blink-twice-2024 challengers-2024}"

echo "node=$(hostname)  judge=$JUDGE  port=$PORT"
mkdir -p logs

vllm serve "$JUDGE" --port "$PORT" --max-model-len 16384 \
     --gpu-memory-utilization 0.90 --served-model-name "$JUDGE" \
     --language-model-only > "logs/judge_server.$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT

# Weight load off a shared filesystem is minutes, not seconds; the only real
# failure is the server exiting, so watch for that rather than a clock.
until curl -s -m 3 -H "Authorization: Bearer EMPTY" \
        "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "${JUDGE##*/}"; do
  kill -0 $SERVER 2>/dev/null || {
    echo "judge exited during startup"; tail -25 "logs/judge_server.$SLURM_JOB_ID.log"; exit 1; }
  sleep 20
done
echo "judge ready at $(date +%H:%M:%S)"

export OPENAI_BASE_URL="http://127.0.0.1:$PORT/v1" OPENAI_API_KEY=EMPTY

echo "=== calibrate ==="
# Rubric items the GOLD answer does not itself assert are mis-scoped, and they
# drag every teacher's score down equally. Stamping gold_entailed is what makes
# a baseline number mean anything — uncalibrated, gold scores ~0.4 instead of ~0.9.
for f in $CALIBRATE; do
  python -m lfvqa.cli qa.selftest --film "$f" --judge "$JUDGE" --workers 16 --apply \
      2>&1 | grep -aoE "applied:.*" | tail -1 | sed "s/^/  $f: /"
done

echo "=== gold ceiling ==="
LFVQA_CEILING_FILMS="$FILMS" python - <<'PY'
import json, os, statistics
from concurrent.futures import ThreadPoolExecutor
from lfvqa.dataset.qa.grading import grade_one
judge = os.environ.get("LFVQA_JUDGE_MODEL", "Qwen/Qwen3.5-27B")
R = [json.loads(l) for l in open("data/qa/rubrics/rubrics.jsonl") if l.strip()]
for film in os.environ["LFVQA_CEILING_FILMS"].split():
    rows = [r for r in R if r["film_id"] == film]
    if not rows:
        continue
    def go(ir):
        i, r = ir
        return grade_one({"example_id": f"ceil|{film}|{i}", "question": r["question"],
                          "teacher_answer": r["gold_answer"]}, r, judge,
                         against="answer")["net"]
    with ThreadPoolExecutor(16) as ex:
        nets = list(ex.map(go, enumerate(rows)))
    print(f"  {film:42s} n={len(nets):3d} mean={statistics.mean(nets):+.3f} "
          f"median={statistics.median(nets):+.3f}", flush=True)
PY

echo "=== score ==="
python -m lfvqa.cli textqa.score --all-arms --judge "$JUDGE" --concurrency 16 "$@" \
    2>&1 | grep -aviE "CACHE (HIT|MISS)" | tail -12

echo "=== per-film ==="
python - <<'PY'
import glob, json, statistics, collections
for path in sorted(glob.glob("data/runs/baseline-textqa/*/grades.jsonl")):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if not rows:
        continue
    print(f"  {path.split('/')[-2]}")
    by = collections.defaultdict(list)
    for g in rows:
        by[g["film_id"]].append(g["net"])
    for f, n in sorted(by.items()):
        print(f"    {f:40s} n={len(n):3d} mean={statistics.mean(n):+.3f} "
              f"median={statistics.median(n):+.3f}")
PY

echo "ALL DONE"
