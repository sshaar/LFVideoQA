#!/usr/bin/env bash
# Judge answers files with the paper's judge, through the repo's batch path:
#   gpt-5.6-luna, effort medium, PJ_SYSTEM (claims.grade_answer), OpenAI Batch API.
# Already-judged answers are cache hits and are not re-sent.
#
#   experiments/evidence_given/judge.sh <batch-name> <answers.jsonl>...
#
# create -> submit -> poll every 5 min -> download -> process (results land in the
# call cache; score.py replays them). Log: <batch dir>/run.log
#
# API key: the script below reads it from ~/.openai-keys/$KEYNAME. Either put your
# key in such a file, or adapt that line to use an OPENAI_API_KEY you have already
# exported. A batch belongs to the key that created it, so check/download/process
# must use the same key.
set -uo pipefail
cd "$(dirname "$0")/../.."
NAME="$1"; shift
D=experiments/evidence_given/judge/$NAME
mkdir -p "$D"
PY=$(dirname "$(command -v python)")
KEYNAME="${KEYNAME:-personal}"
export OPENAI_API_KEY=$(cat ~/.openai-keys/$KEYNAME)
cat "$@" > "$D/answers.jsonl"
cat > "$D/KEY.txt" <<EOF
$KEYNAME   (~/.openai-keys/$KEYNAME)
A batch belongs to the key that created it: check/download/process must export this same key.
Stage: cgrade   Judge: gpt-5.6-luna   Effort: medium   Started: $(date +%F)
Inputs: $*
EOF
{
  echo "== create $(date)"
  $PY/lfvqa qa.batch --batch-dir "$D" create --stage cgrade --grade "$D/answers.jsonl" \
      --no-rate-limit --max-file-tokens 4500000 --max-calls 60000 || exit 2
  [ -s "$D/batch_ids.jsonl" ] || { echo "nothing submitted (all cached?)"; exit 0; }
  while true; do
    out=$($PY/lfvqa qa.batch --batch-dir "$D" check 2>&1); echo "$(date +%H:%M) $out" | tail -3
    echo "$out" | grep -qiE "still processing|in_progress|validating|finalizing" || break
    sleep 300
  done
  echo "== download $(date)"; $PY/lfvqa qa.batch --batch-dir "$D" download
  echo "== process $(date)";  $PY/lfvqa qa.batch --batch-dir "$D" process
  echo "== done $(date)"
} >> "$D/run.log" 2>&1
