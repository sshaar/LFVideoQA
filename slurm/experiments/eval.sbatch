#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-eval
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/eval.%j.out
#
# Score the agent: rollouts -> LLM judge + tool-trail metrics. No GPU of its own —
# it talks to the policy and judge endpoints over HTTP.
#
#   export LFVQA_MAIN_BASE_URL=http://<policy-node>:8000/v1
#   export LFVQA_JUDGE_BASE_URL=http://<judge-node>:8856/v1
#   sbatch slurm/experiments/eval.sbatch --limit 50
# Find slurm/_lib.sh whether this was submitted from the repo root, from a
# subdirectory, or run directly. Slurm copies the batch script to a node-local
# spool dir, so $BASH_SOURCE is NOT the file you submitted — $SLURM_SUBMIT_DIR is.
_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner
exec python -m lfvqa.experiments.run_eval --config eval "$@"
