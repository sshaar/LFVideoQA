#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-textqa
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/textqa.%j.out
#
# Baseline stages 4-6: transcript -> answers -> rubric grades.
#
# Two experiments over the same transcripts and the same rubrics:
#   ANSWERER=openai (default)  hosted model via the Batch API — submit with
#                              `lfvqa textqa.batch create/check/download/process`
#                              first; this job then replays from cache for $0.
#   ANSWERER=local             an open-source model on a vLLM endpoint; set
#                              VLLM_BASE_URL and it calls it directly.
#
#   sbatch slurm/baselines/textqa.sbatch --film sinners-2025
#   ANSWERER=local sbatch slurm/baselines/textqa.sbatch
# Find slurm/_lib.sh whether this was submitted from the repo root, from a
# subdirectory, or run directly. Slurm copies the batch script to a node-local
# spool dir, so $BASH_SOURCE is NOT the file you submitted — $SLURM_SUBMIT_DIR is.
_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner
python -m lfvqa.baselines.textqa.run --answerer "${ANSWERER:-openai}" "$@"
exec python -m lfvqa.baselines.textqa.score --all-arms
