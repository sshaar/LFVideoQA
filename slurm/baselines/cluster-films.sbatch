#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-cluster
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=logs/cluster.%j.out
#
# B2d for every film with segments: pool faces across the whole film and name the
# clusters. No VLM and no GPU, which is why it is its own job — it can run beside
# the captioner rather than behind it.
#
#   sbatch slurm/baselines/cluster-films.sbatch                 # every film with video+questions
#   sbatch slurm/baselines/cluster-films.sbatch anora-2024 ...  # named films
#
# The agent's `cluster` identity tier reads what this writes; without it
# character_presence and identify_speaker return nothing at all.
set -uo pipefail
_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner
export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"

FILMS="$*"
[ -n "$FILMS" ] && FILMS="$FILMS" || FILMS="$(python -c "
from lfvqa.baselines import sweep; print(' '.join(sweep.default_films()))")"
echo "films: $FILMS"
python -m lfvqa.cli cluster --film $FILMS --strategy uniform --concurrency 8 2>&1 \
  | grep --line-buffered -aviE "CACHE (HIT|MISS)" | tail -40
echo
echo "CLUSTER DONE"
for f in $FILMS; do
  p="data/identity/$f/identity.uniform.video.cluster.jsonl"
  echo "  $([ -f "$p" ] && wc -l < "$p" || echo '--')  $p"
done
