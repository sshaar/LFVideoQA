#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-characters
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/characters.%j.out
#
# Build the TMDB character bank for every catalog entry. CPU only; needs
# TMDB_API_KEY in the repo-root .env.
#
#   sbatch slurm/dataset/characters.sbatch
# Find slurm/_lib.sh whether this was submitted from the repo root, from a
# subdirectory, or run directly. Slurm copies the batch script to a node-local
# spool dir, so $BASH_SOURCE is NOT the file you submitted — $SLURM_SUBMIT_DIR is.
_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner
exec python -m lfvqa.dataset.characters.fetch "$@"
