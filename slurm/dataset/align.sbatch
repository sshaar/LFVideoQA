#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-align
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/align.%j.out
#
# Align subtitles to parsed screenplays and build the per-film index that every
# script-grounded tool reads. CPU only (BM25 + token alignment, no model).
#
#   sbatch slurm/dataset/align.sbatch --all
#   sbatch slurm/dataset/align.sbatch --film sinners-2025
#
# Read the alignment stats in each film's manifest before trusting its index:
# near-zero alignment means the subtitle file is not that film.
# Find slurm/_lib.sh whether this was submitted from the repo root, from a
# subdirectory, or run directly. Slurm copies the batch script to a node-local
# spool dir, so $BASH_SOURCE is NOT the file you submitted — $SLURM_SUBMIT_DIR is.
_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner
exec python -m lfvqa.dataset.align.build_index "$@"
