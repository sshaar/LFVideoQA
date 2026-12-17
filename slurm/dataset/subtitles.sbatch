#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-subtitles
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/subtitles.%j.out
#
# Download subtitles for the catalog, verifying every result against the title we
# asked for. CPU only — this is network I/O, not compute.
#
#   sbatch slurm/dataset/subtitles.sbatch
#   sbatch slurm/dataset/subtitles.sbatch --dry-run
#
# OpenSubtitles' free tier caps downloads per day; the downloader stops cleanly
# when the quota runs out, so re-submitting tomorrow resumes rather than restarts.
# Find slurm/_lib.sh whether this was submitted from the repo root, from a
# subdirectory, or run directly. Slurm copies the batch script to a node-local
# spool dir, so $BASH_SOURCE is NOT the file you submitted — $SLURM_SUBMIT_DIR is.
_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner
exec python -m lfvqa.dataset.subtitles.download "$@"
