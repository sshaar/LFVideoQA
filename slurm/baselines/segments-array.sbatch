#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-seg
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/seg.%A_%a.out
#
# Baseline stages 1-2 as a job ARRAY: one film per task, so a corpus-sized batch
# runs at a bounded width instead of as one long serial job.
#
#   FILMS_FILE=slurm/generated/preproc-2026-09-07/films.txt \
#     sbatch --array=0-30%8 slurm/baselines/segments-array.sbatch
#
# Why an array and not `--film a b c ...` in one job: the media stage is ffmpeg
# over ~700 clips a film and already uses every allocated CPU, so width has to
# come from more jobs. `%8` is the throttle — 8 tasks x 8 CPUs = 64 of the
# node's 256, which leaves room for the captioner's data loaders beside it.
#
# CPU only. `-p <partition>` is baked in because /scratch — where both the source
# video and $LFVQA_MEDIA_DIR live — is NODE-LOCAL to the compute node; this
# stage cannot run anywhere else without staging the film first.
set -uo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner

FILMS_FILE="${FILMS_FILE:?set FILMS_FILE to a file with one film slug per line}"
IDX="${SLURM_ARRAY_TASK_ID:?this script is an array job — submit it with --array}"
FILM="$(sed -n "$((IDX + 1))p" "$FILMS_FILE")"
[ -n "$FILM" ] || { echo "no film at line $((IDX + 1)) of $FILMS_FILE" >&2; exit 1; }

STRATEGY="${STRATEGY:-uniform}"
MODE="${MODE:-video}"
echo "film    : $FILM  (line $((IDX + 1)) of $FILMS_FILE)"
echo "strategy: $STRATEGY   mode: $MODE   workers: ${SLURM_CPUS_PER_TASK:-8}"

python -m lfvqa.baselines.segments.detect --film "$FILM" --strategy "$STRATEGY" || exit 1
python -m lfvqa.baselines.segments.media \
    --film "$FILM" --strategy "$STRATEGY" --mode "$MODE" \
    --workers "${SLURM_CPUS_PER_TASK:-8}"
rc=$?

# Report what landed, so a truncated timeline is visible in the log rather than
# only in a later `lfvqa baselines status`.
COUNTS="$(python -c "
import sys
from lfvqa import paths
film, strategy = sys.argv[1], sys.argv[2]
seg = paths.SEGMENTS_DIR / film / ('segments.%s.jsonl' % strategy)
media = paths.MEDIA_DIR / film / strategy
print(sum(1 for _ in seg.open()) if seg.exists() else 0,
      len(list(media.iterdir())) if media.is_dir() else 0)
" "$FILM" "$STRATEGY" 2>/dev/null || echo "? ?")"
echo "SEGMENTS $FILM: $COUNTS (segments, media files) — exit $rc"
exit "$rc"
