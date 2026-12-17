#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-annotate
#SBATCH --mem=96G
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=logs/annotate.%j.out
#
# The annotated-video method's only expensive stage: draw every recognised
# character's name onto their segment's clip, one film at a time.
#
#   sbatch -p <partition> --gres=gpu:1 slurm/baselines/annotate.sbatch --all
#   sbatch -p <partition> --gres=gpu:1 slurm/baselines/annotate.sbatch --films challengers-2024
#   sbatch slurm/baselines/annotate.sbatch --all           # CPU: works, ~5h/film
#
# `-p <partition>` matters: without it Slurm uses default_partition, the whole
# cluster's shared queue, and the job pends on Priority indefinitely.
#
# This is the same engine the face spine uses and it has the same cost profile,
# only more of it. Measured on challengers seg_00300: 42.5s of the 45s is
# RetinaFace + ArcFace, against 0.6s to decode and 1.0s for shot detection. So a
# GPU is worth roughly the whole job, and the CPU path exists only so the corpus
# is never un-buildable because the queue is full.
#
# Cost per film is (segments x padded seconds x --detect-fps) detections: 790
# segments x 12s x 6fps is ~57,000 for challengers, about twice what `lfvqa
# identity` pays, because this samples a 12-second padded window per 10-second
# segment rather than the segment alone.
#
# Resumable at segment granularity: the manifest is rewritten after every clip,
# so a killed job restarts from the first clip it had not finished. Re-running
# the same command is always safe and never redraws intact work.
set -uo pipefail

_d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
[[ -f "$_d/slurm/_lib.sh" ]] || { echo "cannot locate slurm/_lib.sh from $_d" >&2; exit 1; }
source "$_d/slurm/_lib.sh"
lfvqa_activate vllm017
lfvqa_banner

# insightface downloads buffalo_l here, and onnxruntime is told nothing about
# $HOME. Both matter: $HOME is quota'd and a full one fails every process on the
# node at once, not just this job.
export INSIGHTFACE_HOME="${INSIGHTFACE_HOME:-/scratch/$USER/insightface}"
mkdir -p "$INSIGHTFACE_HOME"

# PINNED, and the pin is the whole point — the same one identity.sbatch carries,
# for the same reason and after the same lost job. PyPI's `onnxruntime-gpu` is
# built against CUDA 13 from 1.23 onwards and this env is torch 2.10+cu128. The
# unpinned wheel installs a provider that cannot load `libcublasLt.so.13`, and
# onnxruntime does not fail on that: it logs, falls back, and runs every frame on
# the CPU. A GPU job silently running on the CPU is worse than no GPU job,
# because it looks like the GPU was slow.
ORT_GPU_VERSION="${ORT_GPU_VERSION:-1.22.0}"

# onnxruntime finds CUDA through the loader, not through Python, and this env's
# CUDA libraries live inside pip packages that only torch's import hook adds to
# the search path. Putting them on LD_LIBRARY_PATH is what lets a process that
# never imports torch — this one — load them.
SITE="$(python -c 'import site; print(site.getsitepackages()[0])')"
for _lib in cublas cudnn cuda_runtime cufft curand cusolver cusparse nvjitlink; do
  [ -d "$SITE/nvidia/$_lib/lib" ] && export LD_LIBRARY_PATH="$SITE/nvidia/$_lib/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  _have="$(python -c 'import onnxruntime as o; print(o.__version__)' 2>/dev/null || echo none)"
  if [ "$_have" != "$ORT_GPU_VERSION" ] || ! pip show onnxruntime-gpu >/dev/null 2>&1; then
    echo "== installing onnxruntime-gpu==$ORT_GPU_VERSION (CUDA 12 build) =="
    pip uninstall -y onnxruntime onnxruntime-gpu >/dev/null 2>&1 || true
    pip install --no-input "onnxruntime-gpu==$ORT_GPU_VERSION" || {
      echo "WARNING: onnxruntime-gpu install failed; falling back to the CPU wheel" >&2
      pip install --no-input onnxruntime
    }
  fi
fi

# Prove the device before spending hours on it. `engine.detect` builds a real
# session and logs the provider it ACTUALLY got, so a CPU fallback shows up in
# the first lines of the log rather than being inferred from the runtime.
python - <<'PROBE'
import numpy as np, onnxruntime as ort
from lfvqa.identity import engine
print(f"onnxruntime {ort.__version__}; build offers {ort.get_available_providers()}")
engine.detect(np.zeros((640, 640, 3), dtype=np.uint8))
PROBE

ARGS=()
FILMS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --films) shift; while [ $# -gt 0 ] && [[ "$1" != --* ]]; do FILMS+=("$1"); shift; done ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

# One film per invocation, so a film that dies (an unreadable container, a
# missing bank) does not take the other nine with it — every one that already
# ran keeps its clips and its manifest.
#
# `--concurrency` is left unset on purpose: run.py sizes the detector pool from
# sched_getaffinity, which under Slurm is this job's allocation rather than the
# machine's 256 cores.
if [ "${#FILMS[@]}" -gt 0 ]; then
  rc=0
  for film in "${FILMS[@]}"; do
    echo; echo "===== $film ====="
    python -m lfvqa.baselines.annotated.run --film "$film" "${ARGS[@]}" || rc=1
    python -m lfvqa.baselines.annotated.run --film "$film" --report
  done
  exit "$rc"
fi

python -m lfvqa.baselines.annotated.run "${ARGS[@]}"
python -m lfvqa.baselines.annotated.run --report
