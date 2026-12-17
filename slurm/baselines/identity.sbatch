#!/usr/bin/env bash
#SBATCH --job-name=lfvqa-identity
#SBATCH --mem=96G
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/identity.%j.out
#
# The face spine over the corpus: detect -> track -> cluster -> name -> project.
#
#   sbatch -p <partition> --gres=gpu:1 slurm/baselines/identity.sbatch --all
#   sbatch -p <partition> --gres=gpu:1 slurm/baselines/identity.sbatch --films challengers-2024
#   sbatch slurm/baselines/identity.sbatch --all           # CPU: works, ~45min/film
#
# `-p <partition>` matters: without it Slurm uses default_partition, which is the
# whole cluster's shared queue and pends on Priority indefinitely. <partition> is
# this project's own node and its eight A100s are usually idle.
#
# Only the detect stage is expensive, and it is the one stage a GPU changes: a
# RetinaFace detection plus an ArcFace embedding is ~190ms on one CPU core and
# a small fraction of that on an A100, against ~24,000 sampled frames per film.
# Everything downstream is numpy over cached embeddings and takes seconds, which
# is why re-tuning a clustering threshold does NOT need this job — run
# `lfvqa identity --film <slug> --no-detect` on any node instead.
#
# A GPU is optional, not required. `identity.engine` picks CUDA only when a CUDA
# runtime is really loadable and falls back to the CPU otherwise, so this same
# script is correct on a node without a card — it is simply slower. That is
# deliberate: the corpus must never be un-buildable because the queue is full.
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

# One onnxruntime wheel, not two. `onnxruntime` and `onnxruntime-gpu` install the
# same `onnxruntime` module, so having both is a coin flip over which files win;
# the GPU wheel also serves CPUExecutionProvider, so it is the strictly more
# capable single choice and the CPU-only nodes lose nothing.
#
# PINNED, and the pin is the whole point. PyPI's `onnxruntime-gpu` is built
# against CUDA 13 from 1.23 onwards, and this env is torch 2.10+cu128 — CUDA
# 12.8, cuDNN 9. The unpinned wheel installs a provider that cannot load
# `libcublasLt.so.13`, and onnxruntime does not fail on that: it logs and runs
# every frame on the CPU. A GPU job silently running on the CPU is worse than no
# GPU job, because it looks like the GPU was slow. This exact thing happened on
# job 703300.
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
# the first lines of the log instead of being inferred from the runtime.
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

# `--concurrency` is left unset on purpose: identity.engine sizes the pool from
# sched_getaffinity, which under Slurm is this job's allocation and not the
# machine's 128 cores. Sizing it from cpu_count is how a node ends up with a load
# average six times what it was given.
if [ "${#FILMS[@]}" -gt 0 ]; then
  rc=0
  for film in "${FILMS[@]}"; do
    echo "===== $film ====="
    python -m lfvqa.identity.run --film "$film" --report "${ARGS[@]}" || rc=1
  done
  exit "$rc"
fi

python -m lfvqa.identity.run --report "${ARGS[@]}"
