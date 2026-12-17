#!/usr/bin/env bash
# Shared preamble for every hand-written sbatch in this tree.
#
#   _d="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
#   while [[ "$_d" != "/" && ! -f "$_d/slurm/_lib.sh" ]]; do _d="$(dirname "$_d")"; done
#   source "$_d/slurm/_lib.sh"
#   lfvqa_activate vllm017
#
# Callers search upward from $SLURM_SUBMIT_DIR because Slurm runs a copy of the
# batch script from a spool directory, so the caller's own $BASH_SOURCE is not
# the submitted file. This file is sourced in place, so its $BASH_SOURCE is real.
#
# What it guarantees, so no individual job has to remember:
#   * $REPO points at the repo root and the job runs from there, whether it was
#     submitted from the root, from slurm/, or from anywhere else;
#   * $PYTHONPATH reaches src/, so `python -m lfvqa...` works even in an env where
#     the package was never pip-installed;
#   * logs/ exists before Slurm tries to write into it. Slurm opens the --output
#     file BEFORE the script runs, so a missing logs/ fails the job with no log
#     to explain why — the one bootstrap problem a job cannot report itself.
set -euo pipefail

# This file is slurm/_lib.sh, so the repo root is one level up.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export LFVQA_REPO_ROOT="$REPO"
cd "$REPO"
mkdir -p "$REPO/logs"

CONDA_SH="${LFVQA_CONDA_SH:-${CONDA_EXE%/bin/conda}/etc/profile.d/conda.sh}"

lfvqa_activate() {
    # A batch shell is non-interactive and has no `conda` function until this is
    # sourced; `conda activate` without it fails with "shell not initialized".
    local env_name="${1:?usage: lfvqa_activate <conda-env>}"
    # shellcheck disable=SC1090
    source "$CONDA_SH"
    conda activate "$env_name"
    echo "env: $env_name  ($(python -c 'import sys; print(sys.executable)'))"
}

lfvqa_banner() {
    echo "================================================================"
    echo "  job    : ${SLURM_JOB_NAME:-local} (${SLURM_JOB_ID:-no-slurm})"
    echo "  node   : ${SLURMD_NODENAME:-$(hostname)}"
    echo "  repo   : $REPO"
    # Mirrors the default in src/lfvqa/paths.py (<repo>/data unless
    # LFVQA_DATA_ROOT is set). Kept in sync by hand — this line only prints.
    echo "  data   : ${LFVQA_DATA_ROOT:-${LFVQA_DATA_ROOT:-data}}"
    echo "================================================================"
}
