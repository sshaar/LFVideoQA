"""Generate and submit Slurm jobs from Python.

Every corpus-scale stage in this repo works the same way: pick the films to run,
emit one sbatch script, submit it. Before this module each stage carried its own
copy of the headers, the vLLM serve-and-wait block, the year filter and the
submit call — four copies that drifted. The copies are gone; the comments that
explain *why* each line is the way it is live here once.

Generated scripts always ``cd`` to the repo root and invoke stages as
``python -m lfvqa.…``, so a job behaves identically to a command you type at the
root yourself.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from lfvqa import paths

#: The interpreter that runs stage code inside a job. ``vllm017`` is the env with
#: the openai/vllm deps (the base python lacks them); ``LFVQA_PYTHON`` overrides.
DEFAULT_PYTHON = os.environ.get(
    "LFVQA_PYTHON", f"{Path.home()}/.conda/envs/vllm017/bin/python"
)

#: Sourced before ``conda activate`` in a batch shell, which has no conda function.
DEFAULT_CONDA_SH = os.environ.get(
    "LFVQA_CONDA_SH", "${CONDA_EXE%/bin/conda}/etc/profile.d/conda.sh"
)

_YEAR_RE = re.compile(r"(\d{4})")


# ---------------------------------------------------------------------------
# Corpus selection helpers (film slugs carry their release year)
# ---------------------------------------------------------------------------

def release_year(film_id: str) -> int | None:
    """Release year = the last 4-digit group in a film slug, or None.

    ``mare-of-easttown-101-miss-lady-hawk-herself-2021`` -> 2021. Taking the
    *last* group matters: episode slugs contain a season/episode number that a
    first-match rule would read as a year.
    """
    matches = _YEAR_RE.findall(film_id)
    return int(matches[-1]) if matches else None


def parse_year_filter(specs: list[str]) -> set[int]:
    """Expand ``--year`` specs into a set of years.

    Each spec (or comma-separated item within one) is a single year ``2025`` or
    an inclusive range ``1990-2000``, so ``--year 1957 1990-1995 2025`` selects
    1957, 1990..1995 and 2025.
    """
    years: set[int] = set()
    for spec in specs:
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo_s, hi_s = part.split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
                if lo > hi:
                    lo, hi = hi, lo
                years.update(range(lo, hi + 1))
            else:
                years.add(int(part))
    return years


def year_sort_key(film_id: str, order: str):
    """Sort key putting films in release order; year-less slugs always sort last."""
    year = release_year(film_id)
    if year is None:
        return (1, 0, film_id)
    return (0, -year if order == "desc" else year, film_id)


# ---------------------------------------------------------------------------
# Argparse groups
# ---------------------------------------------------------------------------

def add_slurm_args(p: argparse.ArgumentParser, *, job_name: str,
                   time: str = "48:00:00", mem: str = "64G", cpus: int = 8,
                   gres: str = "gpu:1") -> None:
    """Slurm resource flags. Defaults mirror the usual interactive allocation."""
    g = p.add_argument_group("slurm")
    g.add_argument("--job-name", default=job_name)
    g.add_argument("--time", default=time)
    g.add_argument("--mem", default=mem)
    g.add_argument("--cpus", type=int, default=cpus)
    g.add_argument("--partition", default=os.environ.get("LFVQA_PARTITION", "gpu"))
    g.add_argument("--account", default=None)
    g.add_argument("--gres", default=gres,
                   help="GPU request, e.g. gpu:1 (needed for a local vLLM server). "
                        "Pass --gres '' for a CPU-only run.")
    g.add_argument("--logs-dir", default=str(paths.LOGS_DIR))
    g.add_argument("--python", default=DEFAULT_PYTHON,
                   help="Interpreter that runs the stage code inside the job.")
    g.add_argument("--out", default=None,
                   help="Path for the generated sbatch (default: slurm/generated/<job-name>.sbatch).")
    g.add_argument("--no-submit", action="store_true",
                   help="Write the sbatch but do not run `sbatch` on it.")


def add_vllm_args(p: argparse.ArgumentParser, *, model: str = "Qwen/Qwen3.5-27B") -> None:
    """Flags for serving a vLLM model inside the job (``--serve``)."""
    g = p.add_argument_group("vllm serve-in-job")
    g.add_argument("--serve", action="store_true",
                   help="Start a local vLLM server inside the job (qwen backend).")
    g.add_argument("--vllm-model", default=model,
                   help="Weights to serve. Forced onto every stage that runs, "
                        "since one server hosts one model.")
    g.add_argument("--vllm-served-name", default=None,
                   help="Advertise this model id instead of --vllm-model. Lets a "
                        "quantized checkpoint reuse the original model's cache "
                        "namespace and output tree.")
    g.add_argument("--vllm-env", default="vllm017", help="Conda env that has vllm.")
    g.add_argument("--vllm-api-key", default="EMPTY",
                   help="Bearer token shared by the server (--api-key) and every "
                        "client (VLLM_API_KEY). Threading both off one value is "
                        "what stops a key mismatch from 401-ing the whole job.")
    g.add_argument("--vllm-gpus", type=int, default=1, help="GPUs for the served model.")
    g.add_argument("--conda-sh", default=DEFAULT_CONDA_SH,
                   help="conda.sh to source before `conda activate`.")


# ---------------------------------------------------------------------------
# Script generation
# ---------------------------------------------------------------------------

def sbatch_headers(args, *, extra: list[str] | None = None) -> str:
    """``#SBATCH`` block. ``--chdir`` pins the job to the repo root.

    Pinning matters: stage code resolves data through ``lfvqa.paths`` relative to the
    repo, and logs are written relative to the job's cwd. Without ``--chdir`` both
    depend on where ``sbatch`` happened to be invoked from.
    """
    lines = [
        f"job-name={args.job_name}",
        f"chdir={paths.REPO_ROOT}",
        f"output={args.logs_dir}/{args.job_name}.%j.out",
        f"time={args.time}",
        f"mem={args.mem}",
        f"cpus-per-task={args.cpus}",
    ]
    if getattr(args, "partition", None):
        lines.append(f"partition={args.partition}")
    if getattr(args, "account", None):
        lines.append(f"account={args.account}")
    if getattr(args, "gres", None):
        lines.append(f"gres={args.gres}")
    lines += extra or []
    return "\n".join(f"#SBATCH --{line}" for line in lines)


def vllm_serve_block(args, *, language_model_only: bool = True,
                     max_model_len: int | None = None) -> str:
    """Bash that brings a local vLLM server up, waits for it, and tears it down.

    ``language_model_only=False`` keeps the vision encoder loaded — needed only by
    stages that prompt with images (the screenplay page parse, shot captioning).

    Two non-obvious details, both of which cost a debugging session when absent:

    * **A unique port per job.** vLLM binds with ``SO_REUSEPORT``, so two jobs
      co-scheduled on one node both "succeed" at binding :8000 and the kernel
      then splits traffic between them — one GPU idles while the other is
      oversubscribed. The job id gives each job a distinct start offset and
      ``pick_free_port`` scans forward, because the node is shared and another
      user's listener would otherwise kill startup with EADDRINUSE.
    * **The readiness probe hits /health, not /v1/models.** ``/health`` is
      unauthenticated and lives at the server root (beside ``/v1``, not under
      it); ``/v1/models`` is behind ``--api-key``, so an unauthenticated curl
      gets 401 forever and the server is never detected as ready.
    """
    serve_sh = paths.SLURM_DIR / "serve" / "vllm.sh"
    pick_port = paths.SLURM_DIR / "serve" / "pick_free_port.sh"

    env = ""
    if getattr(args, "vllm_served_name", None):
        env += f"SERVED_MODEL_NAME={shlex.quote(args.vllm_served_name)} "
        # A weights-only swap (BF16 -> GPTQ-Int4) picks up the new preset's much
        # larger default context, which silently invalidates the --max-inflight KV
        # tuning. Pin it so the swap stays behaviour-preserving.
        if args.vllm_served_name != args.vllm_model and max_model_len is None:
            max_model_len = 22000
    if max_model_len is not None:
        env += f"MAX_MODEL_LEN={max_model_len} "
    lmo = "1" if language_model_only else "0"

    return f"""
# ── Bring up a local vLLM server ───────────────────────────────────────────
source {shlex.quote(args.conda_sh)}
conda activate {shlex.quote(args.vllm_env)}
export VLLM_PORT="${{VLLM_PORT:-$(bash {shlex.quote(str(pick_port))} $(( 8001 + SLURM_JOB_ID % 1000 )))}}"
export VLLM_BASE_URL="${{VLLM_BASE_URL:-http://localhost:$VLLM_PORT/v1}}"
export VLLM_API_KEY="${{VLLM_API_KEY:-{shlex.quote(args.vllm_api_key)}}}"
PORT="$VLLM_PORT" API_KEY="$VLLM_API_KEY" LANGUAGE_MODEL_ONLY={lmo} {env}GPUS={args.vllm_gpus} \\
    bash {shlex.quote(str(serve_sh))} {shlex.quote(args.vllm_model)} \\
    > "$LOGS/vllm.$SLURM_JOB_ID.out" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
VLLM_ROOT="${{VLLM_BASE_URL%/}}"; VLLM_ROOT="${{VLLM_ROOT%/v1}}"
echo "Waiting for vLLM at $VLLM_ROOT/health (logs: $LOGS/vllm.$SLURM_JOB_ID.out) ..."
vllm_ready=0
for _ in $(seq 1 180); do
    if curl -sf "$VLLM_ROOT/health" >/dev/null 2>&1; then
        echo "vLLM is up."; vllm_ready=1; break
    fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "vLLM server died during startup; see its log." >&2; exit 1
    fi
    sleep 10
done
if [[ "$vllm_ready" != "1" ]]; then
    echo "vLLM did not become ready within 30 min; see $LOGS/vllm.$SLURM_JOB_ID.out" >&2
    exit 1
fi
"""


def script_preamble(args, *, generator: str, summary: str,
                    serve: bool = False, **serve_kw) -> str:
    """Shebang, headers, `set -euo pipefail`, and the shared shell variables.

    Every generated script exposes ``$PYTHON``, ``$REPO``, ``$LOGS`` and (when
    serving) a live vLLM endpoint, so the stage-command builders only have to
    write the stage line itself.
    """
    serve_block = vllm_serve_block(args, **serve_kw) if serve else ""
    return f"""#!/usr/bin/env bash
{sbatch_headers(args)}
#
# Auto-generated by {generator} — do not edit by hand.
# {summary}
set -euo pipefail

cd {shlex.quote(str(paths.REPO_ROOT))}
REPO={shlex.quote(str(paths.REPO_ROOT))}
PYTHON={shlex.quote(args.python)}
LOGS={shlex.quote(args.logs_dir)}
export PYTHONPATH="$REPO/src${{PYTHONPATH:+:$PYTHONPATH}}"
mkdir -p "$LOGS"
{serve_block}"""


def write_and_submit(args, script: str, *, default_name: str | None = None) -> Path:
    """Write the generated sbatch, then submit it unless ``--no-submit``.

    Returns the script path. Exits with sbatch's own return code on submission so
    a wrapper script sees the failure.
    """
    name = default_name or args.job_name
    out_path = Path(args.out) if args.out else paths.SLURM_DIR / "generated" / f"{name}.sbatch"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Path(args.logs_dir).mkdir(parents=True, exist_ok=True)
    out_path.write_text(script)
    out_path.chmod(0o755)
    print(f"\nWrote sbatch -> {out_path}")

    if args.no_submit:
        print(f"(--no-submit) Submit it with:  sbatch {out_path}")
        return out_path
    if not shutil.which("sbatch"):
        print(f"[WARN] `sbatch` not found on PATH. Submit manually:  sbatch {out_path}",
              file=sys.stderr)
        return out_path
    res = subprocess.run(["sbatch", str(out_path)], capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode:
        sys.exit(res.returncode)
    return out_path
