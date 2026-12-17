"""Download captioner weights ahead of the GPU job that serves them.

    lfvqa baselines.prefetch                     # every model with min_gpus <= 2
    lfvqa baselines.prefetch --max-gpus 4        # include the TP-4 models too
    lfvqa baselines.prefetch qwen3-vl-32b        # just these
    lfvqa baselines.prefetch --dry-run           # sizes and what is already local

Weights are a network problem, and vLLM solves it on the GPU's clock: `vllm
serve` downloads the checkpoint itself, inside the allocation, before it can load
anything. The last corpus sweep spent 85 minutes of two A100s on
Qwen3.6-35B-A3B's download-and-load and then died having captioned nothing.

Splitting the download out is the whole point — this job holds no GPU, so several
can run while the GPUs stay busy on models that are already local. It is also
resumable: `snapshot_download` skips blobs it already has, so a killed run costs
nothing.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

from lfvqa import paths
from lfvqa.common.logging import get_logger, setup_logging

from . import models

log = get_logger(__name__)

#: Only these file patterns. A repo often also carries a `.pth`/`.bin` mirror of
#: the same tensors and the original training checkpoint; fetching those can
#: double the transfer for weights vLLM will never open.
ALLOW = ["*.safetensors", "*.json", "*.txt", "*.model", "*.py", "*.jinja"]
DENY = ["original/**", "*.pth", "*.bin", "consolidated*", "*.gguf"]


def cache_root() -> str:
    """Where weights land. Never ``$HOME`` — see paths.HF_HOME."""
    return os.environ.get("HF_HOME") or str(paths.HF_HOME)


def repo_bytes(hf_id: str) -> Tuple[int, int]:
    """(total bytes we would fetch, bytes already local) for one checkpoint.

    Reported before starting, because "will this fit" is the question a prefetch
    answers, and finding out at 93% of a 200GB transfer is the expensive way.
    """
    from huggingface_hub import HfApi
    from huggingface_hub.utils import filter_repo_objects

    api = HfApi()
    info = api.model_info(hf_id, files_metadata=True)
    wanted = list(filter_repo_objects(
        [s for s in (info.siblings or [])], allow_patterns=ALLOW,
        ignore_patterns=DENY, key=lambda s: s.rfilename))
    total = sum(s.size or 0 for s in wanted)

    # "Already local" is per-blob, not per-repo: a killed download leaves a
    # partially populated snapshot, and reporting it as 0 makes a nearly finished
    # model look like a fresh 77GB transfer.
    have = 0
    from huggingface_hub import try_to_load_from_cache
    for s in wanted:
        hit = try_to_load_from_cache(hf_id, s.rfilename, cache_dir=None)
        if isinstance(hit, str) and os.path.exists(hit):
            have += s.size or 0
    return total, have


def fetch(hf_id: str, *, dry_run: bool = False) -> Optional[str]:
    """Download one checkpoint. Returns the snapshot path, or None on failure."""
    from huggingface_hub import snapshot_download

    try:
        total, have = repo_bytes(hf_id)
    except Exception as exc:
        log.warning("%s: could not size the repo (%s) — fetching anyway", hf_id, exc)
        total, have = 0, 0
    gb = total / 1e9
    log.info("%s: %.1fGB wanted, %.1fGB already local", hf_id, gb, have / 1e9)
    if dry_run:
        return None

    t0 = time.time()
    try:
        path = snapshot_download(hf_id, allow_patterns=ALLOW, ignore_patterns=DENY,
                                 max_workers=8)
    except Exception as exc:
        # One bad checkpoint must not abandon the rest of the queue: the next
        # model in the list may be the one the sweep is waiting on.
        log.error("%s: FAILED (%s: %s)", hf_id, type(exc).__name__, exc)
        return None
    moved = max(0.0, gb - have / 1e9)
    dt = time.time() - t0
    log.info("%s: ready in %.0fs (%.1fGB moved, %.0fMB/s) -> %s",
             hf_id, dt, moved, 1000 * moved / max(dt, 1e-9), path)
    return path


def plan(keys: List[str], max_gpus: int) -> List[str]:
    """Which registry keys to fetch, smallest first.

    Smallest-first so a run that is killed part way still leaves several complete
    models to sweep with, rather than one 77GB checkpoint half fetched. TP degree
    is the size proxy the registry already records.
    """
    if keys:
        unknown = [k for k in keys if k not in models.REGISTRY]
        if unknown:
            raise SystemExit(
                f"not in the registry: {', '.join(unknown)}\n"
                f"known: {', '.join(models.REGISTRY)}")
        chosen = keys
    else:
        chosen = [k for k, s in models.REGISTRY.items() if s.min_gpus <= max_gpus]
    return sorted(chosen, key=lambda k: (models.REGISTRY[k].min_gpus, k))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("keys", nargs="*", help="Registry keys. Default: every model "
                                          "that fits --max-gpus.")
    p.add_argument("--max-gpus", type=int, default=2,
                   help="Only models whose min_gpus is at most this. 2 is the "
                        "user's stated budget: two 80GB A100s per served model.")
    p.add_argument("--dry-run", action="store_true",
                   help="Size everything and report what is already local, "
                        "without transferring a byte.")
    args = p.parse_args()
    setup_logging("baselines.prefetch")

    keys = plan(args.keys, args.max_gpus)
    log.info("cache %s | %d model(s): %s", cache_root(), len(keys), ", ".join(keys))

    ok: List[str] = []
    failed: List[str] = []
    for key in keys:
        spec = models.REGISTRY[key]
        log.info("--- %s (%s, tp=%d, %s) ---", key, spec.hf_id, spec.min_gpus,
                 "video" if spec.video else "keyframes only")
        if fetch(spec.hf_id, dry_run=args.dry_run) or args.dry_run:
            ok.append(key)
        else:
            failed.append(key)

    log.info("%d ready, %d failed%s", len(ok), len(failed),
             (": " + ", ".join(failed)) if failed else "")
    # Non-zero only when NOTHING landed. A partial success is the normal outcome
    # of a long transfer queue and the sweep can proceed on what did arrive.
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
