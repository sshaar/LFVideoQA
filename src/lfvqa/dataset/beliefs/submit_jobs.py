"""Create a Slurm job that runs the belief pipeline over a corpus of movies.

The input for each movie is the ``screenplay_resolved.json`` produced by
``lfvqa.dataset.script_parsing`` (Pass 0 also reads the coref + description
siblings next to it). This launcher finds every resolved screenplay under
``data/scripts``, sorts the movies by release year (read off each film slug, e.g.
``sinners-2025`` -> 2025), drops the ones already processed, and emits a single
sbatch script.

Unlike the script-parsing launcher (which loops one movie at a time), the belief
job runs ONE ``run_corpus`` invocation over all selected movies, because
``run_corpus`` already runs many movies concurrently against a shared vLLM client
with a global in-flight cap — the cross-movie throughput design. ``--serve``
brings up a local vLLM server inside the job (qwen).

Run from the repo root:

    # Serve Qwen3.5-27B on a GPU and run pass1->2b over the whole corpus,
    # newest movies first:
    python -m lfvqa.dataset.beliefs.submit_jobs --serve --order desc

    # Only 2023-2025, with Pass V verification, 16 movies in flight:
    python -m lfvqa.dataset.beliefs.submit_jobs --serve --year 2023-2025 --verify --max-movies 16

    # Against an already-running vLLM server (set VLLM_BASE_URL), no in-job serve:
    python -m lfvqa.dataset.beliefs.submit_jobs

    # Split across 6 GPUs, balanced by estimated work:
    python -m lfvqa.dataset.beliefs.submit_jobs --serve --shards 6

    # Re-run everything even if outputs exist; write the sbatch but don't submit:
    python -m lfvqa.dataset.beliefs.submit_jobs --serve --force --no-submit
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

from lfvqa import paths
from lfvqa.common import slurm
from lfvqa.common.slurm import parse_year_filter, release_year, year_sort_key

from .backend import model_slug
from .layout import ARTIFACTS, run_dir

#: Module the generated job invokes. Jobs run from the repo root, so this is the
#: same command you would type by hand.
STAGE = "lfvqa.dataset.beliefs.run_corpus"

# How far the pipeline runs.
THROUGH = ("pass1", "pass2a", "pass2b")
# --through -> the artifact whose existence means "already done" (skip check).
THROUGH_ARTIFACT = {"pass1": "canonical", "pass2a": "first_order", "pass2b": "meta_beliefs"}


def run_model(args):
    """Model id a run uses for output-folder naming / cache namespace / client id.

    With --serve the run normally uses the served weights. --vllm-served-name
    decouples them: the server LOADS --vllm-model weights yet ADVERTISES the served
    name, and the run uses that name — so a faster/quantized checkpoint reuses the
    original model's cache entries and output tree. (None -> backend default.)"""
    if args.serve:
        return args.vllm_served_name or args.vllm_model
    return args.model


def discover_movies(corpus_dir: Path, input_slug: str | None
                    ) -> dict[str, Path]:
    """Map script_id -> resolved-screenplay path under ``corpus_dir``.

    Looks for ``<corpus>/<script_id>/<model_slug>/screenplay_resolved.json``. When
    a movie was resolved by more than one model, ``--input-slug`` picks which, else
    the first slug in sorted order wins (one resolved screenplay per movie).
    """
    found: dict[str, Path] = {}
    for f in sorted(corpus_dir.glob("*/*/screenplay_resolved.json")):
        script_id, slug = f.parent.parent.name, f.parent.name
        if input_slug and slug != input_slug:
            continue
        found.setdefault(script_id, f)
    return found


def ordered_movies(found: dict[str, Path], order: str
                   ) -> list[tuple[str, Path, int | None]]:
    """[(script_id, path, year)] sorted by release year; year-less sort last."""
    ordered = sorted(found, key=lambda sid: year_sort_key(sid, order))
    return [(sid, found[sid], release_year(sid)) for sid in ordered]


def _run_corpus_cmd(args, movie_paths: list[Path]) -> str:
    """The single run_corpus invocation over all selected movies."""
    movies = "\n".join(f'    {shlex.quote(str(p))}' for p in movie_paths)
    opts = [f"--backend {shlex.quote(args.backend)}",
            f"--through {args.through}",
            f"--schedule {args.schedule}",
            f"--max-inflight {args.max_inflight}",
            f"--max-tokens {args.max_tokens}",
            '--output-dir "$OUT"']
    # --max-movies / --movie-concurrency / --per-character only shape the legacy
    # movie-major schedule; the phase schedule is a single flat pool bounded by
    # --max-inflight, so they're omitted there to keep the command honest.
    if args.schedule == "movie":
        opts[3:3] = [f"--max-movies {args.max_movies}",
                     f"--movie-concurrency {args.movie_concurrency}"]
    if run_model(args):
        opts.append(f"--model {shlex.quote(run_model(args))}")
    if args.schedule == "movie" and args.per_character:
        opts.append("--per-character")
    if args.verify:
        opts.append("--verify")
    if args.no_pass0:
        opts.append("--no-pass0")
    if args.force:
        opts.append("--force")
    return ("MOVIES=(\n" + movies + "\n)\n"
            f'"$PYTHON" -m {STAGE} "${{MOVIES[@]}}" \\\n        '
            + " \\\n        ".join(opts))


def build_sbatch(args, movies: list[tuple[str, Path, int | None]],
                 job_name: str | None = None) -> str:
    # slurm.script_preamble reads args.job_name, so shard jobs swap it in.
    original_name, args.job_name = args.job_name, (job_name or args.job_name)
    try:
        slug = model_slug(args.backend, run_model(args))
        listing = ", ".join(f"{sid}({y if y is not None else '????'})"
                            for sid, _, y in movies[:8])
        preamble = slurm.script_preamble(
            args,
            generator="lfvqa.dataset.beliefs.submit_jobs",
            summary=(
                f"Belief pipeline through '{args.through}' over {len(movies)} movie(s), "
                f"{args.order}ending release-year order, via ONE run_corpus invocation\n"
                f"# ({args.schedule}-major schedule, {args.max_inflight} concurrent requests).\n"
                f"# Outputs land in $OUT/<film>/{slug}/.\n"
                f"# Selected: {listing}{' ...' if len(movies) > 8 else ''}"),
            # The serve block goes *after* the cache restore below: restoring first
            # means the GPU is not sitting idle behind a tar, and the readiness
            # probe still gates the run either way.
            serve=False,
        )
    finally:
        args.job_name = original_name

    meta_budget = "" if args.backend != "qwen" else f'''
# Pass 2b dedicated <think> budget (backend/qwen_backend.py reads this). Sized above
# the measured BF16 p99 (~10.1k tok) so the convergence tail stops stripping to empty.
export BELIEF_META_MAX_TOKENS={args.meta_max_tokens}'''
    serve_block = slurm.vllm_serve_block(args) if args.serve else ""

    return f"""{preamble}
BACKEND={shlex.quote(args.backend)}
OUT={shlex.quote(args.output_dir)}{meta_budget}
mkdir -p "$OUT"
{_cache_restore_block(args)}
{serve_block}
{_run_corpus_cmd(args, [p for _, p, _ in movies])}
"""


def _cache_restore_block(args) -> str:
    """Bash that rehydrates the response cache when a job lands on a fresh node.

    lfvqa.common.cache keeps the cache on /scratch: node-local, ~40x faster per op than
    NFS, and the right call for a 970k-tiny-file cache. The cost is that it is
    invisible from any other node and does not survive a reboot — so a job scheduled
    somewhere new starts empty and recomputes work that already exists, which at 27B
    is days of GPU. Restoring the newest archive first turns that into a few minutes.

    Safe by construction: --skip-old-files never overwrites an entry the node already
    has, so a node WITH the cache is untouched, and a restore can never replace a
    fresher result with a staler one. No archive, or no --cache-archive-dir, is not an
    error — the job just proceeds exactly as it does today.
    """
    if not args.cache_archive_dir:
        return "# (cache restore disabled: no --cache-archive-dir)"
    d = shlex.quote(str(args.cache_archive_dir))
    return f'''
# ── Rehydrate the node-local response cache if this node has none ──────────
# See _cache_restore_block() in lfvqa/dataset/beliefs/submit_jobs.py for why.
CACHE_DIR=$("$PYTHON" -c 'from lfvqa.common.cache import CACHE_DIR; print(CACHE_DIR)' 2>/dev/null || true)
CACHE_ARCHIVE=$(ls -1t {d}/belief-cache-*.tar 2>/dev/null | head -1 || true)
if [[ -n "$CACHE_DIR" && -n "$CACHE_ARCHIVE" ]]; then
    # Probe with head so we never pay a full listing of a ~1M-entry directory.
    # `set +o pipefail` in the subshell is load-bearing: head closing the pipe hands
    # ls a SIGPIPE, which under the script's `set -o pipefail` makes the whole pipeline
    # "fail" — so a trailing `|| echo 0` would ALSO fire and make $have the two-line
    # string "1000\\n0", which blows up the [[ -lt ]] below. A failed [[ ]] reads as
    # false, i.e. "cache present, skip restore" — so the bug silently disabled the
    # restore on exactly the empty-cache node it exists to protect.
    have=$( set +o pipefail; ls "$CACHE_DIR" 2>/dev/null | head -1000 | wc -l )
    if [[ "$have" -lt 1000 ]]; then
        echo "Response cache on this node looks empty ($have entries)."
        echo "Restoring $CACHE_ARCHIVE -> $CACHE_DIR (minutes, vs days of recompute) ..."
        mkdir -p "$(dirname "$CACHE_DIR")"
        tar -xf "$CACHE_ARCHIVE" -C "$(dirname "$CACHE_DIR")" --skip-old-files
        echo "Cache restored: $(ls "$CACHE_DIR" | wc -l) entries."
    else
        echo "Response cache already present on this node; no restore needed."
    fi
else
    echo "No cache archive found in {d}; continuing with whatever this node has."
fi'''


def _estimate_calls(screenplay_path: Path) -> float:
    """Rough 2a+2b LLM-call count for one film, for shard balancing only.

    Pass 0's roster and Pass 1's canonical don't exist yet at submit time, so this
    reads the resolved screenplay: 2a is one call per (character, scene) with no
    skip, and 2b adds roughly one per scene a character actually appears in. The
    roster is approximated by the distinct names across all scenes — pre-Pass-0, so
    an overestimate, but a consistent one, which is all a balancer needs.

    Returns 0.0 if the file can't be read; such films sort last and land in the
    lightest shard, which is the harmless direction to be wrong in.
    """
    try:
        with open(screenplay_path, encoding="utf-8") as f:
            scenes = (json.load(f) or {}).get("scenes") or []
    except Exception:  # noqa: BLE001 — a bad file must not block submission
        return 0.0
    names: set[str] = set()
    appearances = 0
    for sc in scenes:
        chars = sc.get("characters") or []
        names.update(chars)
        appearances += len(chars)
    return len(names) * len(scenes) + appearances


def partition_shards(args, todo: list[tuple[str, Path, int | None]]
                     ) -> list[tuple[str, list]]:
    """Split the to-run movies into (job_name, subset) shards — one Slurm job, hence
    one GPU + one vLLM server, each. Default: a single job. ``--per-year`` groups by
    release year; ``--shards N`` round-robins the year-ordered list into N balanced
    groups (each shard spans years, so sizes are even even when years are lopsided)."""
    if args.per_year:
        groups: dict[str, list] = {}
        for sid, path, y in todo:
            groups.setdefault(str(y) if y is not None else "noyear", []).append((sid, path, y))

        def yr_key(k: str):
            if k == "noyear":
                return (1, 0)
            return (0, -int(k) if args.order == "desc" else int(k))

        return [(f"{args.job_name}-{k}", groups[k]) for k in sorted(groups, key=yr_key)]

    if args.shards and args.shards > 1:
        n = min(args.shards, len(todo))
        buckets: list[list] = [[] for _ in range(n)]
        if args.balance == "count":
            for i, m in enumerate(todo):  # round-robin over the year-ordered list
                buckets[i % n].append(m)
        else:
            # Work-balanced: round-robin evens out MOVIE COUNT, which is the wrong
            # unit — estimated 2a+2b calls per film span 128..35,805 across the
            # current corpus (6.3x the median at the top end), so equal-sized shards
            # can differ several-fold in GPU hours. Pack longest-job-first into
            # whichever shard is currently lightest.
            rank = {m[0]: i for i, m in enumerate(todo)}
            load = [0.0] * n
            for _, m in sorted(((_estimate_calls(m[1]), m) for m in todo),
                               key=lambda t: (-t[0], rank[t[1][0]])):
                k = min(range(n), key=lambda i: load[i])
                buckets[k].append(m)
                load[k] += _estimate_calls(m[1])
            for b in buckets:  # keep each shard's own run in release-year order
                b.sort(key=lambda m: rank[m[0]])
        width = len(str(n))
        return [(f"{args.job_name}-shard{str(k + 1).zfill(width)}of{n}", b)
                for k, b in enumerate(buckets) if b]

    return [(args.job_name, todo)]


def emit_and_submit(args, subset: list, job_name: str, single: bool) -> int:
    """Write one shard's sbatch and submit it (unless --no-submit). Returns an exit
    code (non-zero only if an actual `sbatch` submit failed)."""
    # --out names a single file, so it only applies when there is one shard.
    original_out, args.out = args.out, (args.out if single else None)
    try:
        print(f"\n[{job_name}] {len(subset)} movie(s)")
        slurm.write_and_submit(args, build_sbatch(args, subset, job_name=job_name),
                               default_name=job_name)
    finally:
        args.out = original_out
    return 0


def main():
    p = argparse.ArgumentParser(
        description="Create a Slurm job that runs the belief pipeline over a "
                    "corpus of resolved screenplays in release-year order.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("corpus_dir", nargs="?",
                   default=os.environ.get("CORPUS_DIR", str(paths.SCRIPTS_DIR)),
                   help="Directory holding <script_id>/<model_slug>/screenplay_resolved.json.")
    p.add_argument("--input-slug", default=None,
                   help="Only use resolved screenplays from this script-parsing model "
                        "slug (e.g. qwen3.5-27b). Default: first slug found per movie.")
    p.add_argument("--order", choices=("asc", "desc"), default="asc",
                   help="asc = earliest release year first; desc = newest first.")
    p.add_argument("--year", nargs="+", metavar="YEAR", default=None,
                   help="Only these release years (single 2025 or range 1990-2000).")
    p.add_argument("--force", action="store_true",
                   help="Re-run movies even if their output already exists.")
    p.add_argument("--through", choices=THROUGH, default="pass2b",
                   help="Last pass to run per movie.")
    p.add_argument("--per-year", action="store_true",
                   help="Submit ONE job per release year (each its own GPU + vLLM "
                        "server) instead of a single job; job names get a -<year> "
                        "suffix. Years are uneven here (2023≫2024≫2025), so the "
                        "biggest year is the long pole — prefer --shards for even load.")
    p.add_argument("--shards", type=int, default=None, metavar="N",
                   help="Split the selected movies into N balanced jobs, each its own "
                        "GPU + vLLM server; job names get a -shardKofN suffix. Use this "
                        "to scale across N GPUs. See --balance for how they're split.")
    p.add_argument("--balance", choices=("work", "count"), default="work",
                   help="How --shards splits the movies. 'work' (default) packs "
                        "longest-job-first by estimated 2a+2b calls (characters x "
                        "scenes) so shards get equal GPU hours, not equal film counts. "
                        "'count' is the old round-robin over release-year order.")
    p.add_argument("--schedule", choices=("phase", "movie"), default="phase",
                   help="phase (default): run ALL movies' Pass 1, then ALL Pass 2a, "
                        "then ALL Pass 2b as one flat unit pool per phase — keeps the "
                        "GPU batch full across the whole corpus (no per-movie drain). "
                        "movie: legacy per-movie pipelines overlapped --max-movies wide.")

    p.add_argument("--backend", choices=("openai", "qwen"), default="qwen")
    p.add_argument("--model", default=None,
                   help="Override the model. If omitted, the backend default "
                        "(qwen: Qwen/Qwen3.5-27B).")
    p.add_argument("--verify", action="store_true",
                   help="Pass V: semantically verify meta-beliefs (qwen).")
    p.add_argument("--no-pass0", action="store_true",
                   help="Skip Pass 0 roster filtering; use the full resolved roster.")
    p.add_argument("--output-dir", default=str(paths.BELIEFS_DIR),
                   help="Root for <film>/<model_slug>/ belief artifacts.")
    # --python comes from slurm.add_slurm_args below.

    # run_corpus concurrency knobs.
    p.add_argument("--max-movies", type=int, default=12,
                   help="Movies processed concurrently in the one run_corpus run.")
    p.add_argument("--max-inflight", type=int, default=56,
                   help="Global cap on concurrent vLLM requests (the ONLY real GPU "
                        "ceiling). ~56 sits just below the KV-preemption cliff on "
                        "1xA100/Qwen3.5-27B; sweep vs /metrics if hardware/context "
                        "changes. Above the cliff KV pins at 100%% and throughput drops.")
    p.add_argument("--movie-concurrency", type=int, default=16,
                   help="Within-scene character fan-out per movie.")
    p.add_argument("--max-tokens", type=int, default=16384,
                   help="Generation cap for qwen thinking calls. Below ~16384 some "
                        "scenes truncate their <think> trace before answering.")
    p.add_argument("--cache-archive-dir",
                   default=str(paths.BACKUPS_DIR),
                   help="Directory holding belief-cache-*.tar snapshots of the response "
                        "cache. If the node the job lands on has an empty cache, the "
                        "newest archive is restored before the run, turning days of "
                        "recompute into a few minutes of untar. Existing entries are "
                        "never overwritten. Pass '' to disable. NOTE: the default sits on "
                        "/scratch, which is the SAME node-local volume as the cache — so "
                        "it covers a cleared cache dir, but NOT a node move or reboot, "
                        "where the archive is gone too. Point this at shared storage "
                        "(never $HOME: it is quota'd) if you want the archive to survive "
                        "losing the node.")
    p.add_argument("--meta-max-tokens", type=int, default=12288,
                   help="Dedicated <think> budget for Pass 2b (env BELIEF_META_MAX_TOKENS). "
                        "Measured BF16 2b traces are depth-INVARIANT at median ~5.2k / p90 "
                        "~8.2k / p99 ~10.1k / max ~12.4k tokens; the old 8192 default clipped "
                        "the ~10%% tail to empty answers regardless of scene. 12288 covers p99; "
                        "raise to 16384 to cover the observed max. NOT part of the cache key, "
                        "so cached answers replay unchanged. (GPTQ-Int4 blew past ANY budget — "
                        "use BF16; see --vllm-model.)")
    p.add_argument("--per-character", action="store_true",
                   help="Pass 2 schedule: one thread per character runs its whole "
                        "2a→2b chain (no per-scene barrier). Pair with --max-movies 1 "
                        "so a single movie's characters fill the GPU batch.")

    # vLLM serve-in-job (qwen only). The belief corpus pins its own defaults on
    # top of the shared group: BF16 27B served under its own name.
    slurm.add_vllm_args(p, model="Qwen/Qwen3.5-27B")
    p.set_defaults(vllm_served_name="Qwen/Qwen3.5-27B")
    # NOTE on --vllm-model: the GPTQ-Int4 checkpoint was ~2x faster but does NOT
    # converge on pass2b thinking calls — it burns the whole <think> budget and
    # strips to an empty answer on ~83% of groups (BF16: ~15%). Pass
    # --vllm-model Qwen/Qwen3.5-27B-GPTQ-Int4 to opt back into Int4 for the
    # no-think passes only; --vllm-served-name then keeps it on the BF16 cache
    # namespace and output tree.

    slurm.add_slurm_args(p, job_name="belief-corpus")

    args = p.parse_args()

    if args.serve and args.backend != "qwen":
        p.error("--serve only applies to --backend qwen")
    if args.serve and not args.gres:
        print("[WARN] --serve without --gres: the job won't request a GPU.", file=sys.stderr)
    if args.per_year and args.shards:
        p.error("--per-year and --shards are mutually exclusive (pick one split).")
    if args.shards is not None and args.shards < 1:
        p.error("--shards must be >= 1.")

    corpus_dir = Path(args.corpus_dir)
    if not corpus_dir.is_dir():
        p.error(f"corpus_dir does not exist: {corpus_dir}")

    found = discover_movies(corpus_dir, args.input_slug)
    if not found:
        raise SystemExit(f"No */*/screenplay_resolved.json found under {corpus_dir}"
                         + (f" (input-slug={args.input_slug})" if args.input_slug else ""))
    movies = ordered_movies(found, args.order)

    if args.year:
        allowed = parse_year_filter(args.year)
        before = len(movies)
        movies = [(sid, path, y) for sid, path, y in movies if y in allowed]
        shown = ", ".join(str(y) for y in sorted(allowed)[:10])
        print(f"--year filter ({shown}{' ...' if len(allowed) > 10 else ''}): "
              f"{len(movies)}/{before} movie(s) match.")
        if not movies:
            raise SystemExit("No movies match the --year filter.")

    out_dir = Path(args.output_dir)
    slug = model_slug(args.backend, run_model(args))
    done_artifact = ARTIFACTS[THROUGH_ARTIFACT[args.through]]

    def is_done(sid: str) -> bool:
        return (run_dir(out_dir, sid, slug) / done_artifact).exists()

    done = {sid for sid, _, _ in movies if is_done(sid)}

    def state_of(sid: str) -> str:
        if sid in done:
            return "FORCE re-run" if args.force else "skip (done)"
        return "run"

    todo = [(sid, path, y) for sid, path, y in movies
            if state_of(sid) in {"run", "FORCE re-run"}]

    print(f"\n{len(movies)} movie(s) selected, {args.order}ending by release year "
          f"(through '{args.through}', outputs in {out_dir}/<id>/{slug}/):")
    for sid, _, y in movies:
        print(f"  [{state_of(sid):>14}]  {y if y is not None else '????'}  {sid}")
    if done and not args.force:
        print(f"\n{len(done)} already done -> skipped (use --force to re-run).")
    if not todo:
        raise SystemExit("Nothing to do (all selected movies are already done).")

    Path(args.logs_dir).mkdir(parents=True, exist_ok=True)
    shards = partition_shards(args, todo)
    if len(shards) > 1:
        print(f"\nSplitting into {len(shards)} job(s) (one GPU + vLLM server each):")
        for job_name, subset in shards:
            print(f"  {job_name:<28} {len(subset):>3} movie(s)")
        print("These run concurrently only if the partition has that many free GPUs; "
              "otherwise they queue.")

    rc = 0
    for job_name, subset in shards:
        rc = emit_and_submit(args, subset, job_name, single=len(shards) == 1) or rc
    sys.exit(rc)


if __name__ == "__main__":
    main()
