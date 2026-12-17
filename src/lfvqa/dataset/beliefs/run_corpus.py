"""Corpus runner — many movies at once, one shared vLLM client (throughput).

The belief passes are sequential *within* a movie (scene i needs scenes <i), which
leaves the GPU idle at every per-scene barrier and rarely fills the server's batch
from one movie's handful of characters. Different movies are fully independent, so
the win is to run MANY at once:

    sequential scenes  →  parallel characters (within a scene)  →  parallel movies

Each movie runs its OWN unchanged pipeline (`run_pass1` → Pass 0 roster → `run_pass2a`
→ `run_pass2b`), respecting its own scene barrier. `--max-movies` of them run
concurrently sharing ONE backend; a global in-flight semaphore on that backend
(`--max-inflight`) caps total concurrent requests so the vLLM server stays full but
is never overrun. A fast 4-character movie races ahead of a 17-character one — no
cross-movie lock-step, so no head-of-line blocking.

    # whole corpus of resolved screenplays (qwen), 12 movies in flight, 64 req cap
    lfvqa beliefs.corpus data/scripts --backend qwen

    # explicit files, custom budget
    lfvqa beliefs.corpus a/screenplay_resolved.json b/screenplay_resolved.json \
        --max-movies 16 --max-inflight 128

Resume is free: a movie whose `--through` artifact already exists is skipped
(unless `--force`); every call is cached, so an interrupted corpus run resumes.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from lfvqa import paths
from .backend import (BACKENDS, default_concurrency, default_model, get_backend,
                     model_slug)
from .belief_io import (load_canonical, load_first_order, save_canonical,
                       save_first_order, save_meta, save_meta_rejects,
                       save_rationale)
from .cli import resolve_recap
from lfvqa.common.concurrency import parallel_map
from lfvqa.common.logging import get_logger, setup_logging
from .layout import ARTIFACTS, run_dir
from .passes import (canonical_one_scene, first_order_chain, first_order_timelines,
                    meta_chain, meta_timelines, run_pass1, run_pass2a, run_pass2b,
                    run_pass2_per_character, scene_ctx_arrays)
from .run import resolve_roster
from .schemas import CanonicalTimeline
from .screenplay import (extract_character_roster, load_screenplay_json,
                        screenplay_title)

log = get_logger("run_corpus")

# Which artifact marks a given --through as already done (for resume-skip).
_THROUGH_ARTIFACT = {"pass1": "canonical", "pass2a": "first_order", "pass2b": "meta_beliefs"}


def discover_movies(paths: list[str]) -> list[str]:
    """Expand file/dir args into screenplay JSON paths.

    A file is used directly; a directory is searched for ``screenplay_resolved.json``
    (the input with summaries + coref siblings), falling back to
    ``screenplay_summarized.json``. Order-preserving and de-duplicated.
    """
    out: list[str] = []
    for p in paths:
        path = Path(p)
        if path.is_file():
            out.append(str(path))
        elif path.is_dir():
            found = sorted(path.glob("**/screenplay_resolved.json")) \
                or sorted(path.glob("**/screenplay_summarized.json"))
            out.extend(str(f) for f in found)
        else:
            log.warning("path not found, skipping: %s", p)
    seen: set[str] = set()
    return [f for f in out if not (f in seen or seen.add(f))]


def run_one_movie(path: str, backend, args, model: str) -> tuple[str, str]:
    """Run one movie's full pipeline (pass1 → Pass 0 roster → 2a → 2b)."""
    screenplay = load_screenplay_json(path)
    if args.limit_scenes is not None:
        screenplay["scenes"] = screenplay.get("scenes", [])[: args.limit_scenes]
    title = screenplay_title(screenplay)
    rdir = run_dir(args.output_dir, title, model_slug(args.backend, model))

    done_art = rdir / ARTIFACTS[_THROUGH_ARTIFACT[args.through_pass]]
    if done_art.exists() and not args.force:
        return title, "skipped (exists)"

    recap = resolve_recap(args.recap_summary)
    canonical = run_pass1(screenplay, backend, args.movie_concurrency, recap_summary=recap)
    save_canonical(canonical, rdir / ARTIFACTS["canonical"])
    if args.through_pass == "pass1":
        return title, "pass1"

    # Pass 0 roster (drops non-characters); then dev limits.
    kept = resolve_roster(backend, film_title=title, screenplay_path=path,
                          screenplay=screenplay, rdir=rdir, no_pass0=args.no_pass0,
                          backend_name=args.backend)
    if kept is not None:
        keep = set(kept)
        canonical.character_roster = [n for n in canonical.character_roster if n in keep]
    if args.limit_chars is not None:
        canonical.character_roster = canonical.character_roster[: args.limit_chars]

    # Two schedules for Pass 2. Default: per-scene barrier (run_pass2a/2b), which
    # wants MANY movies in flight to stay busy. --per-character: one thread per
    # character runs its whole 2a→2b chain (no scene barrier), so a SINGLE movie's
    # characters keep the batch full — pair it with --max-movies 1. Both produce
    # identical artifacts (characters are independent; see run_pass2_per_character).
    if args.per_character:
        first_order, meta = run_pass2_per_character(
            canonical, screenplay, backend,
            concurrency=args.movie_concurrency, through=args.through_pass)
        save_first_order(first_order, rdir / ARTIFACTS["first_order"])
    else:
        # Write per-scene partials to a DISTINCT ``.partial`` path, not the final
        # artifact — otherwise an interrupted run leaves a truncated first_order.json /
        # meta_beliefs.json that the existence-based resume-skip would treat as done,
        # silently freezing partial training data. The final (complete) artifact is the
        # only thing written to ARTIFACTS[...], so its presence always means "finished".
        fo_partial = rdir / (ARTIFACTS["first_order"] + ".partial")
        first_order = run_pass2a(canonical, screenplay, backend, args.movie_concurrency,
                                 partial_path=fo_partial)
        save_first_order(first_order, rdir / ARTIFACTS["first_order"])
        fo_partial.unlink(missing_ok=True)
        meta = None

    if args.through_pass == "pass2a":
        _export_rationale(backend, title, rdir)
        return title, "pass2a"

    if args.per_character:
        save_meta(meta, rdir / ARTIFACTS["meta_beliefs"])
    else:
        mb_partial = rdir / (ARTIFACTS["meta_beliefs"] + ".partial")
        meta = run_pass2b(canonical, first_order, screenplay, backend, args.movie_concurrency,
                          partial_path=mb_partial)
        save_meta(meta, rdir / ARTIFACTS["meta_beliefs"])
        mb_partial.unlink(missing_ok=True)
    if args.verify and hasattr(backend, "verify_meta_beliefs"):
        from verify import run_verify
        verified, rejects = run_verify(canonical, meta, backend, args.movie_concurrency)
        save_meta(verified, rdir / ARTIFACTS["meta_verified"])
        save_meta_rejects(rejects, rdir / ARTIFACTS["meta_rejects"])
    _export_rationale(backend, title, rdir)
    return title, "pass2b"


def _export_rationale(backend, title: str, rdir) -> None:
    """Pop this movie's harvested <think> traces into rationale.json (qwen only)."""
    if hasattr(backend, "pop_rationale"):
        rationale = backend.pop_rationale(title)
        if rationale:
            save_rationale(rationale, rdir / ARTIFACTS["rationale"])


def _safe_run(path: str, backend, args, model: str) -> tuple[str, str]:
    try:
        return run_one_movie(path, backend, args, model)
    except Exception as e:  # noqa: BLE001 — one bad movie never aborts the corpus
        log.error("movie FAILED %s: %s: %s", path, type(e).__name__, e)
        return path, f"FAILED: {type(e).__name__}"


# ─────────────────── Phase-major (corpus-flat) scheduler ───────────────────
#
# The movie-major scheduler above runs each movie's WHOLE pipeline and overlaps
# --max-movies of them. The GPU then drains whenever movies sit in a cheap phase
# (roster), or fall out of step, or the corpus tail leaves a single movie running
# alone — which is exactly what the server logs showed (Running ~33 of a 56 cap,
# never any backlog). Phase-major fixes that: it runs ALL movies' Pass 1, then ALL
# Pass 2a, then ALL Pass 2b, each as ONE flat pool of independent units across the
# whole corpus. Pass 1 has thousands of scene units; Pass 2a/2b have one chain per
# (movie, character) — so each phase always has far more ready units than the
# in-flight cap, and the GPU batch stays pinned near that cap from start to finish
# (one corpus-wide tail instead of one per movie).
#
# Correctness is unchanged: scenes are independent (Pass 1) and characters are
# independent within a movie (Pass 2a/2b run as per-character chains, identical in
# result to the scene-barrier schedule — see passes.first_order_chain / meta_chain).
# Every call is cached, so resume is free; per-phase artifact existence skips a
# movie's already-finished phase, giving finer-grained resume than the movie path.


class _MovieCtx:
    """Mutable per-movie state carried across the corpus phases."""

    __slots__ = ("path", "screenplay", "title", "rdir", "recap",
                 "roster0", "canonical", "first_order", "ctx_arrays")

    def __init__(self, path, screenplay, title, rdir, recap):
        self.path = path
        self.screenplay = screenplay
        self.title = title
        self.rdir = rdir
        self.recap = recap
        self.roster0 = None          # full Pass-1 roster (before Pass 0 filtering)
        self.canonical = None        # CanonicalTimeline
        self.first_order = None      # dict[str, FirstOrderTimeline]
        self.ctx_arrays = None       # (raws, prev_ctx, next_ctx), computed once/movie


def _flat_workers(args, n_units: int) -> int:
    """Worker-thread count for a flat phase pool.

    The backend's global in-flight semaphore (``--max-inflight``) is the real cap on
    server requests; this just needs enough threads that the semaphore stays
    SATURATED while some threads do Python work (parsing, cache I/O) between calls.
    2× the cap leaves a thread waiting to grab every freed permit instantly. Capped
    so an unusually high --max-inflight can't spawn a runaway number of threads."""
    base = args.max_inflight or (args.max_movies * args.movie_concurrency)
    return max(1, min(n_units, base * 2, 256))


def _phase1_canonical(ctxs: list[_MovieCtx], backend, args) -> None:
    """Pass 1 for every movie as one flat pool over (movie, scene)."""
    todo: list[_MovieCtx] = []
    for c in ctxs:
        cpath = c.rdir / ARTIFACTS["canonical"]
        if cpath.exists() and not args.force:
            c.canonical = load_canonical(cpath)
        else:
            c.roster0 = extract_character_roster(c.screenplay)
            todo.append(c)
    units = [(c, i) for c in todo for i in range(len(c.screenplay.get("scenes", [])))]
    if not units:
        return
    workers = _flat_workers(args, len(units))
    log.info("Phase 1 (canonical): %d scene-unit(s) across %d movie(s) | %d workers",
             len(units), len(todo), workers)

    def work(u):
        c, i = u
        scene = canonical_one_scene(
            title=c.title, roster=c.roster0, scenes=c.screenplay.get("scenes", []),
            i=i, backend=backend, recap_summary=c.recap)
        return c, i, scene

    results = parallel_map(work, units, concurrency=workers, desc="P1 canonical (corpus)")
    by_movie: dict[_MovieCtx, list[tuple[int, object]]] = {c: [] for c in todo}
    for c, i, scene in results:
        by_movie[c].append((i, scene))
    for c in todo:
        scenes = [s for _, s in sorted(by_movie[c], key=lambda t: t[0])]
        c.canonical = CanonicalTimeline(film_title=c.title, character_roster=c.roster0,
                                        scenes=scenes, recap_events_unlocated=[])
        try:
            save_canonical(c.canonical, c.rdir / ARTIFACTS["canonical"])
            log.info("Phase 1 saved canonical: %s (%d scenes)", c.title, len(scenes))
        except Exception as e:  # noqa: BLE001
            log.error("Phase 1 save FAILED %s: %s: %s", c.title, type(e).__name__, e)


def _phase_roster(ctxs: list[_MovieCtx], backend, args) -> None:
    """Pass 0 roster for every movie (≤2 calls each) as one flat pool, then filter
    each canonical's roster down to the kept characters."""
    def work(c):
        try:
            kept = resolve_roster(
                backend, film_title=c.title, screenplay_path=c.path,
                screenplay=c.screenplay, rdir=c.rdir, no_pass0=args.no_pass0,
                backend_name=args.backend)
            if kept is not None:
                keep = set(kept)
                c.canonical.character_roster = [
                    n for n in c.canonical.character_roster if n in keep]
        except Exception as e:  # noqa: BLE001 — fall back to the full roster
            log.error("Pass 0 roster FAILED %s: %s: %s — keeping full roster",
                      c.title, type(e).__name__, e)
        if args.limit_chars is not None:
            c.canonical.character_roster = c.canonical.character_roster[: args.limit_chars]
        return c.title

    workers = _flat_workers(args, len(ctxs))
    log.info("Phase 0 (roster): %d movie(s) | %d workers", len(ctxs), workers)
    parallel_map(work, ctxs, concurrency=workers, desc="P0 roster (corpus)")


def _chain_len_2a(c: "_MovieCtx", _ch: str) -> int:
    """Calls in one 2a chain. ``first_order_chain`` walks EVERY scene with no skip,
    so every character in a film has the same chain length — the film's scene count."""
    return len(c.canonical.scenes)


def _chain_len_2b(c: "_MovieCtx", ch: str) -> int:
    """Estimated calls in one 2b chain — the scenes ``meta_chain`` will NOT skip.

    An estimate, not a count: the real skip also drops scenes whose bounded target
    set is empty, and keeps ones held alive by carried targets. Presence dominates
    both, which is all a scheduling key needs.
    """
    return sum(1 for sc in c.canonical.scenes if ch in sc.characters_present)


def _longest_first(units: list[tuple["_MovieCtx", str]], cost) -> None:
    """Order a flat unit pool longest-chain-first, in place.

    ``parallel_map`` hands every unit to a ThreadPoolExecutor up front, so the pool
    starts them in list order. Built movie-major in release-year order, that lets a
    341-scene film sit at the back and start last, running alone for hours after the
    short chains have drained — the straggler tail that timed out shard 6 at 636/649.
    Longest-processing-time-first is the standard fix and bounds the makespan at
    (4/3 - 1/3m) x optimal.

    Ordering only — the unit set, every prompt and every cache key are untouched, so
    this stays resume-compatible with runs scheduled the old way.
    """
    units.sort(key=lambda u: -cost(*u))


def _phase2a(ctxs: list[_MovieCtx], backend, args) -> None:
    """Pass 2a for every movie as one flat pool over (movie, character) chains."""
    todo: list[_MovieCtx] = []
    for c in ctxs:
        fpath = c.rdir / ARTIFACTS["first_order"]
        if fpath.exists() and not args.force:
            c.first_order = load_first_order(fpath)
        else:
            c.ctx_arrays = scene_ctx_arrays(c.canonical, c.screenplay)
            todo.append(c)
    units = [(c, ch) for c in todo for ch in c.canonical.character_roster]
    if not units:
        return
    _longest_first(units, _chain_len_2a)
    workers = _flat_workers(args, len(units))
    log.info("Phase 2a (first-order): %d character-chain(s) across %d movie(s) | %d workers "
             "| longest chain %d scenes, shortest %d",
             len(units), len(todo), workers,
             _chain_len_2a(*units[0]), _chain_len_2a(*units[-1]))

    def work(u):
        c, ch = u
        raws, prev_ctx, next_ctx = c.ctx_arrays
        fo = first_order_chain(c.title, c.canonical, ch, backend, raws, prev_ctx, next_ctx)
        return c, ch, fo

    results = parallel_map(work, units, concurrency=workers, desc="P2a first-order (corpus)")
    by_movie: dict[_MovieCtx, dict] = {c: {} for c in todo}
    for c, ch, fo in results:
        by_movie[c][ch] = fo
    for c in todo:
        c.first_order = first_order_timelines(by_movie[c])
        try:
            save_first_order(c.first_order, c.rdir / ARTIFACTS["first_order"])
            log.info("Phase 2a saved first_order: %s (%d chars)", c.title, len(by_movie[c]))
        except Exception as e:  # noqa: BLE001
            log.error("Phase 2a save FAILED %s: %s: %s", c.title, type(e).__name__, e)


def _phase2b(ctxs: list[_MovieCtx], backend, args) -> None:
    """Pass 2b for every movie as one flat pool over (movie, character) chains."""
    todo: list[_MovieCtx] = []
    for c in ctxs:
        if (c.rdir / ARTIFACTS["meta_beliefs"]).exists() and not args.force:
            continue
        if c.ctx_arrays is None:
            c.ctx_arrays = scene_ctx_arrays(c.canonical, c.screenplay)
        todo.append(c)
    units = [(c, ch) for c in todo for ch in c.canonical.character_roster]
    if not units:
        return
    _longest_first(units, _chain_len_2b)
    workers = _flat_workers(args, len(units))
    log.info("Phase 2b (meta): %d character-chain(s) across %d movie(s) | %d workers "
             "| longest chain ~%d scenes, shortest ~%d",
             len(units), len(todo), workers,
             _chain_len_2b(*units[0]), _chain_len_2b(*units[-1]))

    def work(u):
        c, ch = u
        raws, prev_ctx, next_ctx = c.ctx_arrays
        fo_tl = c.first_order.get(ch) if c.first_order else None
        mb = meta_chain(c.title, c.canonical, ch, fo_tl.updates if fo_tl else [],
                        backend, raws, prev_ctx, next_ctx)
        return c, ch, mb

    results = parallel_map(work, units, concurrency=workers, desc="P2b meta (corpus)")
    by_movie: dict[_MovieCtx, dict] = {c: {} for c in todo}
    for c, ch, mb in results:
        by_movie[c][ch] = mb
    for c in todo:
        meta = meta_timelines(by_movie[c])
        try:
            save_meta(meta, c.rdir / ARTIFACTS["meta_beliefs"])
            if args.verify and hasattr(backend, "verify_meta_beliefs"):
                from verify import run_verify
                verified, rejects = run_verify(c.canonical, meta, backend,
                                               args.movie_concurrency)
                save_meta(verified, c.rdir / ARTIFACTS["meta_verified"])
                save_meta_rejects(rejects, c.rdir / ARTIFACTS["meta_rejects"])
            log.info("Phase 2b saved meta_beliefs: %s (%d chars)", c.title, len(by_movie[c]))
        except Exception as e:  # noqa: BLE001
            log.error("Phase 2b save FAILED %s: %s: %s", c.title, type(e).__name__, e)


def run_phasewise(paths: list[str], backend, args, model: str) -> int:
    """Phase-major corpus run: ALL Pass 1 → ALL Pass 2a → ALL Pass 2b, each a flat
    pool of independent units across every movie. Keeps the GPU batch full for the
    whole corpus (no per-movie drain/tail). See the section comment above."""
    slug = model_slug(args.backend, model)
    recap = resolve_recap(args.recap_summary)
    through = args.through_pass
    done_art = ARTIFACTS[_THROUGH_ARTIFACT[through]]

    ctxs: list[_MovieCtx] = []
    skipped = 0
    for path in paths:
        screenplay = load_screenplay_json(path)
        if args.limit_scenes is not None:
            screenplay["scenes"] = screenplay.get("scenes", [])[: args.limit_scenes]
        title = screenplay_title(screenplay)
        rdir = run_dir(args.output_dir, title, slug)
        if (rdir / done_art).exists() and not args.force:
            skipped += 1
            continue
        ctxs.append(_MovieCtx(path, screenplay, title, rdir, recap))
    if not ctxs:
        log.info("=== Corpus done: nothing to do (%d already complete) ===", skipped)
        return 0
    log.info("Phase-major corpus: %d movie(s) to run (%d already complete) | "
             "through=%s | flat pool bounded by max_inflight=%d",
             len(ctxs), skipped, through, args.max_inflight)

    _phase1_canonical(ctxs, backend, args)
    if through == "pass1":
        log.info("=== Corpus done: Pass 1 for %d movie(s) ===", len(ctxs))
        return 0

    _phase_roster(ctxs, backend, args)
    _phase2a(ctxs, backend, args)
    if through == "pass2a":
        for c in ctxs:
            _export_rationale(backend, c.title, c.rdir)
        log.info("=== Corpus done: through Pass 2a for %d movie(s) ===", len(ctxs))
        return 0

    _phase2b(ctxs, backend, args)
    for c in ctxs:
        _export_rationale(backend, c.title, c.rdir)
    log.info("=== Corpus done: through Pass 2b for %d movie(s) ===", len(ctxs))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the belief pipeline over MANY movies concurrently.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("paths", nargs="+",
                        help="Screenplay JSON files and/or directories to search.")
    parser.add_argument("--backend", choices=BACKENDS, default="qwen")
    parser.add_argument("--model", default=None, help="Model id (default per backend).")
    parser.add_argument("--output-dir", default=str(paths.BELIEFS_DIR),
                        help="Root for <film>/<model_slug>/ belief artifacts.")
    parser.add_argument("--through", dest="through_pass",
                        choices=["pass1", "pass2a", "pass2b"], default="pass2b")
    parser.add_argument("--limit-scenes", type=int, default=None)
    parser.add_argument("--limit-chars", type=int, default=None)
    parser.add_argument("--no-pass0", action="store_true",
                        help="Skip Pass 0 roster filtering.")
    parser.add_argument("--verify", action="store_true",
                        help="Pass V: semantically verify meta-beliefs (writes a "
                             "verified copy + rejects log per movie).")
    parser.add_argument("--recap", dest="recap_summary", default="No recap summary provided.")
    parser.add_argument("--max-inflight", type=int, default=default_concurrency("qwen"),
                        help="Global cap on concurrent server requests across all movies.")
    parser.add_argument("--schedule", choices=["phase", "movie"], default="phase",
                        help="phase (default): run ALL movies' Pass 1, then ALL Pass "
                             "2a, then ALL Pass 2b as ONE flat unit pool per phase, so "
                             "the GPU batch stays full across the whole corpus (no "
                             "per-movie drain/tail). Bounded only by --max-inflight; "
                             "--max-movies / --movie-concurrency / --per-character are "
                             "ignored. movie: legacy — each movie runs its full "
                             "pipeline and --max-movies of them overlap.")
    parser.add_argument("--max-movies", type=int, default=12,
                        help="(--schedule movie only) How many movies run concurrently.")
    parser.add_argument("--movie-concurrency", type=int, default=16,
                        help="Within-scene character fan-out per movie (the global "
                             "--max-inflight is the real ceiling).")
    parser.add_argument("--max-tokens", type=int, default=16384,
                        help="Generation cap for qwen THINKING calls (Pass 1 events, "
                             "Pass 2a/2b reasoning). Below ~16384 some scenes truncate "
                             "their <think> trace before answering (empty result); "
                             "short no-think extractive calls are capped tighter "
                             "automatically. Truncated answers are no longer cached.")
    parser.add_argument("--per-character", action="store_true",
                        help="Pass 2 schedule: one thread per character runs its whole "
                             "2a→2b chain (no per-scene barrier), so a SINGLE movie's "
                             "characters fill the GPU batch. Pair with --max-movies 1. "
                             "Identical output to the default scene-barrier schedule.")
    parser.add_argument("--force", action="store_true",
                        help="Re-run movies whose output already exists.")
    args = parser.parse_args()
    setup_logging("run_corpus")

    model = args.model or default_model(args.backend)
    movies = discover_movies(args.paths)
    if not movies:
        log.error("No screenplays found under: %s", ", ".join(args.paths))
        return 2

    backend = get_backend(args.backend, model, max_inflight=args.max_inflight,
                          max_tokens=args.max_tokens)
    log.info("Corpus: %d movies | backend=%s model=%s | schedule=%s max_movies=%d "
             "max_inflight=%d movie_concurrency=%d max_tokens=%d | through=%s",
             len(movies), args.backend, model, args.schedule, args.max_movies,
             args.max_inflight, args.movie_concurrency, args.max_tokens,
             args.through_pass)

    # Phase-major: one flat unit pool per phase across the whole corpus (default).
    if args.schedule == "phase":
        return run_phasewise(movies, backend, args, model)

    # Movie-major (legacy): each movie runs its full pipeline; --max-movies overlap.
    results: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.max_movies) as pool:
        futures = {pool.submit(_safe_run, m, backend, args, model): m for m in movies}
        for fut in as_completed(futures):
            title, status = fut.result()
            results.append((title, status))
            log.info("[%d/%d] %s -> %s", len(results), len(movies), title, status)

    ok = sum(1 for _, s in results if not s.startswith("FAILED"))
    failed = [t for t, s in results if s.startswith("FAILED")]
    log.info("=== Corpus done: %d/%d ok%s ===", ok, len(results),
             f"; failed: {', '.join(failed)}" if failed else "")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
