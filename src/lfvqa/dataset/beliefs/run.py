"""Centralized entry point — run the whole belief pipeline on one screenplay.

Runs Pass 1 → 2a → 2b (→ 3) in order on either backend, writing each artifact
into one run folder per (movie, model): `data/beliefs/<film>/<model_slug>/`.

    # OpenAI (default)
    lfvqa beliefs.run path/to/sinners-2025.json

    # Qwen (local vLLM server must be up)
    lfvqa beliefs.run path/to/sinners-2025.json --backend qwen

    # Just one pass (reads the prior passes' artifacts from the run folder)
    lfvqa beliefs.run path/to/sinners-2025.json --from pass2a --through pass2a

Passes are sequential between scenes and parallel across characters within a
scene (see `passes.py`). Every call is cached, so re-runs only touch new units;
`--limit-scenes` / `--limit-chars` keep dev runs cheap.
"""

from __future__ import annotations

import argparse
import sys

from .backend import get_backend
from .belief_io import (
    load_canonical, load_first_order, load_meta, load_roster, save_canonical,
    save_first_order, save_meta, save_meta_rejects,
    save_rationale, save_roster, save_roster_review,
)
from .cli import add_common_args, load_inputs, resolve_recap
from lfvqa.common.logging import get_logger, setup_logging
from .layout import ARTIFACTS
from .passes import run_pass1, run_pass2a, run_pass2b

log = get_logger("run_beliefs")


def resolve_roster(backend, *, film_title, screenplay_path, screenplay, rdir,
                   no_pass0=False, backend_name=""):
    """Pass 0: the kept-character name list (drops non-characters), or None to keep
    the full roster. Cached as ``roster.json``; built once via the backend's roster
    ops when present, else skipped (e.g. OpenAI) so the full resolved roster is used.
    Shared by the single-movie entry point and the corpus runner.
    """
    roster_path = rdir / ARTIFACTS["roster"]
    if roster_path.exists():
        return load_roster(roster_path).kept_names
    if no_pass0 or not hasattr(backend, "classify_salience"):
        log.info("Pass 0 skipped (%s); using the full resolved roster.",
                 "disabled" if no_pass0 else f"backend {backend_name} has no roster ops")
        return None
    from roster import build_roster
    roster_obj, review = build_roster(
        backend, film_title=film_title, screenplay_path=screenplay_path,
        screenplay=screenplay)
    save_roster(roster_obj, roster_path)
    if review:
        save_roster_review(review, rdir / ARTIFACTS["roster_review"])
    return roster_obj.kept_names


PASSES = ["pass1", "pass2a", "pass2b"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the character-belief pipeline (pass1 → 2a → 2b).",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    add_common_args(parser)
    parser.add_argument("--from", dest="from_pass", choices=PASSES, default="pass1",
                        help="First pass to run (default: pass1).")
    parser.add_argument("--through", dest="through_pass", choices=PASSES, default="pass2b",
                        help="Last pass to run (default: pass2b).")
    parser.add_argument("--no-pass0", action="store_true",
                        help="Skip Pass 0 roster filtering; use the full resolved roster.")
    parser.add_argument("--verify", action="store_true",
                        help="Pass V: semantically verify meta-beliefs (qwen); writes "
                             "a verified copy + a rejects log, leaving meta_beliefs.json intact.")
    args = parser.parse_args()
    setup_logging("run_beliefs")

    lo, hi = PASSES.index(args.from_pass), PASSES.index(args.through_pass)
    if lo > hi:
        log.error("--from %s is after --through %s", args.from_pass, args.through_pass)
        return 2

    def active(name: str) -> bool:
        return lo <= PASSES.index(name) <= hi

    screenplay, title, model, concurrency, rdir = load_inputs(args)
    recap = resolve_recap(args.recap_summary)
    backend = get_backend(args.backend, model)
    log.info("Film: %s | backend=%s model=%s | passes %s..%s | run dir: %s",
             title, args.backend, model, args.from_pass, args.through_pass, rdir)

    # ── Pass 1 ──
    if active("pass1"):
        canonical = run_pass1(screenplay, backend, concurrency, recap_summary=recap)
        save_canonical(canonical, rdir / ARTIFACTS["canonical"])
        log.info("Saved canonical timeline (%d scenes) -> %s",
                 len(canonical.scenes), rdir / ARTIFACTS["canonical"])
    elif hi >= PASSES.index("pass2a"):
        canonical = load_canonical(rdir / ARTIFACTS["canonical"])
    else:
        return 0

    # ── Pass 0: roster (who gets a timeline) — needed by 2a/2b ──
    if hi >= PASSES.index("pass2a"):
        kept = resolve_roster(backend, film_title=title,
                              screenplay_path=args.screenplay_path,
                              screenplay=screenplay, rdir=rdir,
                              no_pass0=args.no_pass0, backend_name=args.backend)
        if kept is not None:
            keep = set(kept)
            before = len(canonical.character_roster)
            canonical.character_roster = [n for n in canonical.character_roster if n in keep]
            log.info("Pass 0: roster %d -> %d kept (dropped non-characters)",
                     before, len(canonical.character_roster))

    # Dev: limit the roster used by 2a/2b (after pass1 has built/loaded it).
    if args.limit_chars is not None:
        canonical.character_roster = canonical.character_roster[: args.limit_chars]

    # ── Pass 2a ──
    if active("pass2a"):
        first_order = run_pass2a(canonical, screenplay, backend, concurrency,
                                 partial_path=rdir / ARTIFACTS["first_order"])
        save_first_order(first_order, rdir / ARTIFACTS["first_order"])
        log.info("Saved first-order beliefs (%d characters) -> %s",
                 len(first_order), rdir / ARTIFACTS["first_order"])
    elif hi >= PASSES.index("pass2b"):
        first_order = load_first_order(rdir / ARTIFACTS["first_order"])

    # ── Pass 2b ──
    if active("pass2b"):
        meta = run_pass2b(canonical, first_order, screenplay, backend, concurrency,
                          partial_path=rdir / ARTIFACTS["meta_beliefs"])
        save_meta(meta, rdir / ARTIFACTS["meta_beliefs"])
        log.info("Saved meta-beliefs (%d characters) -> %s",
                 len(meta), rdir / ARTIFACTS["meta_beliefs"])

    # ── Pass V (optional meta-belief verification, qwen) ──
    if args.verify and active("pass2b") and hasattr(backend, "verify_meta_beliefs"):
        from verify import run_verify
        verified, rejects = run_verify(canonical, meta, backend, concurrency)
        save_meta(verified, rdir / ARTIFACTS["meta_verified"])
        save_meta_rejects(rejects, rdir / ARTIFACTS["meta_rejects"])
        log.info("Pass V: verified meta-beliefs -> %s (%d dropped)",
                 rdir / ARTIFACTS["meta_verified"], len(rejects))

    # Harvested reasoning traces (qwen) -> rationale.json (candidate QA-trace seeds).
    if hasattr(backend, "pop_rationale"):
        rationale = backend.pop_rationale(title)
        if rationale:
            save_rationale(rationale, rdir / ARTIFACTS["rationale"])
            log.info("Saved %d rationale trace(s) -> %s",
                     len(rationale), rdir / ARTIFACTS["rationale"])

    log.info("=== Done (%s..%s) ===", args.from_pass, args.through_pass)
    return 0


if __name__ == "__main__":
    sys.exit(main())
