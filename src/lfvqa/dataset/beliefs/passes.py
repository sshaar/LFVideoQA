"""Shared, backend-pluggable pass runners — the pipeline's control flow.

This is where the cross-scene dependency the user asked for lives:

  * Pass 1 (canonical) — scenes are independent, so they fan out concurrently.
  * Pass 2a / 2b — **sequential between scenes, parallel across characters within
    a scene.** Each scene is a strict barrier: we snapshot every character's
    accumulated history, fan the scene's characters out across a thread pool,
    collect their updates, append them to history, then move to the next scene.
    So scene s+1's prompts embed scene s's per-character updates.

The backends (`backend/`) only differ in prompt/call/parse; everything here is
identical regardless of `--backend`. One bad (character, scene) is caught and
replaced with an empty update so it never aborts a full-film run; every call is
cached, so re-runs resume for free.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .belief_io import save_first_order, save_meta
from lfvqa.common.concurrency import parallel_map
from lfvqa.common.logging import get_logger
from .rendering import _current_first_order_state
from .schemas import (
    BeliefCheckpoint, CanonicalTimeline, FirstOrderTimeline,
    FirstOrderUpdate, MetaBeliefTimeline, MetaBeliefUpdate, Presence, Scene,
)
from .screenplay import (
    bounded_target_set, extract_character_roster, scene_context, screenplay_title,
)

log = get_logger("passes")

# Pass 2a v5 belief-consolidation ("GC") thresholds — belief-count triggers, so the
# schedule is deterministic and a resumed run fires GC at the same scenes (its calls
# are cached). At the seam we consolidate the inherited v4 bloat aggressively; in
# steady state we let the leaner v5 state regrow to a higher bar before re-running.
_GC_SEAM_THRESHOLD = int(os.environ.get("BELIEF_GC_SEAM_THRESHOLD", "40"))
_GC_STEADY_THRESHOLD = int(os.environ.get("BELIEF_GC_STEADY_THRESHOLD", "60"))


# ──────────────────── helpers ────────────────────

def _raw_neighbor_ctx(raw_scenes: list[dict], i: int, offset: int) -> str:
    """Prev/next context for Pass 1, from the raw screenplay (no summaries yet)."""
    j = i + offset
    if j < 0 or j >= len(raw_scenes):
        return scene_context(None)
    return scene_context(raw_scenes[j])


def _canon_neighbor_ctx(scenes: list[Scene], raw_scenes: list[dict],
                        i: int, offset: int) -> str:
    """Prev/next context for Pass 2a/2b: raw scene fields + the canonical summary."""
    j = i + offset
    if j < 0 or j >= len(scenes):
        return scene_context(None)
    raw = raw_scenes[j] if j < len(raw_scenes) else {}
    return scene_context(raw, scenes[j].summary)


def _empty_first_order(scene_id: str) -> FirstOrderUpdate:
    return FirstOrderUpdate(
        scene_id=scene_id, presence=Presence.ABSENT_UNMENTIONED,
        witnessed_event_ids=[], told=[], inferred=[], false_beliefs_held=[],
        revisions=[], emotional_state="")


def _fo_timelines(
    history: dict[str, list[FirstOrderUpdate]],
    checkpoints: dict[str, list[BeliefCheckpoint]] | None = None,
) -> dict[str, FirstOrderTimeline]:
    checkpoints = checkpoints or {}
    return {c: FirstOrderTimeline(character_id=c, initial_beliefs=[], updates=upds,
                                  checkpoints=checkpoints.get(c, []))
            for c, upds in history.items()}


def _meta_timelines(history: dict[str, list[MetaBeliefUpdate]]) -> dict[str, MetaBeliefTimeline]:
    """Assemble timelines; each character's ``target_set`` is the set of minds it
    actually modeled across the film (the union of every update's ``about``)."""
    out: dict[str, MetaBeliefTimeline] = {}
    for c, upds in history.items():
        modeled = sorted({it.about for u in upds for it in u.new_or_changed})
        out[c] = MetaBeliefTimeline(character_id=c, target_set=modeled, updates=upds)
    return out


# ──────────────────── Pass 1 ────────────────────

def canonical_one_scene(*, title: str, roster: list[str], scenes: list[dict],
                        i: int, backend, recap_summary: str) -> Scene:
    """One Pass-1 scene's canonical extraction — the independent unit of fan-out.

    Guarded: a failed scene degrades to an empty canonical (no events) so a single
    bad scene never aborts the whole movie. Pass 1 otherwise has no per-call guard,
    so an unhandled error here (e.g. a context-length 400) would propagate up and
    kill the entire film — which is exactly how whole movies were lost before.
    """
    scene = scenes[i]
    n = scene.get("scene_number", i + 1)
    try:
        return backend.canonical_scene(
            film_title=title, character_roster=roster, scene=scene, scene_number=n,
            prev_ctx=_raw_neighbor_ctx(scenes, i, -1),
            next_ctx=_raw_neighbor_ctx(scenes, i, +1), recap_summary=recap_summary)
    except Exception as e:  # noqa: BLE001 — keep the movie alive
        log.error("canonical_scene FAILED %s scene#%s: %s: %s",
                  title, n, type(e).__name__, e)
        return Scene(scene_id=f"s_{n:03d}", location=scene.get("location") or "",
                     summary=(scene.get("summary") or "").strip(),
                     characters_present=scene.get("characters") or [],
                     canonical_events=[])


def run_pass1(screenplay: dict, backend, concurrency: int = 1,
              recap_summary: str = "No recap summary provided.") -> CanonicalTimeline:
    """Build the canonical timeline. Scenes are independent → concurrent."""
    title = screenplay_title(screenplay)
    roster = extract_character_roster(screenplay)
    scenes = screenplay.get("scenes", [])
    log.info("Pass 1: %d scenes, %d characters (concurrency=%d)",
             len(scenes), len(roster), concurrency)

    def work(item):
        i, _scene = item
        return canonical_one_scene(title=title, roster=roster, scenes=scenes, i=i,
                                   backend=backend, recap_summary=recap_summary)

    results = parallel_map(work, list(enumerate(scenes)),
                           concurrency=concurrency, desc="pass1 scenes")
    return CanonicalTimeline(film_title=title, character_roster=roster,
                             scenes=results, recap_events_unlocated=[])


# ──────────────────── Pass 2a ────────────────────

def _resolve_v5_seam(backend, title: str, roster: list[str],
                     scenes: list[Scene], seam_path: Path | None) -> int | None:
    """Locate the v4→v5 prompt seam: the scene index from which Pass 2a switches to
    the v5 prompt set. Scenes before it replay from the v4 cache; scenes at/after it
    run v5 (see PASS2A_V5_PLAN.md §3). This is what preserves the ~50%-cached v4
    corpus while letting new/uncached work use the improved v5 prompts.

    Returns an int index in ``[0, len(scenes)]`` (== len ⇒ whole movie is v4-cached,
    no v5 scenes), or ``None`` when the backend has no version concept (e.g. openai)
    — the runner then uses v4 for every scene.

    Resolution: a persisted ``pass2a_seam.json`` is authoritative (skip probing);
    otherwise probe the v4 cache scene-by-scene, stopping at the first scene whose
    Call-1 isn't cached for EVERY roster character, and persist that decision. The
    probe short-circuits at the first gap, so a mostly-uncached movie costs few
    reads; a fully-cached one pays one roster-sized sweep, then the seam file.
    """
    if not hasattr(backend, "first_order_prefix_cached"):
        return None  # backend has a single prompt/namespace; no seam
    n = len(scenes)

    if seam_path is not None and seam_path.exists():
        try:
            sid = json.loads(seam_path.read_text()).get("v5_from_scene")
        except (OSError, ValueError):
            log.warning("Pass 2a: unreadable seam file %s; re-detecting", seam_path)
        else:
            if sid is None:
                log.info("Pass 2a: seam file says whole movie is v4 (no v5 scenes)")
                return n
            for i, sc in enumerate(scenes):
                if sc.scene_id == sid:
                    log.info("Pass 2a: v5 seam loaded → v5 from %s (scene %d/%d)",
                             sid, i + 1, n)
                    return i
            log.warning("Pass 2a: seam scene %s not in timeline; re-detecting", sid)

    seam = n
    for i, sc in enumerate(scenes):
        if not all(backend.first_order_prefix_cached(
                film_title=title, character=c, scene_id=sc.scene_id,
                prompt_version="v4") for c in roster):
            seam = i
            break

    if seam_path is not None:
        seam_sid = None if seam >= n else scenes[seam].scene_id
        try:
            seam_path.parent.mkdir(parents=True, exist_ok=True)
            seam_path.write_text(json.dumps({"v5_from_scene": seam_sid}))
        except OSError as e:  # noqa: BLE001 — non-fatal; re-detect next run
            log.warning("Pass 2a: could not write seam file %s: %s", seam_path, e)

    if seam >= n:
        log.info("Pass 2a: whole movie v4-cached → no v5 scenes")
    else:
        log.info("Pass 2a: v5 seam → v5 from %s (scene %d/%d); %d scene(s) replay v4",
                 scenes[seam].scene_id, seam + 1, n, seam)
    return seam


def run_pass2a(canonical: CanonicalTimeline, screenplay: dict, backend,
               concurrency: int = 1,
               partial_path: Path | None = None) -> dict[str, FirstOrderTimeline]:
    """First-order beliefs: sequential scenes, parallel characters per scene."""
    title = canonical.film_title
    roster = canonical.character_roster
    scenes = canonical.scenes
    raw_scenes = screenplay.get("scenes", [])
    history: dict[str, list[FirstOrderUpdate]] = {c: [] for c in roster}
    seam_path = (partial_path.parent / "pass2a_seam.json"
                 if partial_path is not None else None)
    v5_from = _resolve_v5_seam(backend, title, roster, scenes, seam_path)
    # v5 belief consolidation state (per character): the latest checkpoint (a dict
    # for the renderer, or None) and how many updates it summarizes (so the belief
    # state is checkpoint + history[c][ckpt_pos:]). `checkpoints_out` accumulates the
    # persisted snapshots. v4 leaves these untouched (ckpt=None, pos=0 ⇒ full history).
    ckpt: dict[str, dict | None] = {c: None for c in roster}
    ckpt_pos: dict[str, int] = {c: 0 for c in roster}
    checkpoints_out: dict[str, list[BeliefCheckpoint]] = {c: [] for c in roster}
    gc_on = hasattr(backend, "consolidate_beliefs")
    log.info("Pass 2a: %d scenes × %d characters (concurrency=%d/scene)",
             len(scenes), len(roster), concurrency)

    def _maybe_consolidate(c, sc, i):
        """v5 GC: if c's incoming belief count exceeds the threshold, replace their
        carried state with a consolidated checkpoint. Mutates ckpt/ckpt_pos for c
        (safe — one thread per character). Returns c's post-checkpoint slice."""
        post = history[c][ckpt_pos[c]:]
        if not gc_on:
            return post
        beliefs, false_beliefs, emotion = _current_first_order_state(
            [u.model_dump() for u in post], ckpt[c])
        threshold = _GC_SEAM_THRESHOLD if i == v5_from else _GC_STEADY_THRESHOLD
        if len(beliefs) <= threshold:
            return post
        new_beliefs, new_false = backend.consolidate_beliefs(
            film_title=title, character=c, scene_id=sc.scene_id,
            beliefs=beliefs, false_beliefs=false_beliefs, prompt_version="v5")
        ckpt[c] = {"beliefs": new_beliefs, "false_beliefs": new_false,
                   "emotional_state": emotion}
        ckpt_pos[c] = i  # every update through scene i-1 is now summarized
        checkpoints_out[c].append(BeliefCheckpoint(
            scene_id=sc.scene_id, beliefs=new_beliefs, false_beliefs=new_false,
            emotional_state=emotion))
        log.info("Pass 2a: consolidated %s @ %s (%d → %d beliefs)",
                 c, sc.scene_id, len(beliefs), len(new_beliefs))
        return history[c][ckpt_pos[c]:]  # == [] right after a checkpoint

    for i, sc in enumerate(scenes):
        raw = raw_scenes[i] if i < len(raw_scenes) else {}
        prev_ctx = _canon_neighbor_ctx(scenes, raw_scenes, i, -1)
        next_ctx = _canon_neighbor_ctx(scenes, raw_scenes, i, +1)
        version = "v4" if (v5_from is None or i < v5_from) else "v5"

        def work(c, _sc=sc, _raw=raw, _prev=prev_ctx, _next=next_ctx, _ver=version, _i=i):
            try:
                post = (_maybe_consolidate(c, _sc, _i) if _ver == "v5"
                        else history[c])
                return backend.first_order_update(
                    film_title=title, character=c, scene_canonical=_sc,
                    scene_raw=_raw, prev_ctx=_prev, next_ctx=_next,
                    prior_history=post, prompt_version=_ver, checkpoint=ckpt[c])
            except Exception as e:  # noqa: BLE001 — keep the film alive
                log.error("first_order_update FAILED for %s %s: %s: %s",
                          c, _sc.scene_id, type(e).__name__, e)
                return _empty_first_order(_sc.scene_id)

        updates = parallel_map(work, roster, concurrency=concurrency,
                               desc=f"2a {sc.scene_id}")
        for c, upd in zip(roster, updates):
            history[c].append(upd)
        if partial_path is not None:
            save_first_order(_fo_timelines(history, checkpoints_out), partial_path)

    return _fo_timelines(history, checkpoints_out)


# ──────────────────── Pass 2b ────────────────────

def run_pass2b(canonical: CanonicalTimeline,
               first_order: dict[str, FirstOrderTimeline], screenplay: dict,
               backend, concurrency: int = 1,
               partial_path: Path | None = None) -> dict[str, MetaBeliefTimeline]:
    """Meta-beliefs: sequential scenes, parallel characters per scene."""
    title = canonical.film_title
    roster = canonical.character_roster
    scenes = canonical.scenes
    raw_scenes = screenplay.get("scenes", [])
    fo_by_char_scene = {
        c: {u.scene_id: u for u in first_order[c].updates}
        for c in first_order
    }
    history: dict[str, list[MetaBeliefUpdate]] = {c: [] for c in roster}
    log.info("Pass 2b: %d scenes × %d characters (bounded targets; concurrency=%d/scene)",
             len(scenes), len(roster), concurrency)

    for i, sc in enumerate(scenes):
        raw = raw_scenes[i] if i < len(raw_scenes) else {}
        prev_ctx = _canon_neighbor_ctx(scenes, raw_scenes, i, -1)
        next_ctx = _canon_neighbor_ctx(scenes, raw_scenes, i, +1)
        scene_present = set(sc.characters_present)
        prev_present = set(scenes[i - 1].characters_present) if i > 0 else set()

        def work(c, _sc=sc, _raw=raw, _prev=prev_ctx, _next=next_ctx,
                 _present=scene_present, _prevp=prev_present):
            c_upd = fo_by_char_scene.get(c, {}).get(_sc.scene_id) \
                or _empty_first_order(_sc.scene_id)
            # Lossless skip: an absent character experienced nothing this scene, so
            # there is no first-order material to ground a new meta-belief on.
            if c_upd.presence == Presence.ABSENT_UNMENTIONED:
                return MetaBeliefUpdate(scene_id=_sc.scene_id, new_or_changed=[])
            carried = {it.about for u in history[c] for it in u.new_or_changed}
            tset = bounded_target_set(c, roster, _present, _prevp, carried)
            if not tset:
                return MetaBeliefUpdate(scene_id=_sc.scene_id, new_or_changed=[])
            try:
                return backend.meta_belief_update(
                    film_title=title, character=c, target_set=tset,
                    scene_canonical=_sc, scene_raw=_raw,
                    c_first_order_update=c_upd, prev_ctx=_prev, next_ctx=_next,
                    prior_history=history[c])
            except Exception as e:  # noqa: BLE001
                log.error("meta_belief_update FAILED for %s %s: %s: %s",
                          c, _sc.scene_id, type(e).__name__, e)
                return MetaBeliefUpdate(scene_id=_sc.scene_id, new_or_changed=[])

        updates = parallel_map(work, roster, concurrency=concurrency,
                               desc=f"2b {sc.scene_id}")
        for c, upd in zip(roster, updates):
            history[c].append(upd)
        if partial_path is not None:
            save_meta(_meta_timelines(history), partial_path)

    return _meta_timelines(history)


# ──────────── Pass 2 transposed: per-character chains ────────────

# Public assembly wrappers so the corpus phase-scheduler (run_corpus.py) can turn
# its collected per-character chains into the same timeline objects the runners do.
def first_order_timelines(history: dict[str, list[FirstOrderUpdate]]
                          ) -> dict[str, FirstOrderTimeline]:
    return _fo_timelines(history)


def meta_timelines(history: dict[str, list[MetaBeliefUpdate]]
                   ) -> dict[str, MetaBeliefTimeline]:
    return _meta_timelines(history)


def scene_ctx_arrays(canonical: CanonicalTimeline, screenplay: dict):
    """Per-scene ``(raw, prev_ctx, next_ctx)`` for Pass 2, computed ONCE per movie
    and reused across every character's chain (the neighbor context is the same for
    all characters, so this avoids re-rendering it per character)."""
    scenes = canonical.scenes
    raw_scenes = screenplay.get("scenes", [])
    raws = [raw_scenes[i] if i < len(raw_scenes) else {} for i in range(len(scenes))]
    prev_ctx = [_canon_neighbor_ctx(scenes, raw_scenes, i, -1) for i in range(len(scenes))]
    next_ctx = [_canon_neighbor_ctx(scenes, raw_scenes, i, +1) for i in range(len(scenes))]
    return raws, prev_ctx, next_ctx


def first_order_chain(title: str, canonical: CanonicalTimeline, character: str,
                      backend, raws, prev_ctx, next_ctx) -> list[FirstOrderUpdate]:
    """One character's entire first-order (2a) chain across every scene, in order.

    Reads only this character's own accumulating history plus the shared Pass-1
    canonical — characters never read each other's belief state, so this is
    identical in result to the scene-barrier schedule (``run_pass2a``); it just
    walks the timeline per-character. This is the independent unit the per-character
    and corpus-phase schedulers fan out.
    """
    fo: list[FirstOrderUpdate] = []
    for i, sc in enumerate(canonical.scenes):
        try:
            upd = backend.first_order_update(
                film_title=title, character=character, scene_canonical=sc,
                scene_raw=raws[i], prev_ctx=prev_ctx[i], next_ctx=next_ctx[i],
                prior_history=fo)
        except Exception as e:  # noqa: BLE001 — one bad character never aborts the film
            log.error("first_order_update FAILED for %s %s: %s: %s",
                      character, sc.scene_id, type(e).__name__, e)
            upd = _empty_first_order(sc.scene_id)
        fo.append(upd)
    return fo


def meta_chain(title: str, canonical: CanonicalTimeline, character: str,
               fo_updates: list[FirstOrderUpdate], backend,
               raws, prev_ctx, next_ctx) -> list[MetaBeliefUpdate]:
    """One character's entire meta-belief (2b) chain across every scene, in order.

    Same lossless skip + bounded-target logic as ``run_pass2b``, walked
    per-character. Uses only this character's own 2a result and meta history plus
    canonical presence/roster, so it matches the scene-barrier schedule's output.
    """
    scenes = canonical.scenes
    roster = canonical.character_roster
    fo_by_scene = {u.scene_id: u for u in fo_updates}
    meta: list[MetaBeliefUpdate] = []
    for i, sc in enumerate(scenes):
        present = set(sc.characters_present)
        prevp = set(scenes[i - 1].characters_present) if i > 0 else set()
        c_upd = fo_by_scene.get(sc.scene_id) or _empty_first_order(sc.scene_id)
        if c_upd.presence == Presence.ABSENT_UNMENTIONED:
            meta.append(MetaBeliefUpdate(scene_id=sc.scene_id, new_or_changed=[]))
            continue
        carried = {it.about for u in meta for it in u.new_or_changed}
        tset = bounded_target_set(character, roster, present, prevp, carried)
        if not tset:
            meta.append(MetaBeliefUpdate(scene_id=sc.scene_id, new_or_changed=[]))
            continue
        try:
            upd = backend.meta_belief_update(
                film_title=title, character=character, target_set=tset,
                scene_canonical=sc, scene_raw=raws[i],
                c_first_order_update=c_upd, prev_ctx=prev_ctx[i],
                next_ctx=next_ctx[i], prior_history=meta)
        except Exception as e:  # noqa: BLE001
            log.error("meta_belief_update FAILED for %s %s: %s: %s",
                      character, sc.scene_id, type(e).__name__, e)
            upd = MetaBeliefUpdate(scene_id=sc.scene_id, new_or_changed=[])
        meta.append(upd)
    return meta


def run_pass2_per_character(
        canonical: CanonicalTimeline, screenplay: dict, backend,
        concurrency: int = 1, through: str = "pass2b",
) -> tuple[dict[str, FirstOrderTimeline], dict[str, MetaBeliefTimeline] | None]:
    """Transposed Pass 2: one thread per character runs that character's WHOLE
    first-order chain (2a) and then meta chain (2b) across every scene, in scene
    order — instead of the scene-barrier schedule (sequential scenes, parallel
    characters within a scene; see ``run_pass2a`` / ``run_pass2b``).

    Correctness is identical. A character's 2a update reads only its own prior
    history plus the shared Pass-1 canonical; its 2b update reads only its own 2a
    result for that scene, its own meta history, and canonical presence/roster
    (``bounded_target_set``). Characters never read each other's belief state, so
    removing the per-scene barrier changes execution order, not results. Every call
    is cached by the same key, so this is resume-compatible with scene-barrier runs.

    Why: with ONE movie in flight, the scene barrier drains the GPU batch at every
    scene (only that scene's present characters run, then all wait). Here every
    ``roster`` character streams its own sequential chain at once, so a single
    movie keeps the batch full. Cross-character concurrency is ``concurrency``
    threads (and the backend's global in-flight semaphore is the real ceiling).
    """
    title = canonical.film_title
    roster = canonical.character_roster
    scenes = canonical.scenes
    want_meta = through == "pass2b"

    # Per-scene neighbor context + raw scene are shared, read-only — compute once.
    raws, prev_ctx, next_ctx = scene_ctx_arrays(canonical, screenplay)

    log.info("Pass 2 (per-character): %d scenes × %d characters "
             "(through=%s; %d character chains concurrent)",
             len(scenes), len(roster), through, concurrency)

    def char_chain(c):
        fo = first_order_chain(title, canonical, c, backend, raws, prev_ctx, next_ctx)
        if not want_meta:
            return c, fo, None
        meta = meta_chain(title, canonical, c, fo, backend, raws, prev_ctx, next_ctx)
        return c, fo, meta

    results = parallel_map(char_chain, roster, concurrency=concurrency,
                           desc="pass2 per-character")
    first_order = _fo_timelines({c: fo for c, fo, _ in results})
    if not want_meta:
        return first_order, None
    meta = _meta_timelines({c: mb for c, _, mb in results})
    return first_order, meta
