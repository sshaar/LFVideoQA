"""Text renderers that turn belief objects into prompt-ready prose.

The Qwen backend prompts in natural language, so it can't hand the model raw
JSON the way the OpenAI backend does — it renders the canonical schema objects
(`schemas.py`) into readable text blocks the model reads the same way it reads
everything else. Every renderer here reads the **canonical** field names
(`source_character`, `believed_by_c`, `prior_belief`, …) so it works on the
exact `model_dump()` of the shared Pydantic objects, regardless of which backend
produced them.

  render_canonical_events           Scene.canonical_events  -> numbered event list
  render_prior_first_order_history  list[FirstOrderUpdate]  -> per-scene history blocks
  render_first_order_update         one FirstOrderUpdate    -> compact block (Pass 2b input)
  render_meta_belief_history        list[MetaBeliefUpdate]  -> per-scene meta history blocks
"""

from __future__ import annotations

import os
import re

# Cap on the carried meta-belief state (Pass 2b). `render_meta_state` dedups but
# never forgets, so for a lead the list grows all film long — measured 157 items
# ≈ 2.2k words by scene 227 — and it is re-sent on every meta call, which is what
# makes the last scenes crawl. Past this many items we keep only the most RECENT and
# drop the oldest.
#
# NO cache-namespace bump is needed, which is the point: this only ever REMOVES text
# from a prompt. An answer cached from the full state was computed with strictly more
# context than we would send now, so reusing it is safe — only fresh calls see the
# trimmed state, and every existing entry stays valid.
_META_STATE_MAX_ITEMS = int(os.environ.get("BELIEF_META_STATE_MAX_ITEMS", "60"))

# The same cap for the Pass 2a belief state, and this is the one that pays: the
# belief list is re-sent on ALL THREE 2a calls (the body partial is included by
# call1/2/3), and call1 runs for every roster character on every scene. Measured on
# frankenstein-2025: 4.19M belief-state words shipped across 9,770 calls, vs 418k for
# 2b — ~10x. A lead reaches 188 beliefs (~2.6k words) by scene 227.
_BELIEF_STATE_MAX_ITEMS = int(os.environ.get("BELIEF_STATE_MAX_ITEMS", "60"))


def _capped_beliefs(beliefs: list[str]) -> tuple[list[str], int]:
    """The most recent ``_BELIEF_STATE_MAX_ITEMS`` beliefs, plus how many were cut.

    MUST be the single source of truth for the cut: ``render_belief_state`` numbers
    the beliefs it shows as [B1..Bk] and ``belief_tag_map`` resolves those tags back.
    If the two trimmed differently, a revision the model wrote as ``Prior: [B3]``
    would resolve to a DIFFERENT belief than the prompt showed it — silently
    corrupting the revision rather than failing.
    """
    dropped = max(0, len(beliefs) - _BELIEF_STATE_MAX_ITEMS)
    return (beliefs[-_BELIEF_STATE_MAX_ITEMS:] if dropped else beliefs), dropped


def render_canonical_events(events: list[dict]) -> str:
    """Render a scene's canonical events as a numbered list with IDs."""
    if not events:
        return "(no canonical events for this scene)"
    lines: list[str] = []
    for ev in events:
        eid = ev.get("event_id", "?")
        desc = (ev.get("description") or "").strip()
        ppl = ev.get("participants") or []
        wit = ev.get("witnesses") or []
        lines.append(f"{eid} — {desc}")
        lines.append(f"  participants: {', '.join(ppl) if ppl else '(none)'}")
        lines.append(f"  witnesses: {', '.join(wit) if wit else '(none)'}")
    return "\n".join(lines)


def _render_told(told: list[dict], indent: str) -> list[str]:
    out = []
    for t in told:
        prop = (t.get("proposition") or "").strip()
        src = (t.get("source_character") or "?").strip()
        bel = "believed" if t.get("believed_by_c") else "disbelieved"
        out.append(f'{indent}* "{prop}" — from {src} [{bel}]')
    return out


def _render_inferred(inferred: list[dict], indent: str) -> list[str]:
    out = []
    for inf in inferred:
        claim = (inf.get("claim") or "").strip()
        basis = ", ".join(inf.get("basis") or []) or "(none)"
        conf = (inf.get("confidence") or "?").strip()
        out.append(f"{indent}* {claim} [basis: {basis}] [{conf}]")
    return out


def _render_revisions(revisions: list[dict], indent: str) -> list[str]:
    out = []
    for r in revisions:
        prior = (r.get("prior_belief") or "").strip()
        new = (r.get("revised_to") or "").strip()
        trig = ", ".join(r.get("trigger_event_ids") or []) or "(none)"
        out.append(f'{indent}* "{prior}" → "{new}" [trigger: {trig}]')
    return out


def render_prior_first_order_history(updates_so_far: list[dict]) -> str:
    """Render every prior FirstOrderUpdate as text blocks.

    EVERY prior scene is rendered — `absent_unmentioned` scenes collapse to a
    single `Scene s_NNN [absent_unmentioned]` line (no body) so the prompt keeps
    a complete scene-by-scene record without ballooning. The most recent
    non-absent emotional_state is c's disposition coming INTO the current scene.
    """
    blocks: list[str] = []
    for upd in updates_so_far:
        sid = upd.get("scene_id", "?")
        presence = upd.get("presence", "?")
        if presence == "absent_unmentioned":
            blocks.append(f"Scene {sid} [absent_unmentioned]")
            continue
        wit = upd.get("witnessed_event_ids") or []
        emo = (upd.get("emotional_state") or "").strip()

        lines = [f"Scene {sid} [{presence}]"]
        lines.append(f"  Witnessed: {', '.join(wit) if wit else '(none)'}")

        told = upd.get("told") or []
        if told:
            lines.append("  Told:")
            lines.extend(_render_told(told, "    "))
        else:
            lines.append("  Told: (none)")

        inferred = upd.get("inferred") or []
        if inferred:
            lines.append("  Inferred:")
            lines.extend(_render_inferred(inferred, "    "))
        else:
            lines.append("  Inferred: (none)")

        false_beliefs = upd.get("false_beliefs_held") or []
        if false_beliefs:
            lines.append("  False beliefs held:")
            for fb in false_beliefs:
                lines.append(f"    * {fb}")
        else:
            lines.append("  False beliefs held: (none)")

        revisions = upd.get("revisions") or []
        if revisions:
            lines.append("  Revisions:")
            lines.extend(_render_revisions(revisions, "    "))
        else:
            lines.append("  Revisions: (none)")

        lines.append(f"  Emotional state: {emo or '(none recorded)'}")
        blocks.append("\n".join(lines))

    if not blocks:
        return "(no prior scenes — this is the first scene of the film)"
    return "\n\n".join(blocks)


def render_first_order_update(upd: dict | None) -> str:
    """Render c's FirstOrderUpdate for THIS scene as a compact block.

    This is Pass 2b's primary per-character input (what c witnessed, was told,
    inferred this scene). Returns a placeholder when no update is present.
    """
    if not upd:
        return "(no first-order update available for this character / scene)"
    presence = upd.get("presence", "?")
    wit = upd.get("witnessed_event_ids") or []
    emo = (upd.get("emotional_state") or "").strip() or "(none recorded)"

    lines = [f"Presence: {presence}",
             f"Witnessed: {', '.join(wit) if wit else '(none)'}"]

    told = upd.get("told") or []
    if told:
        lines.append("Told:")
        lines.extend(_render_told(told, "  "))
    else:
        lines.append("Told: (none)")

    inferred = upd.get("inferred") or []
    if inferred:
        lines.append("Inferred:")
        lines.extend(_render_inferred(inferred, "  "))
    else:
        lines.append("Inferred: (none)")

    false_beliefs = upd.get("false_beliefs_held") or []
    if false_beliefs:
        lines.append("False beliefs held:")
        for fb in false_beliefs:
            lines.append(f"  * {fb}")
    else:
        lines.append("False beliefs held: (none)")

    revisions = upd.get("revisions") or []
    if revisions:
        lines.append("Revisions:")
        lines.extend(_render_revisions(revisions, "  "))
    else:
        lines.append("Revisions: (none)")

    lines.append(f"Emotional state: {emo}")
    return "\n".join(lines)


def _current_first_order_state(
    updates: list[dict], checkpoint: dict | None = None,
) -> tuple[list[str], list[str], str]:
    """Collapse a character's prior updates into their CURRENT belief state.

    Returns (accepted_beliefs, active_false_beliefs, emotion):
      - accepted_beliefs: deduped, order-preserving union of inferred claims and
        believed `told` propositions, with revisions applied (the revised-away
        prior belief is dropped and the new one appended).
      - active_false_beliefs: the most recent present scene's false_beliefs_held
        (the model carries unresolved ones forward, so the latest set is current).
      - emotion: the most recent present scene's emotional_state.

    ``checkpoint`` (Pass 2a v5 belief consolidation) seeds the state: when given,
    ``updates`` are the scenes AFTER the checkpoint and the collapse starts from the
    checkpoint's beliefs/false_beliefs/emotion instead of empty. ``checkpoint=None``
    reproduces the original full-log behavior EXACTLY (v4 replay depends on this).
    """
    beliefs: list[str] = list(checkpoint["beliefs"]) if checkpoint else []

    def _add(b: str) -> None:
        b = (b or "").strip()
        if not b:
            return
        if b in beliefs:
            beliefs.remove(b)
        beliefs.append(b)

    false_beliefs: list[str] = list(checkpoint["false_beliefs"]) if checkpoint else []
    emotion = (checkpoint.get("emotional_state") or "") if checkpoint else ""
    for upd in updates:
        if upd.get("presence") == "absent_unmentioned":
            continue
        for t in upd.get("told") or []:
            if t.get("believed_by_c"):
                _add(t.get("proposition"))
        for inf in upd.get("inferred") or []:
            _add(inf.get("claim"))
        for r in upd.get("revisions") or []:
            prior = (r.get("prior_belief") or "").strip()
            if prior in beliefs:
                beliefs.remove(prior)
            _add(r.get("revised_to"))
        fb = upd.get("false_beliefs_held")
        if fb is not None:
            false_beliefs = [x for x in fb if (x or "").strip()]
        emo = (upd.get("emotional_state") or "").strip()
        if emo:
            emotion = emo
    return beliefs, false_beliefs, emotion


def render_belief_state(updates_so_far: list[dict], window: int = 2,
                        checkpoint: dict | None = None) -> str:
    """Compact carried-forward state + the last `window` scenes in full.

    Replaces threading the entire per-scene log (which grew linearly with scene
    index — too long for a 27B model). The compact head stays ~constant size and
    lists the beliefs the model can cite verbatim in a Revision; the window keeps
    recent provenance sharp.

    ``checkpoint`` (Pass 2a v5) further bounds the head: ``updates_so_far`` are then
    only the post-checkpoint scenes and the state is seeded from the checkpoint, so
    the belief list stops growing with film length. ``None`` = original behavior.
    """
    if not updates_so_far and not checkpoint:
        return "(no prior scenes — this is the first scene of the film)"
    beliefs, false_beliefs, emotion = _current_first_order_state(updates_so_far, checkpoint)
    beliefs, dropped = _capped_beliefs(beliefs)
    lines = ["BELIEF STATE COMING INTO THIS SCENE:",
             "(cite a belief's [Bk]/[Fk] tag when revising it)"]
    if dropped:
        # Say the list is partial: the model must not read absence as "never believed"
        # and re-infer an old belief as new.
        lines.append(f"({dropped} older belief(s) omitted — the list below is the "
                     f"{_BELIEF_STATE_MAX_ITEMS} most recent, not the complete set)")
    if beliefs:
        lines.append("- Currently believes:")
        lines.extend(f"    * [B{i}] {b}" for i, b in enumerate(beliefs, 1))
    else:
        lines.append("- Currently believes: (nothing recorded yet)")
    if false_beliefs:
        lines.append("- Active false beliefs:")
        lines.extend(f"    * [F{i}] {b}" for i, b in enumerate(false_beliefs, 1))
    else:
        lines.append("- Active false beliefs: (none)")
    lines.append(f"- Emotional state entering: {emotion or '(unknown)'}")
    k = min(window, len(updates_so_far))
    if k == 0:  # only reachable with a checkpoint and no scenes since it
        return f"{chr(10).join(lines)}\n\n(belief state just consolidated — no scenes since)"
    win = render_prior_first_order_history(updates_so_far[-k:])
    return f"{chr(10).join(lines)}\n\nLAST {k} SCENE(S) IN FULL:\n{win}"


def belief_tag_map(updates_so_far: list[dict],
                   checkpoint: dict | None = None) -> dict[str, str]:
    """Stable ``[Bk]``/``[Fk]`` tag -> belief text for the carried-forward state.

    Mirrors ``render_belief_state``'s ordering exactly, so a revision the model
    writes as ``Prior: [B3]`` resolves to the same belief the prompt showed it.
    Lets a 27B reference a prior belief by tag instead of copying it verbatim.
    Passes ``checkpoint`` through so tags resolve against the SAME seeded state the
    prompt rendered (Pass 2a v5); ``None`` reproduces the original behavior.
    """
    beliefs, false_beliefs, _ = _current_first_order_state(updates_so_far, checkpoint)
    beliefs, _dropped = _capped_beliefs(beliefs)  # same cut the prompt showed
    out: dict[str, str] = {f"B{i}": b for i, b in enumerate(beliefs, 1)}
    out.update({f"F{i}": b for i, b in enumerate(false_beliefs, 1)})
    return out


_TAG_RE = re.compile(r"^\s*\[?\s*([BF]\d+)\s*\]?\s*$", re.IGNORECASE)


def resolve_belief_tag(text: str, tag_map: dict[str, str]) -> str:
    """If ``text`` is just a ``[Bk]``/``[Fk]`` tag, return its belief; else ``text``.

    Defensive: applied to any field that might come back as a bare tag (a revision's
    Prior, a carried false belief) so a tag never leaks into the stored state.
    """
    if not text:
        return text
    m = _TAG_RE.match(text)
    if m:
        return tag_map.get(m.group(1).upper(), text)
    return text


def render_meta_belief_history(updates_so_far: list[dict]) -> str:
    """Render c's complete prior MetaBeliefUpdate history as text blocks.

    Scenes with an empty `new_or_changed` list collapse to a single
    `Scene s_NNN: (no new/changed meta-beliefs)` line so the prompt keeps the
    scene-by-scene record without bloat.
    """
    blocks: list[str] = []
    for upd in updates_so_far:
        sid = upd.get("scene_id", "?")
        items = upd.get("new_or_changed") or []
        if not items:
            blocks.append(f"Scene {sid}: (no new/changed meta-beliefs)")
            continue
        lines = [f"Scene {sid}:"]
        for it in items:
            about = (it.get("about") or "?").strip()
            claim = (it.get("claim") or "").strip()
            t = (it.get("type") or "?").strip()
            src = (it.get("source") or "?").strip()
            basis = ", ".join(it.get("basis") or []) or "(none)"
            conf = (it.get("confidence") or "?").strip()
            lines.append(f"  * About {about} [type: {t}]: {claim}")
            lines.append(f"    [source: {src}] [basis: {basis}] [{conf}]")
        blocks.append("\n".join(lines))
    if not blocks:
        return "(no prior scenes — this is the first scene of the film)"
    return "\n\n".join(blocks)


def render_meta_state(updates_so_far: list[dict], window: int = 2) -> str:
    """Compact set of meta-beliefs held so far + the last `window` scenes in full.

    The Pass 2b analogue of `render_belief_state`: dedup every prior
    `new_or_changed` item by (about, type, claim) so the model sees what it
    already believes about others' minds without re-reading every scene.

    The deduped list is capped at `_META_STATE_MAX_ITEMS`, keeping the most recent —
    otherwise it grows for the whole film and the late-scene prompts crawl. Dropping
    the OLDEST is the cheap heuristic: they are the least likely to be revised now,
    and a dropped item is not forgotten — it stays in `updates`, which is what the
    artifact and every downstream consumer read.
    """
    if not updates_so_far:
        return "(no prior scenes — this is the first scene of the film)"
    items: list[dict] = []
    seen: set[tuple] = set()
    for upd in updates_so_far:
        for it in upd.get("new_or_changed") or []:
            key = (it.get("about"), it.get("type"), (it.get("claim") or "").strip())
            if key in seen:
                continue
            seen.add(key)
            items.append(it)
    dropped = max(0, len(items) - _META_STATE_MAX_ITEMS)
    if dropped:
        items = items[-_META_STATE_MAX_ITEMS:]
    lines = ["META-BELIEFS HELD SO FAR (what this character already believes "
             "about others' minds):"]
    if dropped:
        # Tell the model the list is partial. Without this it reads absence as "never
        # believed" and re-emits an old meta-belief as new (the prompt's NOVELTY rule
        # keys off exactly this list).
        lines.append(f"  ({dropped} older meta-belief(s) omitted — this list is the "
                     f"{_META_STATE_MAX_ITEMS} most recent, not the complete set)")
    if items:
        for it in items:
            about = (it.get("about") or "?").strip()
            claim = (it.get("claim") or "").strip()
            t = (it.get("type") or "?").strip()
            lines.append(f"  * About {about} [{t}]: {claim}")
    else:
        lines.append("  (none yet)")
    k = min(window, len(updates_so_far))
    win = render_meta_belief_history(updates_so_far[-k:])
    return f"{chr(10).join(lines)}\n\nLAST {k} SCENE(S) IN FULL:\n{win}"
