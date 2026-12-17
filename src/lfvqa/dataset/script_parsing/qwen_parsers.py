"""Regex parsers that turn Qwen natural-language output into schema objects.

The Qwen backend prompts the model for a strict PLAIN-TEXT block format (defined
in ``prompts/qwen/*_system.jinja``) instead of JSON, then parses the prose back
into the canonical Pydantic schemas (``schemas.py``). These functions are the
parse half of that path. They mirror the tolerant, section-split style used by
the belief extractor's Qwen pass-1 parsers.

Design rules for every parser here:
  * Be TOLERANT. Accept missing/extra whitespace, "(none)" sentinels, case
    drift in labels, and minor format wobble. Never raise on malformed input —
    return the best partial parse (an empty ``PageParse`` / a singleton-only
    ``CoreferenceResult`` in the worst case).
  * ``summarize_scene`` / ``describe_character`` need no parser: the model's
    (post-think-strip, stripped) text IS the answer.

Page-parse block format (one block per scene)::

    SCENE 1
    Continuation: no
    Heading: INT. KITCHEN - DAY
    Location: KITCHEN
    Time: DAY
    Characters: JOHN, MARY
    EVENTS:
    - DIRECTION: John pours coffee.
    - DIALOGUE | JOHN | quietly | Good morning.

An empty / non-screenplay page is the single line ``NO SCENES``.

Coref line format (one line per character group)::

    Alex Morgan <- ALEX, ALEX MORGAN, Morgan
    BAND <- BAND

The left side is the canonical name; the right side is every input alias in the
group (canonical included), matching ``CharacterGroup``'s expectation.
"""

from __future__ import annotations

import re

from .schemas import (
    CharacterGroup,
    CoreferenceResult,
    PageParse,
    ParsedEvent,
    ParsedScene,
)

# ──────────────────────────── thinking strip ────────────────────────────

# Local copy (the belief extractor's copy lives in a different package
# that is not importable from here). Keep behaviour identical.

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def strip_thinking(text: str) -> str:
    """Return the answer with Qwen ``<think>...</think>`` block(s) removed."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>")[0]
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned.strip()


# ──────────────────────────── shared helpers ────────────────────────────

# Sentinels the model may emit for an empty value.
_NONE_VALUES = {"", "(none)", "none", "n/a", "na", "-", "—", "–", "(blank)", "blank"}


def _is_none(value: str) -> bool:
    return value.strip().lower() in _NONE_VALUES


def _clean_value(value: str) -> str:
    """Normalise a single field value; map 'none'-like sentinels to ''."""
    v = value.strip()
    # Strip a surrounding pair of quotes the model sometimes adds.
    if len(v) >= 2 and v[0] in "\"'" and v[-1] == v[0]:
        v = v[1:-1].strip()
    return "" if _is_none(v) else v


def _parse_name_list(raw: str) -> list[str]:
    """Parse a comma-separated name list, dropping empty / 'none' sentinels."""
    s = raw.strip()
    if _is_none(s):
        return []
    out: list[str] = []
    for part in s.split(","):
        p = part.strip()
        # Strip surrounding quotes some models add per-item.
        if len(p) >= 2 and p[0] in "\"'" and p[-1] == p[0]:
            p = p[1:-1].strip()
        if p and not _is_none(p):
            out.append(p)
    return out


def _truthy(value: str) -> bool:
    """Interpret a Continuation value ('yes'/'no'/'true'/'1'/...) as bool."""
    v = value.strip().lower()
    return v in {"yes", "y", "true", "t", "1", "continuation", "continued"}


# ──────────────────────────── page parse ────────────────────────────

# A scene block starts with a "SCENE <n>" header line (case-insensitive,
# tolerant of leading bullet/numbering chars and trailing punctuation).
_SCENE_HEADER_RE = re.compile(r"(?im)^\s*#*\s*SCENE\b[^\n]*$")

# Field lines inside a scene block: "Label: value". Matched case-insensitively.
_FIELD_RE = re.compile(
    r"^\s*(Continuation|Heading|Location|Time(?:\s*of\s*day)?|Characters)\s*:\s*(.*)$",
    flags=re.IGNORECASE,
)

# An event line. Both "- DIRECTION: ..." and "- DIALOGUE | C | p | t".
# Leading bullet marker is optional and may be "-", "*", "•", or a number.
_EVENT_LINE_RE = re.compile(
    r"^\s*(?:[-*•]|\d+[.)])?\s*(DIRECTION|DIALOGUE)\b\s*[:|]?\s*(.*)$",
    flags=re.IGNORECASE,
)

# "NO SCENES" sentinel for an empty / non-screenplay page.
_NO_SCENES_RE = re.compile(r"^\s*NO\s+SCENES\b", flags=re.IGNORECASE)


def _parse_event_line(kind: str, rest: str) -> ParsedEvent | None:
    """Parse one event line's payload into a ParsedEvent (or None if empty)."""
    kind = kind.lower()
    if kind == "direction":
        # Anything after "DIRECTION:" / "DIRECTION" is the action text.
        text = rest.strip()
        # A stray leading ':' or '|' can survive the header regex; trim it.
        text = text.lstrip(":| ").strip()
        if not text:
            return None
        return ParsedEvent(type="direction", character="", parenthetical="", text=text)

    # dialogue: "<CHARACTER> | <parenthetical or -> | <text>" (pipe-separated).
    # Tolerate missing trailing fields and an accidental leading ':'. Split on
    # only the first two pipes so the spoken text keeps any pipes it contains
    # verbatim (don't strip whitespace around interior pipes in the text).
    payload = rest.strip().lstrip(":").strip()
    parts = payload.split("|", 2)
    character = _clean_value(parts[0]) if len(parts) >= 1 else ""
    parenthetical = _clean_value(parts[1]) if len(parts) >= 2 else ""
    text = parts[2].strip() if len(parts) >= 3 else ""
    # Drop voice tags like "(V.O.)"/"(O.S.)"/"(CONT'D)" left on the cue.
    character = re.sub(r"\s*\((?:V\.?O\.?|O\.?S\.?|O\.?C\.?|CONT'?D)\)\s*$", "",
                       character, flags=re.IGNORECASE).strip()
    if not character and not text:
        return None
    return ParsedEvent(
        type="dialogue",
        character=character,
        parenthetical=parenthetical,
        text=text,
    )


def _parse_scene_block(block: str) -> ParsedScene | None:
    """Parse one SCENE block's body (header line already consumed)."""
    continuation = False
    heading = ""
    location = ""
    time_of_day = ""
    characters: list[str] = []
    events: list[ParsedEvent] = []

    in_events = False
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        # The "EVENTS:" header flips us into event-collection mode.
        if re.match(r"^\s*#*\s*EVENTS\s*:?\s*$", line, flags=re.IGNORECASE):
            in_events = True
            continue

        if not in_events:
            m = _FIELD_RE.match(line)
            if m:
                label = m.group(1).strip().lower()
                value = m.group(2)
                if label == "continuation":
                    continuation = _truthy(value)
                elif label == "heading":
                    heading = _clean_value(value)
                elif label == "location":
                    location = _clean_value(value)
                elif label.startswith("time"):
                    time_of_day = _clean_value(value)
                elif label == "characters":
                    characters = _parse_name_list(value)
                continue
            # An event line can appear without an explicit EVENTS: header.
            em = _EVENT_LINE_RE.match(line)
            if em:
                in_events = True
                ev = _parse_event_line(em.group(1), em.group(2))
                if ev is not None:
                    events.append(ev)
            continue

        # In events mode: parse event lines, ignore anything else.
        em = _EVENT_LINE_RE.match(line)
        if em:
            ev = _parse_event_line(em.group(1), em.group(2))
            if ev is not None:
                events.append(ev)

    return ParsedScene(
        is_continuation_from_prev_page=continuation,
        heading=heading,
        location=location,
        time_of_day=time_of_day,
        characters=characters,
        events=events,
    )


def parse_page(text: str, page_number: int) -> PageParse:
    """Parse a Qwen page-parse response into a ``PageParse``.

    Tolerant of: ``NO SCENES`` (case-insensitive) -> empty scenes; missing
    fields; "(none)" sentinels; extra whitespace; bullet/number prefixes on
    event lines; dialogue lines with fewer than three pipe fields. Never raises
    — on a fully unparseable body it returns ``PageParse(scenes=[])``.

    Per the schema, only the FIRST scene on a page may be a continuation; we
    enforce that here so a model that mislabels a later scene cannot violate
    the invariant.
    """
    cleaned = (text or "").strip()
    if not cleaned or _NO_SCENES_RE.match(cleaned):
        return PageParse(page_number=page_number, scenes=[])

    # Split on SCENE-header lines. Text before the first header is preamble.
    headers = list(_SCENE_HEADER_RE.finditer(cleaned))
    scenes: list[ParsedScene] = []
    if not headers:
        # No SCENE header at all. If the body nonetheless has event lines,
        # treat the whole thing as one (continuation-ish) scene; otherwise
        # return empty rather than hallucinate.
        if _EVENT_LINE_RE.search(cleaned) or _FIELD_RE.search(cleaned):
            scene = _parse_scene_block(cleaned)
            if scene is not None:
                scenes.append(scene)
        return PageParse(page_number=page_number, scenes=scenes)

    for i, m in enumerate(headers):
        start = m.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(cleaned)
        block = cleaned[start:end]
        scene = _parse_scene_block(block)
        if scene is not None:
            scenes.append(scene)

    # Enforce the schema invariant: only the first scene can be a continuation.
    for idx, scene in enumerate(scenes):
        if idx != 0 and scene.is_continuation_from_prev_page:
            scene.is_continuation_from_prev_page = False

    return PageParse(page_number=page_number, scenes=scenes)


# ──────────────────────────── coref ────────────────────────────

# A group line: "<CANONICAL> <- <alias1>, <alias2>, ...".
# Tolerate the arrow being written as "<-", "<=", "←", or ":".
_GROUP_LINE_RE = re.compile(r"^(.*?)(?:<-|<=|←|⟵|:)\s*(.*)$")


def _norm(name: str) -> str:
    """Normalisation key for matching an alias to an input name.

    Case- and whitespace-insensitive; collapses internal runs of whitespace.
    Used only for de-dup / coverage bookkeeping, never for display.
    """
    return re.sub(r"\s+", " ", name.strip()).casefold()


def parse_coref(text: str, all_names: list[str]) -> CoreferenceResult:
    """Parse a Qwen coref response into a ``CoreferenceResult``.

    Used for every ``resolve_coref`` call — each chunked reduction round and the
    final merge alike.

    Guarantees EVERY name in ``all_names`` appears in exactly one group:
      * Aliases the model lists are matched back to the input names (by a
        case/whitespace-insensitive key) so the OUTPUT uses the exact input
        spelling, never the model's possibly-reworded alias.
      * Any input name the model dropped becomes its own singleton group.
      * An input name listed in two groups is kept only in the first; a model
        alias that matches no input name is ignored (we never invent names).

    Tolerant of: the arrow written as ``<-`` / ``<=`` / ``←`` / ``:``; bullet
    or numeric line prefixes; blank lines; "(none)" sentinels. Never raises.
    """
    cleaned = strip_thinking(text) if "<think>" in (text or "") else (text or "")
    cleaned = cleaned.strip()

    # Map normalised input name -> canonical (original) input spelling.
    by_norm: dict[str, str] = {}
    for name in all_names:
        key = _norm(name)
        if key and key not in by_norm:
            by_norm[key] = name

    assigned: set[str] = set()  # normalised input names already placed
    groups: list[CharacterGroup] = []

    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Drop a leading bullet / numbering marker.
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line)
        if not line:
            continue
        m = _GROUP_LINE_RE.match(line)
        if not m:
            # No arrow: treat the whole line as a single canonical token.
            left, right = line, line
        else:
            left, right = m.group(1), m.group(2)

        canonical_raw = _clean_value(left)
        alias_strs = _parse_name_list(right)

        # Resolve each alias string back to an input name; collect the ones
        # not yet assigned to a group.
        members: list[str] = []
        for alias in alias_strs:
            key = _norm(alias)
            input_name = by_norm.get(key)
            if input_name is None:
                continue  # model alias that matches no input name; skip
            if key in assigned:
                continue  # already placed in an earlier group
            assigned.add(key)
            members.append(input_name)

        if not members:
            continue

        # Pick a canonical name.
        ckey = _norm(canonical_raw)
        member_keys = {_norm(x) for x in members}
        if canonical_raw and ckey in member_keys:
            # The model's canonical is one of this group's members: use the
            # exact input spelling for it.
            canonical = by_norm.get(ckey, canonical_raw)
        elif canonical_raw and ckey in by_norm and ckey not in assigned:
            # The model's canonical maps to an input name not yet placed in any
            # group: adopt it as both canonical and a member (so it is not later
            # emitted as a stray singleton).
            canonical = by_norm[ckey]
            assigned.add(ckey)
            members.insert(0, canonical)
        elif canonical_raw:
            # Canonical doesn't map to an input name (e.g. model reworded it):
            # keep it as the display canonical but fall back to a member for the
            # alias list (canonical added below).
            canonical = canonical_raw
        else:
            canonical = members[0]

        # Ensure the canonical form is present in the aliases list.
        if all(_norm(canonical) != _norm(a) for a in members):
            members.insert(0, canonical)

        groups.append(CharacterGroup(canonical_name=canonical, aliases=members))

    # Any input name the model never placed -> its own singleton group.
    for name in all_names:
        key = _norm(name)
        if key and key not in assigned:
            assigned.add(key)
            groups.append(CharacterGroup(canonical_name=name, aliases=[name]))

    return CoreferenceResult(character_groups=groups)
