"""Regex parsers: Qwen natural-language output -> schema-ready dicts.

The Qwen backend prompts in strict, regex-friendly PLAIN-TEXT formats (the
`prompts/qwen/*_system.jinja` templates spell them out) and these functions turn
that prose back into dicts that assemble into the canonical `schemas.py` objects.
They emit the canonical field names directly (`source_character`,
`believed_by_c`, `prior_belief`, …) so the backend only has to fill in the
scene-level fields it owns (`scene_id`, `type`).

Also houses `strip_thinking` / `extract_thinking`, which split a Qwen3.5 response
into its answer and its `<think>...</think>` reasoning trace.

  parse_events            Pass 1   EVENT blocks            -> [{description, participants, witnesses}]
  parse_presence          Pass 2a  two-line presence       -> {presence, witnessed_event_ids}
  parse_first_order        Pass 2a  4-section block         -> {told, inferred, false_beliefs_held, revisions}
  parse_emotional          Pass 2a  one-line phrase         -> str
  parse_meta_beliefs       Pass 2b  meta-belief items       -> [{about, claim, source, basis, confidence}]
"""

from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)


# ──────────────────── thinking split ────────────────────

def strip_thinking(text: str) -> str:
    """Return the answer with Qwen3.5 ``<think>...</think>`` block(s) removed."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>")[0]
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned.strip()


def extract_thinking(text: str) -> str:
    """Return the content INSIDE the first ``<think>...</think>`` block.

    Empty string if none. If the close tag is missing (truncated), returns
    everything after the open tag.
    """
    m = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    if "<think>" in text:
        return text.split("<think>", 1)[1].strip()
    return ""


# ──────────────────── sentinels / small utilities ────────────────────

NONE_VALUES: set[str] = {"", "(none)", "none", "n/a", "na", "-", "—", "–"}

_VALID_PRESENCE = {"on_screen", "offscreen_aware", "offscreen_unaware",
                   "absent_unmentioned"}
_VALID_CONFIDENCE = {"high", "medium", "low"}
VALID_SOURCES: set[str] = {
    "shared_witnessing", "observed_d_told", "observed_d_behavior",
    "c_told_d", "d_absence", "shared_prior_context",
}
VALID_META_TYPES: set[str] = {
    "first_order_about_d", "about_self", "about_third_party",
}

_EVENT_ID_RE = re.compile(r"^e_\d+_\d+$", re.IGNORECASE)
_SCENE_ID_RE = re.compile(r"^s_\d+$", re.IGNORECASE)


def normalize_meta_type(raw: str) -> str:
    """Map a model-written Type label to a canonical MetaBeliefType value.

    Tolerant of spacing/casing/hyphens; falls back to ``first_order_about_d``
    (the most generic) when unrecognized so the item is kept, not dropped — the
    grounding gate, not the type, decides inclusion.
    """
    v = (raw or "").strip().lower().rstrip(".").replace(" ", "_").replace("-", "_")
    if v in VALID_META_TYPES:
        return v
    if "self" in v:
        return "about_self"
    if "third" in v:
        return "about_third_party"
    return "first_order_about_d"


def is_grounded(basis: list[str], valid_event_ids: set[str]) -> bool:
    """Grounding gate for training-data precision.

    An item is grounded iff its basis is non-empty AND, if it cites any
    ``e_*``-shaped event id, at least one of those resolves to a real event id
    of the current scene. Scene ids (``s_*``) and free-text belief references are
    accepted as-is (they can't be cheaply validated here). Empty basis or a basis
    consisting solely of hallucinated event ids -> not grounded (drop).
    """
    toks = [t.strip() for t in (basis or []) if t and t.strip()]
    if not toks:
        return False
    event_toks = [t for t in toks if _EVENT_ID_RE.match(t)]
    if event_toks and not any(t in valid_event_ids for t in event_toks):
        return False
    return True


def revision_grounded(trigger_event_ids: list[str], valid_event_ids: set[str]) -> bool:
    """Lenient grounding for revisions: keep unless the cited ``e_*`` ids ALL fail.

    A revision legitimately may have a non-event trigger (a scene_id or a prior
    belief reference), so empty / non-event triggers pass; only a wholly
    hallucinated set of event ids is dropped.
    """
    eids = [t for t in (trigger_event_ids or []) if _EVENT_ID_RE.match(t)]
    return not (eids and not any(t in valid_event_ids for t in eids))


def parse_id_list(raw: str) -> list[str]:
    """Parse comma-separated IDs, dropping '(none)' / empty entries."""
    s = (raw or "").strip()
    if s.lower() in NONE_VALUES:
        return []
    out: list[str] = []
    for p in s.split(","):
        p = p.strip().strip(".;")
        if p and p.lower() not in NONE_VALUES:
            out.append(p)
    return out


def _split_items(body: str) -> list[str]:
    """Split a section body into items starting with a leading ``-`` line.

    ``(none)`` sentinels return an empty list; subsequent indented lines belong
    to the same item.
    """
    body = body.strip()
    if not body or body.lower() in NONE_VALUES:
        return []
    items: list[str] = []
    current: list[str] = []
    for line in body.splitlines():
        if re.match(r"^\s*-\s", line) or re.match(r"^\s*-\s*$", line):
            if current:
                items.append("\n".join(current).strip())
            current = [line.lstrip().lstrip("-").lstrip()]
        else:
            if current:
                current.append(line)
            # else: drop leading garbage before the first bullet
    if current:
        joined = "\n".join(current).strip()
        if joined:
            items.append(joined)
    return [it for it in items if it.lower() not in NONE_VALUES]


def _fields_from_item(item: str, allowed: list[str]) -> dict[str, str]:
    """Extract ``Label: value`` fields (multi-line values supported)."""
    fields: dict[str, str] = {}
    current_key: str | None = None
    current_val: list[str] = []
    label_re = re.compile(
        r"^\s*(" + "|".join(re.escape(a) for a in allowed) + r")\s*:\s*(.*)$",
        flags=re.IGNORECASE,
    )
    for line in item.splitlines():
        m = label_re.match(line)
        if m:
            if current_key is not None:
                fields[current_key] = "\n".join(current_val).strip()
            current_key = m.group(1).lower()
            current_val = [m.group(2)]
        elif current_key is not None:
            current_val.append(line)
    if current_key is not None:
        fields[current_key] = "\n".join(current_val).strip()
    return fields


# ──────────────────── Pass 1: canonical events ────────────────────

def _parse_event_block(block: str) -> dict | None:
    f = _fields_from_item(block, ["Description", "Participants", "Witnesses"])
    description = f.get("description", "").strip()
    if not description:
        return None
    return {
        "description": description,
        "participants": parse_id_list(f.get("participants", "")),
        "witnesses": parse_id_list(f.get("witnesses", "")),
    }


def parse_events(text: str) -> list[dict]:
    """Parse the model's per-scene EVENT-block output into event dicts.

    The runner stamps `event_id` (`e_{scene}_{n}`) and `recap_grounded`.
    Returns [] for the explicit `NO EVENTS` sentinel or empty output.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if re.match(r"^\s*NO\s+EVENTS\b", cleaned, flags=re.IGNORECASE):
        return []
    # Split on "EVENT <n>" headers; anything before the first is preamble.
    blocks = re.split(r"(?im)^\s*EVENT\s+\d+\s*$", cleaned)
    events: list[dict] = []
    for block in blocks[1:]:
        block = block.strip()
        if not block:
            continue
        ev = _parse_event_block(block)
        if ev is not None:
            events.append(ev)
    return events


# ──────────────────── Pass 2a: presence + witnessed ────────────────────

def parse_presence(text: str) -> dict:
    """Parse Call 1 output -> ``{presence, witnessed_event_ids}``.

    Tolerant of mixed case / extra preamble; defaults to `absent_unmentioned`
    with an empty witnessed list if neither line parses.
    """
    presence = "absent_unmentioned"
    witnessed: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^\s*Presence\s*:\s*(.+)$", line, flags=re.IGNORECASE)
        if m:
            val = m.group(1).strip().strip(".").lower()
            val = val.replace(" ", "_").replace("-", "_")
            if val in _VALID_PRESENCE:
                presence = val
            continue
        m = re.match(r"^\s*Witnessed(?:\s+event(?:\s+IDs?)?)?\s*:\s*(.*)$",
                     line, flags=re.IGNORECASE)
        if m:
            witnessed = parse_id_list(m.group(1))
    return {"presence": presence, "witnessed_event_ids": witnessed}


# ──────────────────── Pass 2a: told / inferred / false beliefs / revisions ────────

def _split_call2_sections(text: str) -> dict[str, str]:
    headers = ["TOLD", "INFERRED", "FALSE BELIEFS HELD", "REVISIONS"]
    header_re = re.compile(
        r"(?im)^\s*(" + "|".join(re.escape(h) for h in headers) + r")\s*:?\s*$"
    )
    out: dict[str, str] = {}
    matches = list(header_re.finditer(text))
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        out[m.group(1).lower()] = text[start:end].strip()
    return out


def _parse_told_item(item: str) -> dict | None:
    f = _fields_from_item(item, ["Proposition", "Source", "Believed"])
    prop = f.get("proposition", "").strip()
    if not prop:
        prop = item.strip()
        if not prop or prop.lower() in NONE_VALUES:
            return None
    src = f.get("source", "").strip() or "?"
    bel_raw = f.get("believed", "").strip().lower().rstrip(".")
    believed = bel_raw in {"yes", "true", "y", "believed"}
    return {"proposition": prop, "source_character": src, "believed_by_c": believed}


def _parse_inferred_item(item: str) -> dict | None:
    f = _fields_from_item(item, ["Claim", "Basis", "Confidence"])
    claim = f.get("claim", "").strip()
    if not claim:
        return None
    conf = f.get("confidence", "").strip().lower().rstrip(".")
    if conf not in _VALID_CONFIDENCE:
        conf = "low"
    return {"claim": claim, "basis": parse_id_list(f.get("basis", "")),
            "confidence": conf}


def _parse_revision_item(item: str) -> dict | None:
    f = _fields_from_item(item, ["Prior", "Revised to", "Revised_to",
                                 "Revised", "Trigger"])
    prior = f.get("prior", "").strip().strip('"')
    revised = (f.get("revised to") or f.get("revised_to") or
               f.get("revised") or "").strip().strip('"')
    if not prior or not revised:
        return None
    return {"prior_belief": prior, "revised_to": revised,
            "trigger_event_ids": parse_id_list(f.get("trigger", ""))}


def parse_first_order(text: str) -> dict:
    """Parse Call 2 output -> ``{told, inferred, false_beliefs_held, revisions}``."""
    sections = _split_call2_sections(text)

    told = [t for t in (_parse_told_item(it)
                        for it in _split_items(sections.get("told", "")))
            if t is not None]
    inferred = [i for i in (_parse_inferred_item(it)
                            for it in _split_items(sections.get("inferred", "")))
                if i is not None]
    fb_items = _split_items(sections.get("false beliefs held", ""))
    false_beliefs = [it.strip().strip('"').strip() for it in fb_items
                     if it.strip() and it.strip().lower() not in NONE_VALUES]
    revisions = [r for r in (_parse_revision_item(it)
                             for it in _split_items(sections.get("revisions", "")))
                 if r is not None]

    return {"told": told, "inferred": inferred,
            "false_beliefs_held": false_beliefs, "revisions": revisions}


# ──────────────────── Pass 2a: emotional state ────────────────────

def parse_emotional(text: str) -> str:
    """Parse Call 3 output -> the emotional-state phrase."""
    for line in text.splitlines():
        m = re.match(r"^\s*Emotional\s+state\s*:\s*(.+)$", line, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip().strip('"').strip(".")
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line.strip('"').strip(".")
    return ""


# ──────────────────── Pass 2a: belief consolidation (v5 GC) ────────────────────

_CONSOL_LEAD = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def _consolidation_items(body: str) -> list[str]:
    """One belief per non-empty line, tolerant of ``-``/``*``/``1.``/``1)`` markers
    (consolidation beliefs are single-line). ``(none)`` sentinels -> empty."""
    body = body.strip()
    if not body or body.lower() in NONE_VALUES:
        return []
    out: list[str] = []
    for line in body.splitlines():
        s = _CONSOL_LEAD.sub("", line.strip()).strip().strip('"').strip()
        if s and s.lower() not in NONE_VALUES:
            out.append(s)
    return out


def parse_consolidation(text: str) -> tuple[list[str], list[str]]:
    """Parse the Pass 2a v5 consolidation ("GC") output -> (beliefs, false_beliefs).

    Tolerant of bullet or numbered lists. Degenerate output (no BELIEFS section)
    yields an empty belief list, which the backend treats as a failed consolidation
    and falls back to the un-consolidated state (never loses beliefs)."""
    text = strip_thinking(text)
    header_re = re.compile(r"(?im)^\s*(FALSE\s+BELIEFS|BELIEFS)\s*:?\s*$")
    matches = list(header_re.finditer(text))
    secs: dict[str, str] = {}
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        key = "false" if m.group(1).upper().startswith("FALSE") else "beliefs"
        secs[key] = text[start:end].strip()
    return _consolidation_items(secs.get("beliefs", "")), \
        _consolidation_items(secs.get("false", ""))


# ──────────────────── Pass 2b: meta-beliefs ────────────────────

def _split_about_blocks(text: str) -> list[str]:
    """Split into items at each ``About:`` line (with or without a leading dash).

    Used as a fallback when the model omits the ``- `` bullets. The leading dash,
    if present, is stripped so ``_fields_from_item`` sees ``About: <name>``.
    """
    start_re = re.compile(r"^\s*-?\s*About\s*:", re.IGNORECASE)
    blocks: list[str] = []
    current: list[str] | None = None
    for line in text.splitlines():
        if start_re.match(line):
            if current is not None:
                blocks.append("\n".join(current))
            current = [re.sub(r"^\s*-\s*", "", line)]
        elif current is not None:
            current.append(line)
    if current is not None:
        blocks.append("\n".join(current))
    return blocks


def parse_meta_beliefs(text: str) -> list[dict]:
    """Parse a meta-belief call's output into item dicts (with a `type` field).

    Single unified format (Pass 2b is now one call per target group covering all
    three types), so each item carries its own ``Type``. Expected shape per item::

        - About: <CHAR>
          Claim: <claim>
          Type: <first_order_about_d|about_self|about_third_party>
          Source: <one of the six sources>
          Basis: <comma-separated event_ids / scene_ids>
          Confidence: <high|medium|low>
    """
    if not text or not text.strip():
        return []
    items = _split_items(text.strip())
    # Robustness: if the model dropped the leading "- " dashes, fall back to
    # splitting on bare "About:" item boundaries.
    if not items and re.search(r"(?im)^\s*-?\s*About\s*:", text):
        items = _split_about_blocks(text)
    out: list[dict] = []
    # Count silent field repairs so the type/source/confidence distributions the
    # diagnostics read can be trusted (a defaulted field is model sloppiness, not a
    # real label). Kept as defaults — not dropped — but surfaced at DEBUG so a run's
    # repair rate is greppable. Becomes a no-op if output moves to constrained JSON.
    repairs = {"type": 0, "source": 0, "confidence": 0}
    for it in items:
        f = _fields_from_item(it, ["About", "Claim", "Type", "Source", "Basis",
                                   "Confidence"])
        about = f.get("about", "").strip().rstrip(".:")
        claim = f.get("claim", "").strip()
        if not about or not claim:
            continue
        source = f.get("source", "").strip().lower().rstrip(".")
        if source not in VALID_SOURCES:
            if source and source not in NONE_VALUES:
                repairs["source"] += 1  # model wrote a source, but not a valid one
            source = "observed_d_behavior"  # lowest-confidence catch-all
        conf = f.get("confidence", "").strip().lower().rstrip(".")
        if conf not in _VALID_CONFIDENCE:
            if conf and conf not in NONE_VALUES:
                repairs["confidence"] += 1
            conf = "low"
        raw_type = f.get("type", "")
        _rt = raw_type.strip().lower().rstrip(".").replace(" ", "_").replace("-", "_")
        if _rt and _rt not in VALID_META_TYPES and "self" not in _rt and "third" not in _rt:
            repairs["type"] += 1  # unrecognized -> normalize_meta_type falls back
        out.append({
            "about": about,
            "claim": claim,
            "type": normalize_meta_type(raw_type),
            "source": source,
            "basis": parse_id_list(f.get("basis", "")),
            "confidence": conf,
        })
    if any(repairs.values()):
        log.debug("parse_meta_beliefs: %d item(s) parsed; field repairs %s",
                  len(out), repairs)
    return out


def parse_salience(text: str) -> dict[str, dict]:
    """Parse Pass 0 salience-classification output -> {NAME: {salience, is_collective}}.

    Expected one block per roster entry::

        - Name: <CANONICAL NAME>
          Class: <character|collective|background|non_agent>
    """
    out: dict[str, dict] = {}
    for it in _split_items((text or "").strip()):
        f = _fields_from_item(it, ["Name", "Class"])
        name = f.get("name", "").strip().rstrip(".:")
        cls = f.get("class", "").strip().lower().rstrip(".").replace(" ", "_").replace("-", "_")
        if not name:
            continue
        if cls not in {"character", "collective", "background", "non_agent"}:
            cls = "character"  # default to keeping a named entry
        out[name] = {"salience": cls, "is_collective": cls == "collective"}
    return out


def parse_verify(text: str) -> dict[int, dict]:
    """Parse Pass V output -> {item_number: {supported, reason}}.

    Expected one block per item::

        - Item: <n>
          Verdict: <supported|unsupported>
          Reason: <phrase>
    """
    out: dict[int, dict] = {}
    for it in _split_items((text or "").strip()):
        f = _fields_from_item(it, ["Item", "Verdict", "Reason"])
        digits = re.sub(r"[^0-9]", "", f.get("item", ""))
        if not digits:
            continue
        verdict = f.get("verdict", "").strip().lower()
        out[int(digits)] = {"supported": verdict.startswith("support"),
                            "reason": f.get("reason", "").strip()}
    return out


def parse_identity_repairs(text: str) -> list[dict]:
    """Parse Pass 0 identity-repair output -> [{merge_into, alias, confidence, reason}].

    Expected one block per proposed merge::

        - Merge: <ALIAS NAME>
          Into: <CANONICAL NAME>
          Confidence: <high|medium|low>
          Reason: <one phrase>
    """
    out: list[dict] = []
    for it in _split_items((text or "").strip()):
        f = _fields_from_item(it, ["Merge", "Into", "Confidence", "Reason"])
        alias = f.get("merge", "").strip().rstrip(".:")
        into = f.get("into", "").strip().rstrip(".:")
        if not alias or not into:
            continue
        conf = f.get("confidence", "").strip().lower().rstrip(".")
        if conf not in _VALID_CONFIDENCE:
            conf = "low"
        out.append({"merge_into": into, "alias": alias, "confidence": conf,
                    "reason": f.get("reason", "").strip()})
    return out
