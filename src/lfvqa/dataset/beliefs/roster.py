"""Pass 0 — the canonical, salience-filtered roster (who gets a belief timeline).

Consumes the upstream ``script-parsing`` artifacts that sit next to the input
screenplay:

  * ``characters_resolved.json`` — coref groups (canonical_name + aliases). The
    alias merge is already done; we reuse it rather than rebuild it.
  * ``characters_described.json`` — per-character descriptions. Used ONLY to decide
    *who is a mind* (salience), never as belief content.

Then two NL calls on the Qwen backend:

  1. salience — drop ``background`` (crowds) and ``non_agent`` (instruments / a
     disembodied VOICE); keep ``character`` and named ``collective``.
  2. identity-repair — catch merges coref MISSED (full-name↔nickname, generic↔named).
     High-confidence merges auto-apply; low-confidence ones set a ``review_flag``
     and land in ``roster_review.json`` (non-blocking — processing continues).

Output: ``Roster`` (``roster.json``). ``Roster.kept_names`` is the id list Pass
2a/2b iterate over. If the backend lacks the Pass-0 ops (e.g. OpenAI) or the
artifacts are absent, the caller falls back to the full resolved roster.
"""

from __future__ import annotations

from lfvqa.common.logging import get_logger
from .schemas import Roster, RosterEntry, Salience
from .screenplay import extract_character_roster, load_sibling_artifact

log = get_logger("pass0.roster")


def _description_text(value) -> str:
    """Normalize a characters_described entry (str OR {description: ...})."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return (value.get("description") or "").strip()
    return ""


def _coref_groups(coref: dict | None, fallback_roster: list[str]) -> list[dict]:
    """Return [{canonical_name, aliases[]}], from coref if present else 1-per-name."""
    if coref and coref.get("character_groups"):
        return [{"canonical_name": g["canonical_name"],
                 "aliases": g.get("aliases") or [g["canonical_name"]]}
                for g in coref["character_groups"]]
    return [{"canonical_name": n, "aliases": [n]} for n in fallback_roster]


def _desc_for(group: dict, described: dict) -> str:
    """Best description for a coref group: match canonical or any alias (casefold)."""
    if not described:
        return ""
    lut = {k.casefold(): v for k, v in described.items()}
    for name in [group["canonical_name"], *group["aliases"]]:
        v = lut.get(name.casefold())
        if v is not None:
            t = _description_text(v)
            if t:
                return t
    return ""


def _roster_block(groups: list[dict], described: dict) -> str:
    lines = []
    for g in groups:
        desc = _desc_for(g, described) or "(no description)"
        lines.append(f"- Name: {g['canonical_name']}\n  Desc: {desc}")
    return "\n".join(lines)


def build_roster(backend, *, film_title: str, screenplay_path: str,
                 screenplay: dict) -> tuple[Roster, list[dict]]:
    """Run Pass 0. Returns (Roster, review_list). review_list is also embedded as
    per-entry ``review_flag``s; the caller writes it to roster_review.json."""
    coref = load_sibling_artifact(screenplay_path, "characters_resolved.json")
    described = load_sibling_artifact(screenplay_path, "characters_described.json") or {}
    fallback = extract_character_roster(screenplay)
    groups = _coref_groups(coref, fallback)
    log.info("Pass 0: %d coref groups, %d descriptions", len(groups), len(described))

    # ── 1. salience classification ──
    salience = backend.classify_salience(
        film_title=film_title, roster_block=_roster_block(groups, described))
    sal_lut = {k.casefold(): v for k, v in salience.items()}

    entries: list[RosterEntry] = []
    for g in groups:
        s = sal_lut.get(g["canonical_name"].casefold(), {})
        cls = s.get("salience", "character")  # default: keep a named entry
        entries.append(RosterEntry(
            canonical_name=g["canonical_name"], aliases=g["aliases"],
            salience=Salience(cls), is_collective=bool(s.get("is_collective"))))

    kept = [e for e in entries if e.salience in (Salience.CHARACTER, Salience.COLLECTIVE)]
    dropped = [e.canonical_name for e in entries if e not in kept]
    log.info("Pass 0 salience: kept %d / %d (dropped: %s)",
             len(kept), len(entries), ", ".join(dropped[:20]) or "none")

    # ── 2. identity-repair on the kept set ──
    review: list[dict] = []
    by_name = {e.canonical_name: e for e in entries}
    kept_described = [{"canonical_name": e.canonical_name, "aliases": e.aliases}
                      for e in kept]
    repairs = backend.propose_identity_repairs(
        film_title=film_title,
        roster_block=_roster_block(kept_described, described))
    merged_away: set[str] = set()
    merged_into: dict[str, str] = {}  # merged-away name -> the root it was folded into

    def _root(entry):
        """Follow the merge chain to the surviving root entry (union-find style)."""
        seen: set[str] = set()
        while entry.canonical_name in merged_away and entry.canonical_name not in seen:
            seen.add(entry.canonical_name)
            nxt = _ci_get(by_name, merged_into.get(entry.canonical_name, ""))
            if nxt is None:
                break
            entry = nxt
        return entry

    for r in repairs:
        a_entry = _ci_get(by_name, r["alias"])
        into_entry = _ci_get(by_name, r["merge_into"])
        if not a_entry or not into_entry or a_entry is into_entry:
            continue
        if a_entry.salience not in (Salience.CHARACTER, Salience.COLLECTIVE):
            continue
        if r["confidence"] == "high":
            # Resolve both ends to their surviving roots first, so a merge whose
            # target was itself merged away earlier folds into the live root rather
            # than a doomed entry (which would silently drop this character).
            into_entry = _root(into_entry)
            a_entry = _root(a_entry)
            if a_entry is into_entry:
                continue
            into_entry.aliases = sorted(set(into_entry.aliases) | set(a_entry.aliases)
                                        | {a_entry.canonical_name})
            merged_away.add(a_entry.canonical_name)
            merged_into[a_entry.canonical_name] = into_entry.canonical_name
            log.info("Pass 0 identity: merged %s -> %s (high)",
                     a_entry.canonical_name, into_entry.canonical_name)
        else:
            a_entry.review_flag = f"maybe == {r['merge_into']} ({r['confidence']}): {r['reason']}"
            review.append({**r, "applied": False})

    final = [e for e in entries if e.canonical_name not in merged_away]
    if review:
        log.info("Pass 0 identity: %d low-confidence merge(s) flagged for review", len(review))
    return Roster(film_title=film_title, entries=final), review


def _ci_get(d: dict, key: str):
    """Case-insensitive dict lookup helper."""
    kl = key.casefold()
    for k, v in d.items():
        if k.casefold() == kl:
            return v
    return None
