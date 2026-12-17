"""Refuse packs that cannot carry an answerable question (S0.5).

    PYTHONPATH=src python -m lfvqa.dataset.qa.packgate --report
    PYTHONPATH=src python -m lfvqa.dataset.qa.packgate --report --film challengers-2024

Runs between :mod:`lfvqa.dataset.qa.context` (which builds packs) and
:mod:`lfvqa.dataset.qa.select` (which ranks them). Deterministic code over the pack
alone — no model, no API, no cost.

Why this exists
---------------
:mod:`lfvqa.dataset.qa.select` ranks packs by *interestingness* and assumes they are
sound. An audit of the 499 rebuildable shipped packs (2026-08-17) says they are
not, and `select.score()` gave them a median of **0.78** while it happened:

===================================  =====  ==============================
defect                               share  worst type
===================================  =====  ==============================
holder absent from every cited event    7%  Q6 at 24%, Q4/Q5/N3 at 15%
holder is a role label                  7%  Q6
every cited event has no witnesses      2%  Q6 at 8%, Q5 at 7%
cited events not in the pack            1%  —
===================================  =====  ==============================

The canonical example is a shipped challengers Q6 whose holder is ``LINE JUDGE``
— a role label, and a tennis court has several — resting on one record that cites
``e_025_8`` ("Patrick looks for Tashi but finds she has disappeared"), an event
whose ``witnesses`` list is **empty**. Nobody sees it, so no line judge can hold a
belief about it, and no viewer can say which line judge is meant. The question
built from that pack is in the shipped corpus and is unanswerable twice over.

Hard versus advisory
--------------------
:func:`refusals` returns only defects that make the question **unanswerable or
wrong** — the pack's own witness lists contradict the belief it carries, or the
holder cannot be picked out of the film. Those are correctness failures and a pack
carrying one should never be drafted.

:func:`warnings` returns defects that make a question **boring but honest** —
a lone thin record, no epistemic tension. Those belong to ranking, not to a gate:
a corpus of only dramatic beliefs is its own bias, and `select.score()` already
owns that trade-off. Refusing them here would quietly shrink the pool while
looking like a bug fix.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

from lfvqa.dataset.qa.context import (ARC_TYPES, ContextPack, name_forms,
                                    present_at as _present)
from lfvqa.dataset.qa.lints import _ROLE

#: Fields a basis record can name its supporting canonical events in.
_EVENT_KEYS = ("basis", "witnessed_event_ids", "trigger_event_ids")

#: Free-text fields carrying the belief's content (shared with select.basis_text).
_TEXT_KEYS = ("proposition", "claim", "false_belief", "prior_belief", "revised_to",
              "description")

#: A lone basis record whose whole content is shorter than this anchors nothing:
#: 'accepted' (8 chars) is not a question, 'Michelle is a high-ranking official in
#: the Andromedan royal court' (58) is. Same threshold family as select.substance.
THIN_CLAIM_CHARS = 20


def record_event_ids(record: dict) -> List[str]:
    """The canonical-event ids one basis record points at."""
    out: List[str] = []
    for key in _EVENT_KEYS:
        value = record.get(key)
        if isinstance(value, list):
            out.extend(str(v) for v in value if v)
        elif isinstance(value, str) and value:
            out.append(value)
    return out


def cited_event_ids(pack: ContextPack) -> List[str]:
    """Every canonical-event id the pack's basis records point at."""
    return [e for record in pack.basis for e in record_event_ids(record)]


def subject_of(record: dict, holder: str) -> str:
    """Whose presence the record's cited events have to support.

    Usually the holder: a Q5 record says *C believes D believes P on the basis of
    e*, and it is C who must have been at ``e`` to form that view — ``about`` names
    D, who may well have been elsewhere (``source: d_absence`` says so outright).

    Q1 is the exception and the reason this is a function. Its basis is a *cohort*:
    one record per character, each with its own ``witnessed_event_ids``, while the
    pack's ``holder`` is only one member of that cohort. Checking the holder against
    another character's events flagged Art Donaldson, Frida, Agnes and Camilla —
    leads, in scenes they are plainly in — as absent.
    """
    subject = record.get("character")
    return subject if isinstance(subject, str) and subject else holder


def events_in_pack(pack: ContextPack) -> Dict[str, dict]:
    """event_id -> event, over the pack's whole scene window."""
    return {e.get("event_id"): e
            for scene in pack.scenes
            for e in (scene.get("canonical_events") or [])
            if e.get("event_id")}


def refusals(pack: ContextPack) -> List[str]:
    """Reasons this pack must not be drafted. Empty list means it may be.

    Every check here answers one question: could a viewer who watched the whole
    film answer a question built from this pack? Nothing here judges how
    interesting the answer would be — see :func:`warnings`.
    """
    out: List[str] = []

    # 1. Can the holder be picked out of the film at all? A role label the
    #    screenplay invented ("LINE JUDGE", "ASSISTANT") names nobody a viewer can
    #    identify, and forbidden_names is the pack's own list of names the film
    #    never says aloud.
    holder = (pack.holder or "").strip()
    forbidden = {f.strip().lower() for f in pack.forbidden_names or ()}
    if not holder:
        out.append("holder_missing")
    elif holder.lower() in forbidden:
        out.append("holder_never_named")
    elif _ROLE.search(holder):
        out.append("role_label_holder")

    # 2. Do the cited events exist in what the drafter is shown? A basis pointing
    #    outside the scene window asks the drafter to write about evidence it
    #    cannot see, and it writes something anyway.
    cited = cited_event_ids(pack)
    known = events_in_pack(pack)
    resolved = [known[e] for e in cited if e in known]
    if cited and not resolved:
        out.append("cited_events_missing")

    # 3. Is the holder even in the scene the question is anchored to? Checked
    #    separately from the cited events because for two types there ARE no cited
    #    events: a Q3 record is {false_belief, scene_id} and a Q7 record is
    #    {believed_by_c, proposition, source_character, scene_id}, so 385 of 388 Q3
    #    packs and 554 of 561 Q7 packs cite nothing and check 4 below never runs on
    #    them. gpt-5.6-sol refused a shipped-style Q3 pack for exactly this
    #    ("Natalie is neither a participant nor a witness in the anchored scene")
    #    while this gate passed it. Q3 asks what the holder believes at a threshold
    #    they act on, and Q1 asks who knows what at a moment; neither survives the
    #    holder being elsewhere. Adds 85 refusals (2% of the pool), 66 of them Q3
    #    and 13 Q1 — zero on Q4/Q5/Q6/N3, whose records already cite events.
    if pack.q_type not in ARC_TYPES:
        anchor_events = [e for s in pack.scenes
                         if s.get("scene_id") == pack.anchor.get("scene_id")
                         for e in (s.get("canonical_events") or [])]
        if anchor_events and not any(_present(holder, e, pack.roster)
                                     for e in anchor_events):
            out.append("holder_absent_from_anchor_scene")

    # 4. Could the believer have known what the basis cites? The pack's own
    #    witness/participant lists are the authority, checked per record against
    #    that record's own subject (see subject_of). Arc types are exempt: their
    #    basis spans the film and thin_arc() has already dropped intermediate
    #    moments, so absence from the surviving few proves nothing.
    if resolved and pack.q_type not in ARC_TYPES:
        supported = False
        for record in pack.basis:
            events = [known[e] for e in record_event_ids(record) if e in known]
            subject = subject_of(record, holder)
            if events and any(_present(subject, e, pack.roster) for e in events):
                supported = True
                break
        if not supported:
            out.append("holder_absent_from_cited_events")
        if all(not (e.get("witnesses") or []) for e in resolved):
            out.append("unwitnessed_basis")
    return out


def warnings(pack: ContextPack) -> List[str]:
    """Reasons this pack would make a dull question. Advisory — ranking, not a gate."""
    out: List[str] = []
    texts = [str(r.get(k)) for r in pack.basis for k in _TEXT_KEYS
             if isinstance(r.get(k), str) and r.get(k)]
    if len(pack.basis) == 1 and pack.q_type not in ARC_TYPES:
        if not texts or max(len(t) for t in texts) < THIN_CLAIM_CHARS:
            out.append("thin_basis")
    if not has_tension(pack):
        out.append("no_tension")
    return out


def record_has_tension(record: dict) -> bool:
    """Does this one basis record mark a belief as false, disputed or revised?

    The single definition of "tension", so the gate's boolean and
    :func:`lfvqa.dataset.qa.select.tension`'s fraction cannot drift apart — they read
    the same predicate over the same fields.

    Returns False for every Q4/Q5/Q6/N2 record built before the first_order join —
    not because those beliefs are all uncontested, but because
    ``{about, claim, type, source, basis, confidence}`` (pass-2b ``new_or_changed``)
    has no field that could say so. That is 38% of the shipped corpus.
    """
    if record.get("false_belief") or record.get("false_beliefs_held"):
        return True
    if record.get("revisions") or record.get("prior_belief"):
        return True
    if record.get("believed_by_c") is False or record.get("knows") is False:
        return True
    # Set by context.join_target_state: the target of this meta-belief holds a
    # false belief at this scene, so C's model of D has something to be wrong
    # about. Not a claim that C's model IS wrong — see join_target_state.
    if record.get("target_holds_false_belief"):
        return True
    return bool((record.get("target_state") or {}).get("false_beliefs_held"))


def has_tension(pack: ContextPack) -> bool:
    """Does ANY basis record carry tension? Advisory — see :func:`warnings` for why
    this is not a refusal."""
    return any(record_has_tension(r) for r in pack.basis)


def gate(packs: Iterable[ContextPack]) -> tuple:
    """(kept, dropped) — ``dropped`` is a list of ``(pack, reasons)``."""
    kept, dropped = [], []
    for pack in packs:
        why = refusals(pack)
        (dropped.append((pack, why)) if why else kept.append(pack))
    return kept, dropped


# --- CLI report --------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--report", action="store_true", required=True)
    p.add_argument("--film", action="append", default=None)
    p.add_argument("--limit", type=int, default=400, help="packs per (film, q_type)")
    p.add_argument("--show", type=int, default=4, help="example refusals to print")
    args = p.parse_args(argv)

    from lfvqa.dataset.qa.pack import Q_TYPES, eligible_films
    from lfvqa.dataset.qa.context import packs_for
    from lfvqa.dataset.qa.records import load_film
    from lfvqa.dataset.qa.timeline import load_timeline

    films = args.film or eligible_films()
    total = 0
    ref: Counter = Counter()
    warn: Counter = Counter()
    per_type: Dict[str, Counter] = defaultdict(Counter)
    examples: List[str] = []
    holders: Dict[str, Counter] = defaultdict(Counter)
    for film_id in films:
        try:
            film, tl = load_film(film_id), load_timeline(film_id)
        except Exception:
            continue
        if film is None:
            continue
        for q_type in Q_TYPES:
            for pack in packs_for(film, tl, q_type, limit=args.limit):
                total += 1
                per_type[q_type]["n"] += 1
                why = refusals(pack)
                if why:
                    per_type[q_type]["refused"] += 1
                    ref.update(why)
                    for reason in why:
                        if reason in ("holder_never_named", "role_label_holder"):
                            holders[reason][pack.holder] += 1
                    if len(examples) < args.show:
                        examples.append(
                            f"{pack.film_id} {q_type} holder={pack.holder} "
                            f"{pack.anchor['scene_id']}: {', '.join(why)}")
                warn.update(warnings(pack))

    refused = sum(c["refused"] for c in per_type.values())
    print(f"{total} pack(s) over {len(films)} film(s)\n")
    print(f"REFUSED {refused} ({refused / (total or 1):.0%}) — unanswerable or wrong")
    for name, count in ref.most_common():
        print(f"  {name:<34}{count:>6} ({count / (total or 1):>4.0%})")
    print(f"\nWARNED (advisory, still drafted)")
    for name, count in warn.most_common():
        print(f"  {name:<34}{count:>6} ({count / (total or 1):>4.0%})")
    print(f"\n{'type':<6}{'n':>7}{'refused':>9}{'rate':>7}")
    for q_type in Q_TYPES:
        c = per_type[q_type]
        if not c["n"]:
            continue
        print(f"{q_type:<6}{c['n']:>7}{c['refused']:>9}"
              f"{c['refused'] / c['n']:>7.0%}")
    # Print WHO is being dropped for a naming reason. These two refusals cut the
    # pool hardest and are the ones a maintainer should be able to overrule on
    # sight, so the cost is itemised rather than summarised.
    for reason in ("holder_never_named", "role_label_holder"):
        if holders[reason]:
            names = holders[reason]
            print(f"\n{reason} — {len(names)} distinct holder(s):")
            print("  " + ", ".join(f"{h} ({c})" for h, c in names.most_common(20)))
    if examples:
        print("\nexamples:")
        for line in examples:
            print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
