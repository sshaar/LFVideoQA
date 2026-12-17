"""S3 — rubric compilation (QA_DATAGEN_DESIGN §3.2/§3.3, prompts P5 and P6).

**RETIRED 2026-08-20. Do not build a new corpus with this.** The weighted rubric
was the v1 metric and it does not work: the v1 gold answer scored **0.474 against
its own rubric**, so the metric cannot separate a good answer from a bad one — it
mostly measures the rubric. The live metric is the verified claim set,
``lfvqa qa.claims``, gated so the gold passes at 1.00 by construction.

The module is kept runnable, and reads/writes ``data/qa/_archive/v1/rubrics/``,
so the published v1 numbers stay auditable. Nothing live calls it.

    python -m lfvqa.dataset.qa.rubric --sample 10           # compile 10 rubrics
    python -m lfvqa.dataset.qa.rubric --all                 # compile one per gold answer

Reads ``output/answers/answers.jsonl`` (S2), writes ``output/rubrics/rubrics.jsonl``,
appending and flushing per record.

**Deterministic skeleton + LLM polish, never freeform** (§3.3). Two choices here are
load-bearing:

*The skeleton is compiled from the typed record, not from S1's answer_outline.* The
outline is LLM prose; a rubric built from it would inherit a drafting hallucination as
a grading criterion, and the grader would then reward the model for repeating it. Going
back to ``enumerate_basis`` — the same typed facts S0 packed — means an S1 error surfaces
as an item the gold answer *misses*, which is visible, rather than as an item that
silently ratifies the error. Since the selftest audit (2026-07-28) the skeleton is
*scoped*: only the basis entries the outline's ``source_path`` provenance cites are
compiled (``targets_of``). The outline still contributes no prose — just indices —
so the record stays the authority on targeted content, while the rest of the
character-scene record stops minting essentials the question never asked about
(50–79% of positives were unsatisfiable that way for Q4/N1/N2/Q8). Q1 stays
whole-record: the cohort partition IS the question.

*The LLM never invents a positive item unsupervised.* P5 only rewrites a fact that is
already in the record into a judgeable sentence. P5b may propose ≤3 nuance items, but a
separate P6 call must find each entailed by the record before admission. Freeform rubric
expansion without that gate is a reward-hacking generator (§3.3.4).

Scoring these rubrics (§3.2, HealthBench normalization):

    R = Σ(met ∧ grounded, positive w) / Σ(positive w) − Σ(pitfall hits |w|) / Σ(positive w)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

from pydantic import BaseModel


from lfvqa import paths
from lfvqa.dataset.qa.answer import ANSWER_DIR, _ensure_client
from lfvqa.dataset.qa.context import enumerate_basis
from lfvqa.dataset.qa.records import load_film
from lfvqa.dataset.qa.timeline import load_timeline

DEFAULT_MODEL = "gpt-5.5"
DEFAULT_MAX_CALLS = 400
RUBRIC_DIR = paths.V1_RUBRICS_DIR

#: §3.2 weights. Positive items earn; a pitfall subtracts when the answer commits it.
WEIGHTS = {"essential": 3, "important": 2, "nuance": 1, "abstention": 2, "pitfall": -3}

#: §3.2 asks for 6–14 items per question, and the caps below multiply out to exactly
#: that ceiling (8 + 4 + 2). Positives are capped so a 20-member cohort or a 24-moment
#: arc cannot bury the grader; pitfalls so the negative mass cannot swamp the positive
#: (R can already go negative by design). A cap that bites drops real facts, so the
#: count is recorded on every rubric as ``skeleton_dropped`` rather than left silent.
MAX_POSITIVE = 8
MAX_PITFALLS = 4
MAX_PROPOSED = 2


# --------------------------------------------------------------------------- #
# Skeleton — code only, no LLM (§3.3.1)
# --------------------------------------------------------------------------- #

def _thin(seq: List, cap: int) -> List:
    """Keep the ends. An arc's first and last moments carry it; the middle repeats."""
    if len(seq) <= cap:
        return list(seq)
    head = cap // 2
    return list(seq[:head]) + list(seq[-(cap - head):])


def _join(names: List[str]) -> str:
    """"A", "A and B", "A, B and C" — deduped, order preserved."""
    seen = list(dict.fromkeys(n for n in names if n and n != "None"))
    if len(seen) <= 1:
        return seen[0] if seen else "None"
    return ", ".join(seen[:-1]) + " and " + seen[-1]


#: pass2b's ``source`` is schema shorthand — C is the believer, D the character
#: the belief is about. Rendered by replacing underscores it became prose a judge
#: cannot act on: "formed that read from observed d behavior" (31,873 entries
#: carry that value). Q4 asks precisely *how* the read was formed, so a garbled
#: source clause makes its criteria unmatchable — the likeliest single cause of
#: Q4's 79% unsatisfied rate. ``{d}`` is filled with the target's name(s).
_SOURCE_PROSE = {
    "shared_witnessing": "both of them seeing it happen",
    "observed_d_behavior": "watching how {d} behaved",
    "observed_d_told": "hearing what {d} said",
    "c_told_d": "having told {d} so",
    "d_absence": "{d} not being there",
    "shared_prior_context": "context the two of them already shared",
}


def _source_phrase(source: Optional[str], about: str) -> Optional[str]:
    """Readable prose for a pass2b source value, or None if unmapped."""
    if not source:
        return None
    template = _SOURCE_PROSE.get(str(source))
    if template is None:
        return str(source).replace("_", " ")
    return template.format(d=about or "the other person")


def _tokens(claim: str) -> frozenset:
    return frozenset(re.findall(r"[a-z0-9']+", (claim or "").lower()))


#: Two records state the same proposition often enough that exact matching is
#: not sufficient — pass2b writes both "Splinter has found ancient Ninjutsu
#: secrets" and "he has found ancient Ninjutsu secrets" (2,839 claims open with
#: a bare pronoun). Token-set overlap merges those while leaving genuinely
#: distinct parallels apart: the pronoun pair scores ~0.87, whereas "promised
#: never to let Donatello get hurt" vs "…Leonardo…" scores ~0.82 and stays two
#: criteria, because they are promises about two different people.
_MERGE_THRESHOLD = 0.85


def _by_claim(basis: List[dict], on_target) -> Dict[str, List[Tuple[int, dict]]]:
    """On-target meta-belief entries grouped by proposition, order preserved."""
    groups: Dict[str, List[Tuple[int, dict]]] = {}
    keys: List[Tuple[str, frozenset]] = []
    for i, mb in enumerate(basis):
        if not on_target(i):
            continue
        claim = str(mb.get("claim"))
        toks = _tokens(claim)
        match = None
        for key, key_toks in keys:
            union = toks | key_toks
            if union and len(toks & key_toks) / len(union) >= _MERGE_THRESHOLD:
                match = key
                break
        if match is None:
            match = claim
            keys.append((claim, toks))
        groups.setdefault(match, []).append((i, mb))
    return groups


def source_conflicts(q_type: str, basis: List[dict],
                     targets: Optional["Targets"] = None) -> bool:
    """Do same-claim entries disagree about how the read was formed?

    Only meaningful for Q4, whose question *is* the source. A conflict means the
    record cannot answer it, so the rubric drops the source clause and the
    record gets flagged rather than graded against a contradiction.
    """
    if q_type != "Q4":
        return False

    def on_target(i):
        return targets is None or not targets.indices or i in targets.indices

    for members in _by_claim(basis, on_target).values():
        if len({str(m.get("source")) for _, m in members if m.get("source")}) > 1:
            return True
    return False


def _event_desc(film, event_ids: List[str]) -> str:
    """Event ids -> their pass-1 descriptions.

    Ids must never reach a rubric claim: ``e_010_1`` is annotation vocabulary, and a
    criterion carrying it is one the judge can only grade by reading the annotations.
    The ids stay in ``source``/``evidence_scenes``, where they are provenance.
    """
    want = set(event_ids or [])
    out = []
    for scene in film.scenes:
        for ev in scene.get("canonical_events", []) or []:
            if ev.get("event_id") in want and ev.get("description"):
                out.append(ev["description"])
    return "; ".join(out)


def _item(claim: str, kind: str, source: str, scenes: List[str],
          grounding: bool = True, asserts: Optional[dict] = None) -> dict:
    """One skeleton item.

    ``asserts`` records the typed fact the claim is *about* —
    ``{"basis_index": i, "field": "believed_by_c", "value": True}`` — so
    ``lfvqa.dataset.qa.conformance`` can check the finished claim against the
    record instead of trusting that the prose and the ``source`` string agree.
    Pass it wherever the claim's meaning is fixed by a typed field; leave it off
    for free prose (a rendered belief, an event description) where there is
    nothing exact to compare against.
    """
    item = {"claim_raw": claim, "kind": kind, "source": source,
            "evidence_scenes": [s for s in scenes if s],
            "requires_grounding": grounding}
    if asserts is not None:
        item["asserts"] = asserts
    return item


_BASIS_REF = re.compile(r"basis\[(\d+)\]")
_SCENE_REF = re.compile(r"\b(s_\d{3})\b")
_EVENT_REF = re.compile(r"\be_(\d{3})_\d+\b")


class Targets(NamedTuple):
    """What the outline's provenance says the question is about.

    Two vocabularies, because S1 cites two ways: numeric ``basis[7]`` refs for
    the single-scene types, and scene/event ids (``s_030; e_030_1–e_030_2``)
    for the chain types, whose every outline step names its step's scene. An
    empty dimension means "no signal", never "match nothing".
    """
    indices: frozenset
    scenes: frozenset


def targets_of(ans: dict) -> Optional[Targets]:
    """Basis targets the question actually cites, from the outline's provenance.

    The union over all outline claims is the question's scope. Uncovered claims
    count — the question asked about them even if the gold ran out of words.
    Returns None when nothing parses (freeform paths): scoping then disables
    rather than guessing.
    """
    indices, scenes = set(), set()
    for claim in ans.get("answer_outline") or []:
        path = claim.get("source_path") or ""
        indices.update(int(m) for m in _BASIS_REF.findall(path))
        scenes.update(_SCENE_REF.findall(path))
        scenes.update(f"s_{m}" for m in _EVENT_REF.findall(path))
    if not indices and not scenes:
        return None
    return Targets(frozenset(indices), frozenset(scenes))


def skeleton_for(film, q_type: str, holder: str, scene_id: str,
                 basis: List[dict],
                 targets: Optional[Targets] = None) -> List[dict]:
    """The per-Q-type mapping table of §3.3.1: typed facts -> draft items.

    Each item's ``claim_raw`` is a rendered fact, not finished prose — P5 makes it
    judgeable. What matters here is that every item is a fact the record actually
    carries, with the provenance to prove it.

    ``targets`` restricts compilation to the basis entries the question cites
    (selftest audit, 2026-07-28: compiling the full character-scene record made
    50–79% of positives unsatisfiable for the slice-shaped types — the gold was
    never asked about the rest of the record). The record stays the authority
    for every entry that IS targeted, so a drafting error on asked-about content
    still surfaces as a failed item. Q1 ignores targets: the cohort split is the
    payload, and its whole-partition rubrics already grade cleanly.
    """
    items: List[dict] = []

    def on_target(i: int) -> bool:
        # Index scoping needs index signal; a scenes-only citation (the chain
        # vocabulary) says nothing about single-scene entries — stay unscoped.
        return targets is None or not targets.indices or i in targets.indices

    if targets is not None and q_type in ("N1", "Q8", "N2", "N3"):
        # Chain types thin the basis below; drop off-target steps first, keeping
        # file order. A step matches by cited index or by its step's scene; a
        # step we cannot identify (no scene_id) is kept, never guessed away.
        def step_on_target(i: int, entry: dict) -> bool:
            if targets.indices and i in targets.indices:
                return True
            sid = entry.get("scene_id")
            if sid is None:
                return True
            return bool(targets.scenes) and sid in targets.scenes
        basis = [b for i, b in enumerate(basis) if step_on_target(i, b)]

    if q_type == "Q1":
        # Cohort split. The question asks who knows and who does not, so each member's
        # knowledge state is essential; the holdout's mistaken picture is the payload.
        for member_index, member in enumerate(basis):
            who = member["character"]
            knows = bool(member.get("knows"))
            state = ("knows what is really going on" if knows
                     else "does not know what is really going on")
            items.append(_item(f"{who} {state} at this moment.", "essential",
                               f"2a/{who}/{scene_id}/knows", [scene_id],
                               asserts={"basis_index": member_index,
                                        "field": "knows", "value": knows}))
            for i, fb in enumerate(member.get("false_beliefs_held") or []):
                items.append(_item(f"{who} instead holds the mistaken belief: {fb}",
                                   "essential",
                                   f"2a/{who}/{scene_id}/false_beliefs_held[{i}]",
                                   [scene_id]))

    elif q_type == "Q2":
        for i, rev in enumerate(basis):
            if not on_target(i):
                continue
            src = f"2a/{holder}/{scene_id}/revisions[{i}]"
            items.append(_item(f"{holder} previously believed: {rev.get('prior_belief')}",
                               "important", f"{src}.prior_belief", [scene_id]))
            items.append(_item(f"{holder} revises that to: {rev.get('revised_to')}",
                               "essential", f"{src}.revised_to", [scene_id]))
            trigger = _event_desc(film, rev.get("trigger_event_ids") or [])
            if trigger:
                items.append(_item(f"What changes {holder}'s mind is: {trigger}",
                                   "important", f"{src}.trigger_event_ids", [scene_id]))

    elif q_type == "Q3":
        for i, rec in enumerate(basis):
            if not on_target(i):
                continue
            sid = rec.get("scene_id") or scene_id
            items.append(_item(f"{holder} holds the false belief: {rec.get('false_belief')}",
                               "essential",
                               f"2a/{holder}/{sid}/false_beliefs_held[{i}]", [sid]))

    elif q_type in ("Q4", "Q5", "Q6"):
        # One meta-belief is often logged once per character it concerns, with an
        # identical claim: "Splinter has found ancient Ninjutsu secrets" appears
        # four times, about each turtle. Emitted separately those became four
        # weight-3 essentials distinguished only by a name no gold answer
        # individuates (67 items across Q4/Q5/Q6, audit 2026-07-29). Group by
        # claim and name the targets together — one proposition, one criterion.
        for claim_text, members in _by_claim(basis, on_target).items():
            i = members[0][0]
            mb = dict(members[0][1])
            mb["about"] = _join([str(m.get("about")) for _, m in members
                                 if m.get("about")])
            idx_list = ",".join(str(j) for j, _ in members)
            src = f"2b/{holder}/{scene_id}/new_or_changed[{idx_list}]"
            # Q4 asks *how* the read was formed, so a group whose members
            # disagree on `source` cannot be turned into one truthful item —
            # and emitting both readings makes the rubric unsatisfiable (10
            # rubrics demanded "hears" and "infers" as joint essentials). Drop
            # the source clause; compile_rubric flags the record instead.
            sources = {str(m.get("source")) for _, m in members if m.get("source")}
            if len(sources) > 1:
                mb = {**mb, "source": None}
            # Q4 asks where the read came from, so belief-and-source is ONE proposition:
            # an answer naming the belief but not its origin has not answered Q4. Split
            # across two items it grades as half-right, and five meta-beliefs then eat
            # the whole item budget on formulaic "formed that read from being told" rows.
            if q_type == "Q4" and mb.get("source"):
                evidence = _event_desc(film, mb.get("basis") or [])
                how = _source_phrase(mb["source"], mb.get("about"))
                items.append(_item(
                    f"{holder} believes that, about {mb.get('about')}: {mb.get('claim')}"
                    f" — and formed that read from {how}"
                    + (f", specifically: {evidence}" if evidence else ""),
                    "essential", f"{src}.claim+source", [scene_id]))
            else:
                items.append(_item(
                    f"{holder} believes that, about {mb.get('about')}: {mb.get('claim')}",
                    "essential", f"{src}.claim", [scene_id]))
            if mb.get("confidence") == "low":
                # The record itself is unsure: an answer that hedges here is right, and
                # one that asserts flatly is wrong. Credit the hedge (§3.2 abstention).
                items.append(_item(
                    f"Presents {holder}'s read on {mb.get('about')} as tentative rather "
                    f"than settled.", "abstention", f"{src}.confidence", [scene_id],
                    grounding=False))

    elif q_type == "Q7":
        for i, told in enumerate(basis):
            if not on_target(i):
                continue
            src = f"2a/{holder}/{scene_id}/told[{i}]"
            items.append(_item(
                f"{told.get('source_character')} tells {holder}: {told.get('proposition')}",
                "important", f"{src}.proposition", [scene_id]))
            # Q7's payload is the ACCEPTANCE VERDICT, and it goes both ways: 88% of
            # told entries carry believed_by_c=true. This item hardcoded "does not
            # accept" and never read the field (adjudication, 2026-07-29), so every
            # accepted claim graded a correct gold answer as wrong — and, worse, would
            # have taught a teacher to call sincere exchanges deceptions. A missing
            # verdict yields no item: silence in the record is not a rejection.
            accepted = told.get("believed_by_c")
            if accepted is None:
                continue
            items.append(_item(
                f"{holder} {'accepts' if accepted else 'does not accept'} that claim.",
                "essential", f"{src}.believed_by_c", [scene_id],
                asserts={"basis_index": i, "field": "believed_by_c",
                         "value": bool(accepted)}))

    elif q_type in ("N1", "Q8"):
        for update in _thin(basis, MAX_POSITIVE - 1):
            sid = update.get("scene_id") or scene_id
            bits = []
            for told in update.get("told") or []:
                bits.append(f"is told {told.get('proposition')}")
            for inf in update.get("inferred") or []:
                bits.append(f"works out that {inf.get('claim')}")
            for rev in update.get("revisions") or []:
                bits.append(f"stops believing {rev.get('prior_belief')} and now believes "
                            f"{rev.get('revised_to')}")
            if not bits and update.get("witnessed_event_ids"):
                seen = _event_desc(film, update["witnessed_event_ids"])
                if seen:
                    bits.append(f"sees {seen}")
            if bits:
                items.append(_item(f"At the point where {holder} " + "; and ".join(bits),
                                   "essential", f"2a/{holder}/{sid}/updates", [sid]))
        if q_type == "Q8":
            # Q8 is the ORDER question — getting the moments right but the sequence
            # wrong is exactly the failure it exists to catch, so make it an item.
            items.append(_item(
                f"Puts {holder}'s learning moments in the order the film gives them.",
                "essential", f"2a/{holder}/updates.order",
                [u.get("scene_id") for u in basis][:6]))

    elif q_type == "N2":
        for mb in _thin(basis, MAX_POSITIVE):
            sid = mb.get("scene_id") or scene_id
            items.append(_item(
                f"By this point {holder} believes, about {mb.get('about')}: {mb.get('claim')}",
                "essential", f"2b/{holder}/{sid}/new_or_changed", [sid]))

    elif q_type == "N3":
        for link in _thin(basis, MAX_POSITIVE):
            sid = link.get("scene_id") or scene_id
            if link.get("link") == "revision":
                trigger = _event_desc(film, link.get("trigger_event_ids") or [])
                items.append(_item(
                    f"{holder} moves from {link.get('prior_belief')} to "
                    f"{link.get('revised_to')}"
                    + (f", because: {trigger}" if trigger else ""),
                    "essential", f"2a/{holder}/{sid}/revisions", [sid]))
            else:
                ground = _event_desc(film, link.get("basis") or [])
                items.append(_item(
                    f"{holder} works out that {link.get('claim')}"
                    + (f", from: {ground}" if ground else ""),
                    "essential", f"2a/{holder}/{sid}/inferred", [sid]))
    else:
        raise ValueError(f"no rubric skeleton for q_type {q_type!r}")

    return items


def pitfalls_for(film, q_type: str, holder: str, scene_id: str,
                 basis: List[dict]) -> List[dict]:
    """§3.3.3 — pitfalls generated from the record's own structure, not invented.

    Each is a trap the record proves is available: the world-fact the answer could
    substitute for the belief, the real neighbour scene it could confuse this one with,
    the real other character it could swap the holder for. A pitfall nobody could fall
    into costs the grader nothing but teaches it nothing either.
    """
    out: List[dict] = []

    # world-fact substitution: the belief question answered with what actually happened.
    events = [e for e in film.events_of(scene_id) if e.get("description")]
    if events:
        out.append(_item(
            f"Answers with what actually happens ({events[0]['description']}) instead of "
            f"what {holder} believes about it.",
            "pitfall", f"1/{scene_id}/canonical_events[0]", [scene_id], grounding=False))

    # deception inversion: an assertion the hearer rejected, or one made under duress,
    # recycled as genuine evidence of belief.
    rejected = []
    for tl in (film.first_order or {}).values():
        for update in tl.get("updates", []) or []:
            if update.get("scene_id") != scene_id:
                continue
            rejected += [t for t in update.get("told") or []
                         if t.get("believed_by_c") is False]
    if rejected:
        # Phrased as an exclusive error: an answer that merely REPORTS the claim
        # was made (or notes it went unaccepted) must not trip this — selftest
        # audit found complete gold answers asserting the loose phrasing.
        out.append(_item(
            f"Treats {rejected[0].get('source_character')}'s claim that "
            f"{rejected[0].get('proposition')} as true or accepted, rather than as "
            f"an assertion {holder} does not accept.", "pitfall",
            f"2a/{scene_id}/told.believed_by_c", [scene_id],
            grounding=False))

    # wrong-holder swap: a real other character in this scene to be confused with.
    others = [c for c in (film.scene(scene_id) or {}).get("characters_present", []) or []
              if c and c.upper() != holder.upper()]
    if others:
        # "X, not {holder}, holds it" — an answer that correctly covers BOTH
        # characters' beliefs does not assert this; "attributes to X rather than
        # {holder}" tripped on any mention of X's belief.
        out.append(_item(
            f"Presents {others[0]}, not {holder}, as the one who holds this belief.",
            "pitfall", f"1/{scene_id}/characters_present", [scene_id], grounding=False))

    # adjacent-scene confusion: the real neighbour whose activity is the tempting answer.
    ids = sorted(film.scene_ids)
    if scene_id in ids:
        pos = ids.index(scene_id)
        for nb in (ids[pos + 1: pos + 2] or ids[max(0, pos - 1): pos]):
            nb_events = [e for e in film.events_of(nb) if e.get("description")]
            if nb_events:
                out.append(_item(
                    f"Offers {nb_events[0]['description']} — from a neighbouring "
                    f"stretch of the film — as what happens here.",
                    "pitfall", f"1/{nb}/canonical_events[0]", [nb], grounding=False))
                break

    # timeline violation: crediting the belief before the scene that supports it.
    out.append(_item(
        f"Credits {holder} with this belief earlier than the film supports it.",
        "pitfall", f"2a/{holder}/{scene_id}/updates.scene_id", [scene_id],
        grounding=False))

    # retroactive certainty: only for a belief the film later overturns or vindicates.
    revised_later = any(
        u.get("revisions") and (u.get("scene_id") or "") > scene_id
        for u in ((film.first_order or {}).get(holder, {}) or {}).get("updates", []) or [])
    if revised_later:
        out.append(_item(
            f"Presents {holder}'s belief with hindsight certainty instead of as the "
            f"time-local, unconfirmed read it is here.",
            "pitfall", f"2a/{holder}/revisions", [scene_id], grounding=False))

    return out[:MAX_PITFALLS]


# --------------------------------------------------------------------------- #
# P5 / P5b / P6
# --------------------------------------------------------------------------- #

class _Rewritten(BaseModel):
    index: int
    claim: str


class _RewriteOut(BaseModel):
    items: List[_Rewritten]


class _ProposedItem(BaseModel):
    claim: str
    kind: str
    why: str


class _ProposeOut(BaseModel):
    items: List[_ProposedItem]


class _Verdict(BaseModel):
    index: int
    label: str          # entailed | not_entailed | contradicted
    why: str


class _VerifyOut(BaseModel):
    verdicts: List[_Verdict]


# P5 is batched per question rather than per item. The §3.3.2 item-level checks are
# preserved in the rules below, and seeing the set is what lets the model keep items
# non-overlapping and self-contained — "no item that requires reading another item" is
# a property of the SET, so it cannot be enforced one item at a time.
P5_SYSTEM = """\
You rewrite raw facts from a film's belief record into rubric criteria for grading a \
viewer's answer.
For EACH numbered fact return one criterion:
- One verifiable proposition. Judgeable yes/no against an answer. <=25 words.
- Self-contained: name the people, never pronouns. A grader reads it alone, so it must \
not depend on any other criterion.
- No annotation vocabulary: no scene ids, event ids, field names, no "the record says".
- Say what the ANSWER must state, e.g. "States that ..." / "Identifies ...". For a \
pitfall, state the mistake, e.g. "Claims that ...".
- A pitfall must stay WRONG. Keep whatever makes it an error — "only", "rather than", \
"instead of", "earlier than", "at this moment", "from a different point in the film" — \
and never restate it as a bare fact. If a correct answer could truthfully assert your \
pitfall sentence, it is not a pitfall and you have broken it.
- Preserve the fact exactly. Do not strengthen, weaken, merge, or add anything.
- If a person is listed in DESCRIBE_NOT_NAME, refer to them the way the question does \
(by description), because the answer cannot use their name.
Keep the criteria non-overlapping: two items must not test the same proposition.
Return ONLY the JSON object, with one entry per input index."""

P5B_SYSTEM = """\
You propose OPTIONAL extra rubric items for grading a viewer's answer to a film \
belief question.
The rubric below already covers the essentials. Propose at most 3 items capturing \
nuance a strong answer would show and the existing items miss — e.g. a distinction \
between what a character knows and what they merely suspect, or a dependency between \
two beliefs.
Rules:
- Each must be entailed by the BELIEF_RECORD shown. Do not speculate; a separate \
verifier will reject anything the record does not support, so an unsupported proposal \
is wasted.
- kind must be "nuance".
- <=25 words, atomic, self-contained, no annotation vocabulary.
- Do not restate an existing item.
Propose fewer than 3, or none, if the rubric is already complete. Return ONLY the JSON \
object."""

P6_SYSTEM = """\
You verify proposed rubric items against a film's belief record.
For each numbered PROPOSED_ITEM, label it:
- "entailed" — the BELIEF_RECORD supports it; a careful reader must conclude it.
- "not_entailed" — plausible, but the record does not establish it.
- "contradicted" — the record says otherwise.
Judge ONLY against the record shown. Plausibility, film knowledge, and general \
narrative sense are not evidence. Default to "not_entailed" when unsure: admitting a \
wrong item corrupts every answer graded with it, while dropping a right one costs one \
point of nuance.
Return ONLY the JSON object, one verdict per index."""

_FP = hashlib.sha1((P5_SYSTEM + P5B_SYSTEM + P6_SYSTEM).encode()).hexdigest()[:8]


def _record_digest(basis: List[dict]) -> str:
    """The typed record P5b/P6 are allowed to reason from — nothing else."""
    return json.dumps(basis, indent=1)[:6000]


def _call(system: str, user: str, schema, key: str, model: str,
          effort: str = "medium"):
    _ensure_client()
    from lfvqa.common.cache import set_active_model
    from lfvqa.common.openai.llm import run_pass
    set_active_model(model)
    # The user prompt's digest is part of the cache key on purpose. The skeleton is
    # code-generated, so editing the §3.3.1 mapping table changes the facts P5 sees
    # while film/q_type/holder/scene and the prompt fingerprint all stay identical —
    # without this, a mapping fix silently replays the previous run's criteria.
    digest = hashlib.sha1(user.encode()).hexdigest()[:8]
    return run_pass(system, user, schema, cache_key=f"{key}:[{digest}]", model=model,
                    effort=effort)


def compile_rubric(ans: dict, basis: List[dict], film, model: str = DEFAULT_MODEL,
                   effort: str = "medium", propose: bool = True) -> dict:
    """Compile one rubric. ``propose=False`` skips P5b/P6.

    The propose-then-verify pass is the only part of S3 that can add a criterion
    the record's typed fields did not already carry, and it is the expensive
    part: two calls per rubric for a median of well under one admitted item
    (416 admitted, 298 rejected across 699 rubrics), each weight 1. Skipping it
    yields a skeleton+P5 rubric — every essential and pitfall intact, no nuance
    layer — for a third of the calls. Kept as a switch rather than a deletion
    because whether the nuance layer earns its cost is an empirical question,
    and the answer may differ per q_type.
    """
    q_type, holder = ans["q_type"], ans["holder"]
    scene_id = ans["anchor"]["scene_id"]
    stem = (f"[{_FP}]:[{ans['film_id']}]:[{q_type}]:[{holder}]:[{scene_id}]:"
            f"[{ans.get('draft_index', 0)}]")

    targets = targets_of(ans)
    all_positive = skeleton_for(film, q_type, holder, scene_id, basis, targets)
    positives = all_positive[:MAX_POSITIVE]
    dropped = len(all_positive) - len(positives)
    # Negative mass may not exceed positive mass. Scoring divides BOTH sides by
    # the positive weight, so on a one-essential rubric each pitfall costs a
    # full 1.0 of score: a perfect answer that trips one mis-scoped pitfall
    # scores 0.0, and two send it to -1.0. With ~12% of rubrics down to a single
    # positive after scoping, that asymmetry turns any pitfall defect into a
    # total wipeout, so cap the count at the number of positives.
    n_pos_items = sum(1 for it in positives if it["kind"] != "abstention")
    pitfall_cap = max(1, min(MAX_PITFALLS, n_pos_items))
    skeleton = positives + pitfalls_for(film, q_type, holder, scene_id,
                                       basis)[:pitfall_cap]

    describe_not_name = ans.get("forbidden_names", []) or []
    facts = "\n".join(f"[{i}] ({it['kind']}) {it['claim_raw']}"
                      for i, it in enumerate(skeleton))
    rewritten = _call(P5_SYSTEM,
                      f"QUESTION: {ans['question']}\n"
                      f"DESCRIBE_NOT_NAME: {json.dumps(describe_not_name)}\n\n"
                      f"FACTS:\n{facts}",
                      _RewriteOut, f"[qagen-s3-p5]:{stem}", model, effort)
    polished = {r.index: r.claim for r in rewritten.items}

    items: List[dict] = []
    for i, it in enumerate(skeleton):
        claim = polished.get(i)
        if not claim:
            # P5 dropped it. Keep the raw fact rather than lose a real criterion; S7
            # will see the un-polished prose and can fix it.
            claim = it["claim_raw"]
        entry = {"id": f"r{len(items) + 1}", "claim": claim, "kind": it["kind"],
                 "weight": WEIGHTS[it["kind"]], "source": it["source"],
                 "evidence_scenes": it["evidence_scenes"],
                 "requires_grounding": it["requires_grounding"],
                 "polished": bool(polished.get(i))}
        if "asserts" in it:
            entry["asserts"] = it["asserts"]
        items.append(entry)

    # --- propose-then-verify (§3.3.4) ---
    digest = _record_digest(basis)
    existing = "\n".join(f"- {it['claim']}" for it in items)
    proposed = []
    if propose:
        proposed = _call(
            P5B_SYSTEM,
            f"QUESTION: {ans['question']}\nGOLD_ANSWER: {ans['gold_answer']}\n\n"
            f"BELIEF_RECORD:\n{digest}\n\nEXISTING_RUBRIC:\n{existing}",
            _ProposeOut, f"[qagen-s3-p5b]:{stem}", model, effort).items[:MAX_PROPOSED]

    admitted, rejected = [], []
    if proposed:
        listing = "\n".join(f"[{i}] {p.claim}" for i, p in enumerate(proposed))
        verdicts = _call(P6_SYSTEM,
                         f"BELIEF_RECORD:\n{digest}\n\nPROPOSED_ITEMS:\n{listing}",
                         _VerifyOut, f"[qagen-s3-p6]:{stem}", model, effort).verdicts
        by_index = {v.index: v for v in verdicts}
        for i, prop in enumerate(proposed):
            verdict = by_index.get(i)
            label = verdict.label if verdict else "not_entailed"
            entry = {"claim": prop.claim, "label": label,
                     "why": verdict.why if verdict else "no verdict returned"}
            if label == "entailed":
                items.append({"id": f"r{len(items) + 1}", "claim": prop.claim,
                              "kind": "nuance", "weight": WEIGHTS["nuance"],
                              "source": "proposed/verified-entailed",
                              "evidence_scenes": [scene_id], "requires_grounding": True,
                              "polished": True})
                admitted.append(entry)
            else:
                rejected.append(entry)

    pos_weight = sum(i["weight"] for i in items if i["weight"] > 0)
    n_positive = sum(1 for i in items if i["weight"] > 0)
    # §3.2 wants 6–14 items. Falling short is not something S3 can fix by writing more
    # criteria: the skeleton is everything the record typed for this character-scene,
    # and P6 rejects any nuance the record does not entail. So a thin rubric is a
    # verdict on the *question* — one typed fact means R collapses to all-or-nothing on
    # a single claim while the pitfalls can still drive it negative. Flag it and let S6
    # decide; padding to reach six would just invent criteria nothing supports.
    # §3.3 self-check: a claim must agree with the typed field it cites. A record
    # violation is a compiler bug (the Q7 inversion shipped 107 of them), so it
    # refuses the rubric rather than writing a criterion that grades a correct
    # answer wrong. A polarity violation means P5 flipped the claim while
    # rewriting; that check is heuristic, so it flags for review, never blocks.
    from lfvqa.dataset.qa import conformance
    from lfvqa.dataset.qa.ids import example_id
    built = {"example_id": example_id(ans), "items": items}
    bad = conformance.record_violations(built, basis)
    if bad:
        raise ValueError(
            f"rubric {built['example_id']} contradicts its own record: "
            + "; ".join(f"{i}: {why}" for i, why in bad))

    flags = []
    if conformance.polarity_violations(built):
        flags.append("polish_flipped_polarity")
    if source_conflicts(q_type, basis, targets):
        # The record disagrees with itself about told-vs-inferred for one claim,
        # which is exactly what Q4 asks. Unanswerable from this record as it
        # stands: needs a pass2 fix, not a grading workaround.
        flags.append("source_conflict")
    if len(items) < 6:
        flags.append("below_item_floor")
    if n_positive < 2:
        flags.append("single_positive")
    if dropped:
        flags.append("skeleton_truncated")
    return {
        "example_id": example_id(ans),
        "flags": flags,
        "film_id": ans["film_id"], "q_type": q_type, "holder": holder,
        "anchor": ans["anchor"], "draft_index": ans.get("draft_index", 0),
        "question": ans["question"], "gold_answer": ans["gold_answer"],
        "items": items,
        "n_items": len(items),
        "n_positive": n_positive,
        "n_pitfall": sum(1 for i in items if i["kind"] == "pitfall"),
        "positive_weight": pos_weight,
        #: Typed facts the MAX_POSITIVE cap left out. Non-zero means the rubric does
        #: not cover everything the record carries — S7 should see that, not infer it.
        "skeleton_dropped": dropped,
        #: What the outline cited; None means unscoped (no parseable refs).
        "scoped_to": ({"indices": sorted(targets.indices),
                       "scenes": sorted(targets.scenes)} if targets else None),
        "proposed_admitted": admitted, "proposed_rejected": rejected,
        #: False means P5b/P6 never ran, so an empty proposed_admitted is a
        #: choice and not a verdict that the record had no nuance to offer.
        "proposed_ran": propose,
        "model": model, "effort": effort, "s3_fingerprint": _FP,
    }


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

_BASIS_CACHE: Dict[Tuple[str, str], Dict[Tuple[str, str], List[dict]]] = {}
_FILM_CACHE: Dict[str, object] = {}


def _film(film_id: str):
    if film_id not in _FILM_CACHE:
        _FILM_CACHE[film_id] = load_film(film_id)
    return _FILM_CACHE[film_id]


def basis_for(film_id: str, q_type: str, holder: str, scene_id: str) -> Optional[List[dict]]:
    """Re-derive the typed facts behind one answer, keyed as S0 enumerated them."""
    key = (film_id, q_type)
    if key not in _BASIS_CACHE:
        film, timeline = _film(film_id), load_timeline(film_id)
        _BASIS_CACHE[key] = {(h, s): b for h, s, b in enumerate_basis(film, q_type, timeline)}
    return _BASIS_CACHE[key].get((holder, scene_id))


def load_answers(path: Path = ANSWER_DIR / "answers.jsonl") -> List[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found — run: python -m lfvqa.dataset.qa.answer --all")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sample", type=int, default=None)
    p.add_argument("--all", action="store_true")
    p.add_argument("--film", action="append", default=None)
    p.add_argument("--q-type", action="append", default=None)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="medium")
    p.add_argument("--no-propose", action="store_true",
                   help="skip P5b/P6 (the nuance layer): a third of the calls, "
                        "for a median of under one weight-1 item per rubric")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS,
                   help="hard stop on questions (each costs 3 calls); refuses rather "
                        "than overspending")
    p.add_argument("--out", type=Path, default=RUBRIC_DIR)
    args = p.parse_args(argv)

    if not args.sample and not args.all:
        p.error("pass --sample N or --all")

    answers = load_answers()
    if args.film:
        answers = [a for a in answers if a["film_id"] in set(args.film)]
    if args.q_type:
        answers = [a for a in answers if a["q_type"] in set(args.q_type)]
    if args.sample:
        answers = answers[: args.sample]
    if len(answers) > args.max_calls:
        raise SystemExit(f"{len(answers)} answers > --max-calls {args.max_calls}.")
    if not answers:
        print("no answers matched")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "rubrics.jsonl"
    existing = path.read_text().splitlines() if path.exists() else []
    seen = {json.loads(line)["question"] for line in existing if line.strip()}
    todo = [a for a in answers if a["question"] not in seen]
    print(f"compiling {len(todo)} rubric(s) ({len(answers) - len(todo)} already done) "
          f"with {args.model}, {args.workers} workers; cached calls are free\n")

    def one(ans: dict) -> Optional[dict]:
        basis = basis_for(ans["film_id"], ans["q_type"], ans["holder"],
                          ans["anchor"]["scene_id"])
        if basis is None:
            raise ValueError("basis no longer enumerable — record changed since S0?")
        return compile_rubric(ans, basis, _film(ans["film_id"]), args.model,
                              args.effort, propose=not args.no_propose)

    # Warm the per-film caches on one thread: enumerate_basis walks the whole record,
    # and six threads racing to build the same entry would do it six times.
    for film_id in {a["film_id"] for a in todo}:
        for q_type in {a["q_type"] for a in todo if a["film_id"] == film_id}:
            try:
                basis_for(film_id, q_type, "", "")
            except Exception as exc:
                print(f"  !! {film_id}/{q_type}: {type(exc).__name__}: {str(exc)[:90]}")

    written = 0
    with path.open("a") as fh, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, a): a for a in todo}
        done = 0
        for future in as_completed(futures):
            done += 1
            ans = futures[future]
            try:
                rec = future.result()
            except Exception as exc:
                print(f"  !! {ans['film_id']}/{ans['q_type']}/{ans['holder']}: "
                      f"{type(exc).__name__}: {str(exc)[:120]}", flush=True)
                continue
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            written += 1
            if done % 10 == 0 or done == len(futures):
                print(f"  {done}/{len(futures)} compiled, {written} written", flush=True)

    print(f"\nwrote {written} rubric(s) -> {path}  ({len(existing) + written} total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
