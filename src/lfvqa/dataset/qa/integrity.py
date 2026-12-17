"""§6-A deterministic integrity checks over the pass2 belief store.

The pass2 store is the reward oracle: gold answers, rubrics and the RL reward all
read from it, so a defect here does not add noise — it teaches the policy something
false. These checks are the cheapest layer of QA_DATAGEN_DESIGN §6 and run on every
film with no model in the loop, so a violation is a fact about the data, not a
judgement call.

Scope, stated honestly — the plan calls §6-A + S0-pre "both deterministic code",
which is true of most of it but not all:

  A1 referential integrity   fully deterministic
  A2 presence coherence      fully deterministic
  A3 temporal coherence      fully deterministic
  A4 vindication rate        PROXY only. The real check ("is this false belief
                             entailed by full canon?") needs entailment, i.e. a
                             judge; see §6-B. We report unrevised-false-belief
                             rate, which flags twist films without settling them.
  A5 degeneracy detectors    deterministic for duplicates/self-state/belief-mass;
                             "boilerplate" is left to the judge layer.

S0-pre #5 (dream/hallucination scenes) is explicitly an LLM pass in the design and
is not implemented here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

from lfvqa.dataset.qa.records import (BELIEF_REF_RE, EVENT_RE, FilmRecords, SCENE_RE,
                           event_scene, scene_index)

#: Presence values that let a character form a belief first-hand in a scene.
WITNESSING_PRESENCE = {"on_screen", "offscreen_aware"}

#: A "revision" whose content is the holder's own location/activity is tracking
#: noise, not an epistemic correction (S0-pre #2: Michelle's bedroom->garden->gym
#: inflated her revision count to 64).
SELF_STATE_RE = re.compile(
    r"\b(is|are|am|was|były|being)?\s*(in|at|inside|outside|near|on)\s+the\b|"
    r"\b(location|position|whereabouts|standing|sitting|lying|walking|moving)\b", re.I)

#: A character holding belief mass wildly out of proportion to their presence.
BELIEF_MASS_RATIO = 8.0
BELIEF_MASS_MIN_RECORDS = 10


#: Violation kinds that would actually poison a gold answer, versus ones that record
#: an upstream annotation gap. The split is not cosmetic: on bugonia, 73 of 93
#: "witness_not_listed" are characters who ARE in ``characters_present`` — pass1 just
#: under-listed that event's witnesses — while only 20 are characters absent from the
#: scene entirely, asserting a perception that could not have happened. Counting both
#: at once condemns films for someone else's incomplete field.
HIGH_SEVERITY = {
    "dangling_event_id", "dangling_scene_id", "unparseable_ref", "unknown_character",
    "belief_ref_not_allowed", "witness_while_absent", "belief_without_channel",
    "witnessed_while_absent", "witness_not_present", "knowledge_before_source",
    "basis_in_the_future", "trigger_in_the_future", "meta_basis_in_the_future",
}


@dataclass
class Finding:
    check: str          # A1..A5
    kind: str           # short slug
    character: str
    scene_id: str
    detail: str

    @property
    def severity(self) -> str:
        return "high" if self.kind in HIGH_SEVERITY else "low"

    def row(self) -> dict:
        return {**self.__dict__, "severity": self.severity}


def _basis_kind(ref: str) -> str:
    if EVENT_RE.match(ref or ""):
        return "event"
    if SCENE_RE.match(ref or ""):
        return "scene"
    if BELIEF_REF_RE.match(ref or ""):
        return "belief_ref"
    return "unknown"


def _iter_updates(timelines: Dict[str, dict], key: str = "updates") -> Iterable[tuple]:
    for char_id, timeline in (timelines or {}).items():
        if not isinstance(timeline, dict):
            continue
        for update in timeline.get(key, []) or []:
            if isinstance(update, dict):
                yield char_id, update


# --- A1: referential integrity ----------------------------------------------

def check_referential(film: FilmRecords) -> List[Finding]:
    """Every id a record cites must exist, and every name must be in the roster."""
    out: List[Finding] = []
    events, scenes, names = film.event_ids, film.scene_ids, film.names

    def check_refs(char: str, scene_id: str, refs, field: str, allow_belief_ref: bool):
        for ref in refs or []:
            kind = _basis_kind(ref)
            if kind == "event" and ref not in events:
                out.append(Finding("A1", "dangling_event_id", char, scene_id,
                                   f"{field} cites {ref}, which is not in canonical.json"))
            elif kind == "scene" and ref not in scenes:
                out.append(Finding("A1", "dangling_scene_id", char, scene_id,
                                   f"{field} cites {ref}, which is not a scene"))
            elif kind == "belief_ref" and not allow_belief_ref:
                out.append(Finding("A1", "belief_ref_not_allowed", char, scene_id,
                                   f"{field} cites belief ref {ref}; only basis may"))
            elif kind == "unknown":
                out.append(Finding("A1", "unparseable_ref", char, scene_id,
                                   f"{field} cites {ref!r}, which is not an event/scene/belief ref"))

    for char, update in _iter_updates(film.first_order):
        scene_id = update.get("scene_id", "")
        if scene_id and scene_id not in scenes:
            out.append(Finding("A1", "dangling_scene_id", char, scene_id,
                               "update references a scene not in canonical.json"))
        check_refs(char, scene_id, update.get("witnessed_event_ids"),
                   "witnessed_event_ids", allow_belief_ref=False)
        for told in update.get("told", []) or []:
            src = told.get("source_character")
            if src and src not in names:
                out.append(Finding("A1", "unknown_character", char, scene_id,
                                   f"told.source_character {src!r} is not in the roster"))
            if told.get("scene_id") and told["scene_id"] not in scenes:
                out.append(Finding("A1", "dangling_scene_id", char, scene_id,
                                   f"told.scene_id {told['scene_id']} is not a scene"))
        for inf in update.get("inferred", []) or []:
            check_refs(char, scene_id, inf.get("basis"), "inferred.basis", allow_belief_ref=True)
        for rev in update.get("revisions", []) or []:
            check_refs(char, scene_id, rev.get("trigger_event_ids"),
                       "revisions.trigger_event_ids", allow_belief_ref=False)

    for char, update in _iter_updates(film.meta_beliefs):
        scene_id = update.get("scene_id", "")
        for mb in update.get("new_or_changed", []) or []:
            about = mb.get("about")
            if about and about not in names:
                out.append(Finding("A1", "unknown_character", char, scene_id,
                                   f"meta-belief about {about!r}, who is not in the roster"))
            check_refs(char, scene_id, mb.get("basis"), "meta_belief.basis", allow_belief_ref=True)

    # pass1 internal: witnesses must be known characters
    for scene in film.scenes:
        for event in scene.get("canonical_events", []) or []:
            for who in event.get("witnesses", []) or []:
                if who not in names:
                    out.append(Finding("A1", "unknown_character", who,
                                       scene.get("scene_id", ""),
                                       f"canonical event {event.get('event_id')} lists an "
                                       f"unknown witness {who!r}"))
    return out


# --- A2: presence coherence --------------------------------------------------

def check_presence(film: FilmRecords) -> List[Finding]:
    """A belief needs a channel, and a witness must be in the room.

    Catches S0-pre #4 (comatose Sandy holding beliefs in scenes she is absent from).

    **What this cannot do:** when pass2a asserts a perception and pass1's presence
    data contradicts it, the disagreement is real but the *blame* is not decidable
    here — pass1 may have under-listed ``characters_present`` exactly as it
    under-lists event ``witnesses``. Verified on killers-of-the-flower-moon: naming
    is consistent across passes (0 of 122 characters missing), so these are true
    per-scene contradictions, not artifacts. Either way the evidence behind a gold
    answer is unreliable, which is why they gate; attributing the fault to a
    specific pass needs §6-B's judge against the script text.
    """
    out: List[Finding] = []
    for char, update in _iter_updates(film.first_order):
        scene_id = update.get("scene_id", "")
        presence = update.get("presence", "")
        told = update.get("told") or []
        formed = bool(update.get("inferred") or update.get("revisions")
                      or update.get("witnessed_event_ids"))
        if formed and presence not in WITNESSING_PRESENCE:
            out.append(Finding("A2", "belief_without_channel", char, scene_id,
                               f"forms beliefs while presence={presence!r} and nothing was told"
                               if not told else
                               f"witnesses/infers while presence={presence!r}"))
        if update.get("witnessed_event_ids") and presence != "on_screen":
            out.append(Finding("A2", "witnessed_while_absent", char, scene_id,
                               f"witnessed_event_ids non-empty but presence={presence!r}"))
        scene = film.scene(scene_id)
        if scene:
            present = set(scene.get("characters_present", []) or [])
            for event_id in update.get("witnessed_event_ids", []) or []:
                event = next((e for e in scene.get("canonical_events", [])
                              if e.get("event_id") == event_id), None)
                if event and char not in (event.get("witnesses") or []):
                    # Two very different faults wear the same shape. If the claimant is
                    # in the scene, pass1 under-listed the witnesses and pass2a is
                    # probably right; if they are not in the scene at all, pass2a has
                    # asserted a perception that could not have happened (S0-pre #4).
                    # An EMPTY characters_present (7.8% of pass1 scenes) is missing
                    # data, not evidence of absence — judging against it manufactured
                    # 29k impossible-perception findings out of nothing.
                    if not present:
                        out.append(Finding("A2", "witness_unverifiable_no_presence_data",
                                           char, scene_id,
                                           f"witnesses {event_id} but pass1 lists nobody as "
                                           f"present in this scene — cannot judge"))
                    elif char in present:
                        out.append(Finding("A2", "witness_not_listed_pass1_gap", char, scene_id,
                                           f"witnesses {event_id} and is in the scene, but pass1 "
                                           f"does not list them among that event's witnesses"))
                    else:
                        out.append(Finding("A2", "witness_while_absent", char, scene_id,
                                           f"claims to witness {event_id} while not in "
                                           f"characters_present — an impossible perception"))
            if presence == "on_screen" and present and char not in present:
                out.append(Finding("A2", "on_screen_but_absent", char, scene_id,
                                   "presence=on_screen but not in characters_present"))

    for scene in film.scenes:
        present = set(scene.get("characters_present", []) or [])
        if not present:
            continue
        for event in scene.get("canonical_events", []) or []:
            for who in event.get("witnesses", []) or []:
                if who not in present:
                    out.append(Finding("A2", "witness_not_present", who,
                                       scene.get("scene_id", ""),
                                       f"witnesses {event.get('event_id')} but is not in "
                                       f"characters_present"))
    return out


# --- A3: temporal coherence --------------------------------------------------

def check_temporal(film: FilmRecords) -> List[Finding]:
    """Nothing may be known before its source, or cite the future."""
    out: List[Finding] = []
    for char, update in _iter_updates(film.first_order):
        scene_id = update.get("scene_id", "")
        here = scene_index(scene_id)
        if here is None:
            continue
        for told in update.get("told", []) or []:
            src_scene = scene_index(told.get("scene_id", ""))
            if src_scene is not None and src_scene > here:
                out.append(Finding("A3", "knowledge_before_source", char, scene_id,
                                   f"told in {scene_id} but sourced from a later scene "
                                   f"{told.get('scene_id')}"))
        for inf in update.get("inferred", []) or []:
            for ref in inf.get("basis", []) or []:
                at = event_scene(ref) or scene_index(ref)
                if at is not None and at > here:
                    out.append(Finding("A3", "basis_in_the_future", char, scene_id,
                                       f"inference cites {ref}, which happens later"))
        for rev in update.get("revisions", []) or []:
            for ref in rev.get("trigger_event_ids", []) or []:
                at = event_scene(ref)
                if at is not None and at > here:
                    out.append(Finding("A3", "trigger_in_the_future", char, scene_id,
                                       f"revision triggered by {ref}, which happens later"))

    for char, update in _iter_updates(film.meta_beliefs):
        here = scene_index(update.get("scene_id", ""))
        if here is None:
            continue
        for mb in update.get("new_or_changed", []) or []:
            for ref in mb.get("basis", []) or []:
                at = event_scene(ref) or scene_index(ref)
                if at is not None and at > here:
                    out.append(Finding("A3", "meta_basis_in_the_future", char,
                                       update.get("scene_id", ""),
                                       f"meta-belief basis {ref} is later than the scene"))
    return out


# --- A4: vindication (proxy) -------------------------------------------------

def vindication_proxy(film: FilmRecords) -> dict:
    """Twist-film smell test. NOT the real §6-A.4 check.

    The design's check is "fraction of false_beliefs_held entailed by full canon",
    which needs entailment and therefore a judge (§6-B). What is deterministic is
    whether a false belief is ever *revised*: a false belief the holder never
    corrects is either a twist the film vindicates (S0-pre #1, bugonia's Teddy) or
    an orphan record. Both need a human or judge to separate, so this only tells
    you where to look.
    """
    total = unrevised = 0
    per_char: Dict[str, int] = {}
    for char, timeline in (film.first_order or {}).items():
        if not isinstance(timeline, dict):
            continue
        revised: set = set()
        for update in timeline.get("updates", []) or []:
            for rev in update.get("revisions", []) or []:
                if rev.get("prior_belief"):
                    revised.add(rev["prior_belief"].strip().lower())
        for update in timeline.get("updates", []) or []:
            for fb in update.get("false_beliefs_held", []) or []:
                total += 1
                if fb.strip().lower() not in revised:
                    unrevised += 1
                    per_char[char] = per_char.get(char, 0) + 1
    return {"false_beliefs": total, "never_revised": unrevised,
            "never_revised_frac": round(unrevised / total, 4) if total else 0.0,
            "top_holders": sorted(per_char.items(), key=lambda kv: -kv[1])[:3]}


# --- A5: degeneracy ----------------------------------------------------------

def check_degeneracy(film: FilmRecords) -> List[Finding]:
    """Duplicate propositions, self-state revisions, and belief mass without presence."""
    out: List[Finding] = []
    share = film.dialogue_share()
    total_records = 0
    per_char_records: Dict[str, int] = {}

    for char, timeline in (film.first_order or {}).items():
        if not isinstance(timeline, dict):
            continue
        seen: Dict[str, str] = {}
        for update in timeline.get("updates", []) or []:
            scene_id = update.get("scene_id", "")
            for rev in update.get("revisions", []) or []:
                text = f"{rev.get('prior_belief','')} {rev.get('revised_to','')}"
                if SELF_STATE_RE.search(text):
                    out.append(Finding("A5", "self_state_revision", char, scene_id,
                                       f"revision looks like the holder's own location/activity, "
                                       f"not an epistemic correction: {text.strip()[:70]!r}"))
            for inf in update.get("inferred", []) or []:
                claim = (inf.get("claim") or "").strip().lower()
                if not claim:
                    continue
                total_records += 1
                per_char_records[char] = per_char_records.get(char, 0) + 1
                if claim in seen and seen[claim] != scene_id:
                    out.append(Finding("A5", "duplicate_proposition", char, scene_id,
                                       f"re-emits a claim already recorded in {seen[claim]}: "
                                       f"{claim[:60]!r}"))
                else:
                    seen.setdefault(claim, scene_id)

    for char, count in per_char_records.items():
        if count < BELIEF_MASS_MIN_RECORDS or not total_records:
            continue
        belief_share = count / total_records
        presence = share.get(char, 0.0)
        if presence > 0 and belief_share > presence * BELIEF_MASS_RATIO:
            out.append(Finding("A5", "belief_mass_without_presence", char, "",
                               f"holds {belief_share:.0%} of inferred beliefs but appears in "
                               f"{presence:.0%} of canonical events"))
    return out


# --- top level ---------------------------------------------------------------

ALL_CHECKS = (check_referential, check_presence, check_temporal, check_degeneracy)


def _is_substantive(update: dict) -> bool:
    """Does this update actually assert anything?

    pass2a emits one update per (character, scene) — bugonia has 183 scenes x ~52
    characters = 9516 slots, and the overwhelming majority are
    ``presence=absent_unmentioned`` with every list empty. Counting those in the
    denominator turned bugonia's real defect rate (15% of witness claims contradict
    pass1) into a reassuring "0.01 violations per update". Only records that assert
    something can be wrong, so only they are counted.
    """
    return bool(update.get("witnessed_event_ids") or update.get("told")
                or update.get("inferred") or update.get("revisions")
                or update.get("false_beliefs_held"))


def audit(film: FilmRecords) -> dict:
    findings: List[Finding] = []
    for check in ALL_CHECKS:
        findings.extend(check(film))

    slots = sum(1 for _ in _iter_updates(film.first_order))
    records = sum(1 for _, u in _iter_updates(film.first_order) if _is_substantive(u))
    records += sum(1 for _, u in _iter_updates(film.meta_beliefs)
                   if u.get("new_or_changed"))
    # The claims A1-A3 can actually contradict — the honest denominator for "how
    # often is an assertion wrong", independent of how many empty slots surround it.
    claims = 0
    for _, update in _iter_updates(film.first_order):
        claims += len(update.get("witnessed_event_ids") or [])
        claims += len(update.get("told") or [])
        claims += len(update.get("inferred") or [])
        claims += len(update.get("revisions") or [])
    for _, update in _iter_updates(film.meta_beliefs):
        claims += len(update.get("new_or_changed") or [])

    by_check: Dict[str, int] = {}
    by_kind: Dict[str, int] = {}
    for f in findings:
        by_check[f.check] = by_check.get(f.check, 0) + 1
        by_kind[f.kind] = by_kind.get(f.kind, 0) + 1
    high = [f for f in findings if f.severity == "high"]
    return {
        "film_id": film.film_id,
        "has_pass2b": bool(film.meta_beliefs),
        "slots": slots,                 # (character x scene) pairs pass2a emitted
        "records": records,             # updates that assert something
        "claims": claims,               # individual assertions inside them
        "violations": len(findings),
        "high": len(high),
        "low": len(findings) - len(high),
        # Eligibility keys off HIGH only: a low-severity finding records an upstream
        # annotation gap (pass1 under-listing), not a claim that would mislead a
        # gold answer.
        "violations_per_claim": round(len(high) / claims, 3) if claims else 0.0,
        "all_violations_per_claim": round(len(findings) / claims, 3) if claims else 0.0,
        "by_check": by_check,
        "by_kind": by_kind,
        "vindication": vindication_proxy(film),
        "findings": [f.row() for f in findings],
    }
