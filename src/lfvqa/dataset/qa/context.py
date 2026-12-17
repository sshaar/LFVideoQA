"""S0 — context pack (QA_DATAGEN_DESIGN §4, deterministic code).

For a sampled ``(film, q_type, basis record)`` this assembles exactly what the
downstream stages may see, and nothing else:

  * the roster slice — canonical names + aliases for the characters involved
  * the basis pass2 record(s) the question is built from
  * the supporting pass1 scenes (scene_id, location, summary, canonical_events
    with witnesses)
  * the scene->subtitle time alignment (``s_086 -> [4950, 5100]``)
  * the ``name_budget`` — names the film has spoken aloud by the anchor moment

**Never the full script** (leak + cost). Scope is enforced by construction: the pack
ships a bounded scene window, so a leak of *unrelated* film content is impossible
rather than merely discouraged.

What IS enforced here:

1. **Anchored scenes only** (by default). An interpolated span localizes a scene to
   a neighbourhood, not a moment, so a question anchored there cannot honestly claim
   a timestamp. Half of all scenes across the eligible films are anchored (1163 of
   2344), which is ample.

What is NOT enforced, and must not be assumed:

2. **Naming is a three-way split, not a budget.** The design's P1 rule says a question
   may name someone only if the film has named them *by the anchor*. That is too
   strict, and the maintainer overrode it (2026-07-15): the test-taker watches the
   **whole film** and its tools search the whole timeline, so working out who
   "Michelle" is and navigating back to minute 4 is a legitimate multi-hop task. At
   Tier-0, with no video at all, a name also grounds far better than "the woman doing
   yoga in the garden". 44% of forbidden instances were this case.

   * ``name_budget`` — said by the anchor. Safe.
   * ``named_later`` — said later, with the timestamp. **Usable**, but flagged so S6/S7
     can check the rare film where the name *is* the reveal.
   * ``forbidden_names`` — **never** said aloud (``DETECTIVE``, ``WAITER``: role labels
     the screenplay invented). No viewer learns these at any point, so a question using
     one is unanswerable however much of the film you watch. Hard forbid.

   This is separate from two rules it is often confused with, both untouched: Decision
   3's as-of-t binding stops ``identify_speaker`` being an oracle, and S5's scrub stops
   the *agent's trail* naming someone before an observation established it.

3. **These lists are an instruction, not a guarantee.** pass1 summaries and locations
   name characters freely — they are annotations, not the film — so **~58% of packs
   contain a name their own lists withhold** ("MICHELLE'S MANSION - BEDROOM"). The
   names cannot be scrubbed: the basis records *are* the evidence and gold answers cite
   them verbatim. Publishing the lists is what makes the constraint mechanically
   checkable downstream rather than a hope.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

from lfvqa.dataset.qa.records import FilmRecords
from lfvqa.dataset.qa.timeline import Timeline

#: Pass-1 scenes either side of the basis scene, for context. Kept tight: the pack is
#: a prompt input, and every extra scene is both cost and leak surface.
CONTEXT_WINDOW = 1


@dataclass
class ContextPack:
    film_id: str
    q_type: str
    holder: str
    anchor: dict                       # {scene_id, t_start, t_end, anchored}
    basis: List[dict] = field(default_factory=list)
    scenes: List[dict] = field(default_factory=list)
    roster: Dict[str, List[str]] = field(default_factory=dict)
    #: Names the film has spoken aloud by the anchor — unambiguously safe to use.
    name_budget: List[str] = field(default_factory=list)
    #: Characters the film NEVER names aloud (role labels the screenplay invented:
    #: DETECTIVE, WAITER). No viewer learns these at any point, so a question using
    #: one is unanswerable however much of the film you watch. Hard forbid — this is
    #: the list S5's leak scrub and S6's gates check the question against.
    forbidden_names: List[str] = field(default_factory=list)
    #: Characters named later than this anchor, as ``{name, named_at}``. Usable: the
    #: test-taker watches the WHOLE film and its tools search the whole timeline, so
    #: working out who "Michelle" is and navigating back is a legitimate multi-hop
    #: task — and at Tier-0, with no video, a name grounds far better than "the woman
    #: doing yoga". Flagged rather than silently allowed so S6/S7 can spot-check the
    #: rare film where the *name itself* is the reveal.
    named_later: List[dict] = field(default_factory=list)
    #: The anchor scene's location, and how many OTHER scenes in the film share it
    #: with the holder present. ``anchor_location_rivals == 0`` means naming the
    #: place pins the moment down; higher means the anchor needs a distinguishing
    #: detail. See :func:`location_rivals`.
    anchor_location: str = ""
    anchor_location_rivals: int = 0
    notes: List[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"film_id": self.film_id, "q_type": self.q_type, "holder": self.holder,
                "anchor": self.anchor, "basis": self.basis, "scenes": self.scenes,
                "roster": self.roster, "name_budget": self.name_budget,
                "forbidden_names": self.forbidden_names,
                "named_later": self.named_later,
                "anchor_location": self.anchor_location,
                "anchor_location_rivals": self.anchor_location_rivals,
                "notes": self.notes}

    @classmethod
    def from_json(cls, data: dict) -> "ContextPack":
        return cls(film_id=data["film_id"], q_type=data["q_type"],
                   holder=data["holder"], anchor=data["anchor"],
                   basis=data.get("basis", []), scenes=data.get("scenes", []),
                   roster=data.get("roster", {}),
                   name_budget=data.get("name_budget", []),
                   forbidden_names=data.get("forbidden_names", []),
                   named_later=data.get("named_later", []),
                   anchor_location=data.get("anchor_location", ""),
                   anchor_location_rivals=data.get("anchor_location_rivals", 0),
                   notes=data.get("notes", []))


def _roster_slice(film: FilmRecords, names: Iterable[str]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for name in names:
        entry = film.roster.get(name)
        if entry is not None:
            out[name] = [a for a in entry.get("aliases", []) or [] if a]
        elif name:
            out[name] = []
    return out


def _scene_slice(film: FilmRecords, scene_id: str, window: int = CONTEXT_WINDOW) -> List[dict]:
    ordered = [s.get("scene_id") for s in film.scenes]
    if scene_id not in ordered:
        return []
    i = ordered.index(scene_id)
    lo, hi = max(0, i - window), min(len(ordered), i + window + 1)
    out = []
    for scene in film.scenes[lo:hi]:
        out.append({
            "scene_id": scene.get("scene_id"),
            "location": scene.get("location", ""),
            "summary": scene.get("summary", ""),
            "canonical_events": [
                {"event_id": e.get("event_id"), "description": e.get("description"),
                 "participants": e.get("participants", []), "witnesses": e.get("witnesses", [])}
                for e in scene.get("canonical_events", []) or []
            ],
        })
    return out


#: Meta-belief types (pass 2b) whose records name a target character in ``about``
#: and are therefore joinable to that target's own pass-2a state. Q4, Q5, Q6 and
#: N2 are built from these.
META_TYPES = ("Q4", "Q5", "Q6", "N2")

#: Fields of the target's own pass-2a update worth showing the drafter. ``presence``
#: and ``emotional_state`` are omitted: they carry no epistemic content and the pack
#: is a prompt input, where every extra field is cost and leak surface.
_TARGET_FIELDS = ("false_beliefs_held", "told", "inferred", "revisions")


def target_state(film: FilmRecords, about: str, scene_id: str) -> Optional[dict]:
    """What the *target of a meta-belief* actually believes, at the same scene.

    A Q5 record says "C believes D believes P". Whether that is an interesting
    question turns entirely on something the record does not contain: **does D
    actually believe P?** Pass-2b's ``new_or_changed`` entries are
    ``{about, claim, type, source, basis, confidence}`` — there is no field that
    can say the belief is false, disputed or revised, so a Q4/Q5/Q6/N2 pack built
    from them alone cannot express epistemic tension at all. That is 38% of the
    shipped corpus, and it is why `select.score()` had nothing to rank on and why
    the drafter produced questions like "what does Camilla think Heather believes
    about the marijuana" off one visible action.

    The information was never missing, only unjoined: pass 2a holds D's own state
    for the same film at the same scene, and Q1/Q3/Q8/N1 already read it. This is
    the join. Returns None when the target has no pass-2a record there, which is
    itself worth knowing — a model of a mind the corpus never modelled.
    """
    timeline = (film.first_order or {}).get(about)
    if not timeline:
        return None
    for update in timeline.get("updates", []) or []:
        if update.get("scene_id") != scene_id:
            continue
        out = {"about": about, "scene_id": scene_id}
        for key in _TARGET_FIELDS:
            value = update.get(key)
            if value:
                out[key] = value
        return out if len(out) > 2 else None
    return None


def join_target_state(film: FilmRecords, basis: List[dict],
                      scene_id: str) -> List[dict]:
    """Attach each meta record's target's own pass-2a state, in place of nothing.

    Adds two keys per record:

    ``target_state``
        D's own ``false_beliefs_held`` / ``told`` / ``inferred`` / ``revisions`` at
        this scene, so the drafter can see whether C's model of D matches D.
    ``target_holds_false_belief``
        A cheap, honest boolean: does D hold *any* false belief here? It does NOT
        claim C's specific model of D is wrong — deciding that is a semantic
        comparison of two free-text claims, which needs a model and does not belong
        in deterministic pack code. It says only that tension is *available* at
        this moment, which is what ranking needs.
    """
    out = []
    for record in basis:
        about = record.get("about")
        if not isinstance(about, str) or not about:
            out.append(record)
            continue
        # N2 is an arc: its records span scenes and each carries its own scene_id,
        # so joining them all at the anchor would compare D's late state against
        # C's early model of D.
        where = record.get("scene_id") or scene_id
        state = target_state(film, about, where)
        joined = dict(record)
        if state:
            joined["target_state"] = state
            joined["target_holds_false_belief"] = bool(state.get("false_beliefs_held"))
        out.append(joined)
    return out


def name_forms(name: str, roster: Dict[str, Sequence[str]]) -> set:
    """Every spelling of ``name``, case-folded — canonical plus roster aliases.

    Lives here rather than in :mod:`lfvqa.dataset.qa.packgate` because the pack
    builder needs it too and packgate already imports from this module; the other
    direction would be a cycle.

    Case folding is not cosmetic: belief records name characters in the
    screenplay's uppercase (``ART DONALDSON``) while pass-1 events use title case
    (``Art Donaldson``), and the two are inconsistent *across films*.
    """
    forms = {(name or "").strip().lower()}
    for alias in roster.get(name, ()) or ():
        if alias:
            forms.add(str(alias).strip().lower())
    forms.discard("")
    return forms


def present_at(name: str, event: dict, roster: Dict[str, Sequence[str]]) -> bool:
    """Is ``name`` a participant in or witness to ``event``?"""
    who = {str(w).strip().lower()
           for w in list(event.get("witnesses") or [])
           + list(event.get("participants") or []) if w}
    return bool(name_forms(name, roster) & who)


def location_rivals(film: FilmRecords, scene_id: str, holder: str) -> int:
    """Other scenes in the film at this scene's location where ``holder`` appears.

    0 means the location alone pins the moment down. Anything higher means it does
    not, and an anchor that says only "in the utility hallway" is ambiguous.

    This is the one fact the drafter cannot possibly work out for itself. It sees a
    3-scene window (``CONTEXT_WINDOW``) out of a ~120-scene film, so it has no way
    to know that ``CORNER SUITE 2`` occurs three times or that ``PHIL'S TIRE TOWN
    CHALLENGER`` occurs eleven — and P1-v2 asks it for a 12-word anchor naming a
    place. Measured over the gate-passing pool: **56% of packs have at least one
    rival**, and 612 have six or more. Shipping the count (not the scenes: that
    would be leak surface and cost) is what makes the anchor rule satisfiable.
    """
    scenes = film.scenes or []
    here = next((s.get("location") for s in scenes
                 if s.get("scene_id") == scene_id), None)
    if not here:
        return 0
    roster = {k: (v.get("aliases") or []) for k, v in (film.roster or {}).items()}
    rivals = 0
    for scene in scenes:
        if scene.get("scene_id") == scene_id or scene.get("location") != here:
            continue
        if any(present_at(holder, e, roster)
               for e in (scene.get("canonical_events") or [])):
            rivals += 1
    return rivals


def _mentioned(record: dict) -> List[str]:
    """Character names a basis record refers to, for the roster slice."""
    names: List[str] = []
    for key in ("about", "source_character", "deceiver", "deceived"):
        value = record.get(key)
        if isinstance(value, str) and value:
            names.append(value)
    return names


def build_pack(film: FilmRecords, timeline: Timeline, q_type: str, holder: str,
               scene_id: str, basis: List[dict],
               anchored_only: bool = True) -> Optional[ContextPack]:
    """Assemble the pack for one (film, q_type, basis) sample.

    Returns None when the sample cannot be honestly anchored — an unanchored scene
    under ``anchored_only``, or a scene with no time span at all. Returning None
    rather than a degraded pack keeps the decision here instead of leaving a
    downstream prompt to notice.
    """
    span = timeline.span(scene_id)
    if span is None:
        return None
    if anchored_only and not span.get("anchored"):
        return None

    notes: List[str] = []
    if not span.get("anchored"):
        notes.append("anchor is INTERPOLATED between aligned neighbours — the span "
                     "localizes the scene to a neighbourhood, not a moment; do not "
                     "phrase the question as if the timestamp were observed")

    if q_type in META_TYPES:
        basis = join_target_state(film, basis, scene_id)

    if q_type in ARC_TYPES:
        basis, dropped = thin_arc(basis)
        if dropped:
            notes.append(f"arc THINNED: {dropped} intermediate moment(s) dropped to fit "
                         f"the prompt (first and last kept). The trajectory is intact but "
                         f"this is no longer the complete record — do not ask for an "
                         f"exhaustive list")

    names = {holder}
    for record in basis:
        names.update(_mentioned(record))
    scenes = _scene_slice(film, scene_id)
    for scene in scenes:
        for event in scene["canonical_events"]:
            names.update(event.get("witnesses", []) or [])

    # Fold the index's name space onto the roster's. Two mismatches to absorb:
    #   * case — the index keys named_at by script-parsing's canonical names (mixed
    #     case: "Ani", "Michelle") while the belief roster is uppercase. On anora only
    #     23 of 36 match exactly; all 36 match case-folded.
    #   * aliases — the index names a character however the film says it, so "Michelle"
    #     and "MICHELLE FULLER" arrive as two entries and both would be listed as
    #     separate people in the budget. A character is named once ANY of their forms
    #     is spoken.
    spoken = {b.lower(): b for b in timeline.name_budget(span["t_end"])}
    all_named = {k.lower(): v for k, v in timeline.named_at.items()}
    canonical_of = {}
    for canon, entry in film.roster.items():
        canonical_of[canon.lower()] = canon
        for alias in entry.get("aliases", []) or []:
            canonical_of[str(alias).lower()] = canon

    def forms_of(name: str) -> set:
        out = {name.lower()}
        out.update(str(a).lower() for a in
                   (film.roster.get(name, {}) or {}).get("aliases", []) or [])
        return out

    def first_named(name: str) -> Optional[float]:
        """When the film first says any of this character's names, or None if never."""
        times = [all_named[f] for f in forms_of(name)
                 if all_named.get(f) is not None]
        return min(times) if times else None

    budget = sorted({canonical_of.get(low, shown) for low, shown in spoken.items()})

    # Three-way split. Only NEVER-named is a hard forbid: no viewer learns those at
    # any point. A name the film says later is fair game — the test-taker watches the
    # whole film — but the anchor precedes the reveal, so it is flagged for S6/S7 to
    # check the rare case where the name itself is the twist.
    forbidden, later = [], []
    for name in sorted(n for n in names if n):
        if any(f in spoken for f in forms_of(name)):
            continue
        when = first_named(name)
        if when is None:
            forbidden.append(name)
        else:
            later.append({"name": name, "named_at": round(when, 3)})

    if forbidden:
        notes.append(f"NEVER named aloud in this film — describe visually, a question "
                     f"using these names is unanswerable by any viewer: "
                     f"{', '.join(forbidden)}")
    if later:
        notes.append("named only AFTER this anchor: " +
                     ", ".join(f'{d["name"]} (at {d["named_at"]:.0f}s)' for d in later) +
                     ". Usable — the viewer sees the whole film — but check the name is "
                     "not itself the reveal")

    rivals = location_rivals(film, scene_id, holder)
    here = next((sc.get("location") for sc in film.scenes
                 if sc.get("scene_id") == scene_id), "") or ""
    if rivals:
        notes.append(
            f"AMBIGUOUS LOCATION: {rivals} other scene(s) in this film are also at "
            f"{here!r} with {holder} present. Naming the place alone does NOT pin "
            f"this moment down — add a distinguishing detail that is not an outcome "
            f"(a time, another person present, an object).")

    return ContextPack(
        film_id=film.film_id, q_type=q_type, holder=holder,
        anchor={"scene_id": scene_id, "t_start": span["t_start"],
                "t_end": span["t_end"], "anchored": span["anchored"]},
        basis=basis, scenes=scenes,
        roster=_roster_slice(film, sorted(names)),
        # Every name the film has spoken by the anchor, NOT just the ones named in
        # the basis's structured fields. The budget is what S1 *may* say, and claims
        # are free text ("Smoke is lying") — intersecting it with fields we happened
        # to parse would withhold a name the question legitimately needs.
        name_budget=budget,
        forbidden_names=forbidden,
        named_later=later,
        anchor_location=here,
        anchor_location_rivals=rivals,
        notes=notes,
    )


# --- basis enumeration -------------------------------------------------------
#
# Source fields are the AUTHORITY in documentations/character_belief_qa_dataset_design.md
# §3 (the per-type table), not the summary in QA_DATAGEN_DESIGN §2.1. The two differ,
# and building from the summary silently produced wrong packs: Q7 is *deception
# detection* and needs told.believed_by_c=False, but the summary's "ToldProposition.
# believed_by_c" reads as "any told record" — which is 245 of bugonia's 262.
#
#   Q1  cohort knowledge split   pass1.witnesses ∩ pass2a.false_beliefs_held per character
#   Q2  realization moment       pass2a.revisions
#   Q3  in-scene false belief    pass2a.false_beliefs_held
#   Q4  source attribution       pass2b.MetaBelief.source
#   Q5  first-order ToM          pass2b.MetaBelief.type=first_order_about_d
#   Q6  higher-order ToM         pass2b.MetaBelief.type=about_third_party
#   Q7  deception detection      pass2a.told.believed_by_c=False
#   Q8  temporal ordering        per-character pass2a updates over time  (arc)
#   N1  epistemic-arc summary    whole FirstOrderTimeline                 (arc)
#   N2  relationship evolution   whole MetaBeliefTimeline filtered about=Y (arc)
#   N3  causal chain             Revision.trigger_event_ids joined to canonical events
#
# Not implemented here: Q9 (counterfactual — demoted to ≤3% and its gold is not
# directly checkable against a pass2 field), Q10 (motivation triangulation — needs a
# cross-record join the design does not pin down), N5 (abstention — needs probing for
# *absent* nodes, a different construction), and N4 (needs deceiver→deceived
# records the extractor does not produce).

#: Types asked about a single moment: one pack per (holder, scene).
SCENE_TYPES = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "N3")
#: Long-form types asked about a whole arc ("trace everything X comes to know across
#: the film"; "how X's model of Y changes"). One pack per character (or per pair),
#: carrying the entire timeline — packing these per-scene would ask for a film-long
#: summary while showing one scene's worth of evidence.
ARC_TYPES = ("Q8", "N1", "N2")

#: Q1 collapses to "did one person see it?" below this. The design's own floor:
#: "≥ 3 named characters, ≥ 2 different knowledge states".
Q1_MIN_CHARACTERS = 3
Q1_MIN_KNOWLEDGE_STATES = 2

#: An arc needs a trajectory. N1 ("trace everything X comes to know across the film",
#: L_min 8) and Q8 ("order these discoveries") are meaningless for a character with
#: one update — bugonia's CHRIS has exactly one, and packing it asked for a film-long
#: epistemic history off a single scene.
ARC_MIN_MOMENTS = 3

#: ...and it has to fit in a prompt. An uncapped arc reached 84 updates / 127KB
#: (~32k tokens) for one pack, which does not fit the served context at all
#: (slurm/serve pins MAX_MODEL_LEN=22000). Capped arcs keep the first and last
#: moments and thin the middle evenly, so the trajectory survives even though the
#: record does not, and the pack says so.
ARC_MAX_MOMENTS = 24


def thin_arc(records: List[dict], cap: int = ARC_MAX_MOMENTS) -> tuple:
    """Cap an arc to ``cap`` records, keeping the ends and thinning the middle evenly.

    Returns ``(records, dropped)``. Keeping the first and last matters: an epistemic
    arc question is about where the character started and ended up, so trimming from
    either end changes the answer, whereas thinning the middle only coarsens it.
    """
    if len(records) <= cap:
        return records, 0
    keep_idx = {0, len(records) - 1}
    step = (len(records) - 1) / (cap - 1)
    keep_idx.update(int(round(i * step)) for i in range(cap))
    kept = [records[i] for i in sorted(keep_idx)[:cap]]
    return kept, len(records) - len(kept)


def _last_anchored(tl_updates: List[dict], timeline: Timeline) -> str:
    """The character's last update that lands on an aligned scene.

    An arc question is anchored at the end of the arc: by then the film has spoken
    the most names, so the budget is widest and the summary can refer to people
    normally.
    """
    best = ""
    for update in tl_updates:
        scene_id = update.get("scene_id", "")
        if timeline.is_anchored(scene_id):
            best = scene_id
    return best


def enumerate_basis(film: FilmRecords, q_type: str,
                    timeline: Optional[Timeline] = None) -> Iterable[tuple]:
    """Yield ``(holder, scene_id, [basis records])`` for every candidate sample."""
    if q_type == "Q1":
        # Cohort split: at one scene, who knows and who does not. Needs a real cohort
        # — the design's floor is >=3 named characters in >=2 knowledge states, below
        # which it "collapses to a single witness check".
        for scene in film.scenes:
            scene_id = scene.get("scene_id", "")
            cohort = []
            for holder, tl in (film.first_order or {}).items():
                update = next((u for u in tl.get("updates", []) or []
                               if u.get("scene_id") == scene_id), None)
                if not update:
                    continue
                false_held = update.get("false_beliefs_held") or []
                witnessed = update.get("witnessed_event_ids") or []
                if false_held or witnessed:
                    cohort.append({"character": holder,
                                   "witnessed_event_ids": witnessed,
                                   "false_beliefs_held": false_held,
                                   "knows": bool(witnessed) and not false_held})
            states = {c["knows"] for c in cohort}
            if len(cohort) >= Q1_MIN_CHARACTERS and len(states) >= Q1_MIN_KNOWLEDGE_STATES:
                yield cohort[0]["character"], scene_id, cohort
    elif q_type == "Q2":
        for holder, tl in (film.first_order or {}).items():
            for update in tl.get("updates", []) or []:
                revs = update.get("revisions") or []
                if revs:
                    yield holder, update.get("scene_id", ""), revs
    elif q_type == "Q3":
        for holder, tl in (film.first_order or {}).items():
            for update in tl.get("updates", []) or []:
                false_held = update.get("false_beliefs_held") or []
                if false_held:
                    yield holder, update.get("scene_id", ""), [
                        {"false_belief": fb, "scene_id": update.get("scene_id")}
                        for fb in false_held]
    elif q_type == "Q7":
        # Deception detection. The design's own bar (§5.5) is that NEITHER axis —
        # "is P true", "does C buy it" — is determinable without the film. Taking only
        # believed_by_c=False packs satisfied that per question but broke it per
        # dataset: every Q7 gold said "rejected" (7 of the first run's 9 opened with a
        # flat "No"), so the question TYPE leaked the polarity. Three update shapes
        # restore a real prior (counts across 115 extracted films, 2026-07-23):
        #   * mixed (3,292) — the hearer buys some claims and rejects others in the
        #     same update. The sorting itself is the question; best case, so the
        #     basis keeps both sides in told order.
        #   * rejected-only (1,011) — the classic detection case, as before.
        #   * accepted-only — the contrast class, but GATED: 11,543 of 22,599 are
        #     mundane true tells, and enumerating "any told record" is exactly the
        #     §3-vs-summary mistake this block has always warned about. Kept (11,056)
        #     only when the update also carries false_beliefs_held (the hearer is
        #     provably credulous at this moment) or the speaker is elsewhere rejected
        #     by this hearer (mixed credibility — "did X buy it this time?").
        # An update is exactly one of the three, so Q7 stays one pack per
        # (holder, scene) and no downstream cache key or example id collides.
        # lfvqa.dataset.qa.select reads the polarity off the basis to balance what gets drafted.
        for holder, tl in (film.first_order or {}).items():
            updates = tl.get("updates", []) or []
            liar_sources = {t.get("source_character") for u in updates
                            for t in u.get("told") or []
                            if t.get("believed_by_c") is False}
            for update in updates:
                told = [t for t in update.get("told") or []
                        if isinstance(t.get("believed_by_c"), bool)]
                rejected = [t for t in told if t["believed_by_c"] is False]
                accepted = [t for t in told if t["believed_by_c"] is True]
                if rejected:
                    yield holder, update.get("scene_id", ""), told
                elif accepted and (update.get("false_beliefs_held")
                                   or any(t.get("source_character") in liar_sources
                                          for t in accepted)):
                    yield holder, update.get("scene_id", ""), accepted
    elif q_type == "Q4":
        for holder, tl in (film.meta_beliefs or {}).items():
            for update in tl.get("updates", []) or []:
                mbs = [m for m in update.get("new_or_changed") or [] if m.get("source")]
                if mbs:
                    yield holder, update.get("scene_id", ""), mbs
    elif q_type in ("Q5", "Q6"):
        want = "first_order_about_d" if q_type == "Q5" else "about_third_party"
        for holder, tl in (film.meta_beliefs or {}).items():
            for update in tl.get("updates", []) or []:
                mbs = [m for m in update.get("new_or_changed") or []
                       if m.get("type") == want]
                if mbs:
                    yield holder, update.get("scene_id", ""), mbs
    elif q_type == "N3":
        # Causal chain: "what chain of events leads X to do/believe Z" —
        # canonical_events joined to *Inference.basis* AND Revision.trigger_event_ids.
        # Taking revisions alone made N3 a byte-identical twin of Q2 (realization
        # moment); the inference half is what makes it a chain question rather than a
        # "when did they realize" question.
        for holder, tl in (film.first_order or {}).items():
            for update in tl.get("updates", []) or []:
                chain = [{**r, "link": "revision"} for r in update.get("revisions") or []
                         if r.get("trigger_event_ids")]
                chain += [{**i, "link": "inference"} for i in update.get("inferred") or []
                          if i.get("basis")]
                if chain:
                    yield holder, update.get("scene_id", ""), chain
    elif q_type in ("N1", "Q8"):
        # N1 traces the whole arc; Q8 asks for the ORDER of the same learning events.
        # Both need the full timeline, so they share enumeration — but Q8 needs enough
        # distinct moments to be orderable at all.
        if timeline is None:
            raise ValueError(f"{q_type} is an arc type and needs the timeline to anchor")
        for holder, tl in (film.first_order or {}).items():
            updates = [u for u in tl.get("updates", []) or []
                       if u.get("told") or u.get("inferred") or u.get("revisions")
                       or u.get("witnessed_event_ids")]
            if len({u.get("scene_id") for u in updates}) < ARC_MIN_MOMENTS:
                continue     # not an arc — see ARC_MIN_MOMENTS
            anchor = _last_anchored(updates, timeline)
            if updates and anchor:
                yield holder, anchor, updates
    elif q_type == "N2":
        if timeline is None:
            raise ValueError("N2 is an arc type and needs the timeline to anchor")
        for holder, tl in (film.meta_beliefs or {}).items():
            # One arc per (holder, target): "how X's model of Y changes" is a
            # question about a relationship, not about a character.
            by_target: Dict[str, List[dict]] = {}
            scenes_of: Dict[str, List[dict]] = {}
            for update in tl.get("updates", []) or []:
                for mb in update.get("new_or_changed") or []:
                    target = mb.get("about")
                    if not target:
                        continue
                    by_target.setdefault(target, []).append({**mb, "scene_id": update.get("scene_id")})
                    scenes_of.setdefault(target, []).append(update)
            for target, records in by_target.items():
                anchor = _last_anchored(scenes_of[target], timeline)
                # "How X's model of Y changes" needs the model to actually change.
                if anchor and len({r.get("scene_id") for r in records}) >= ARC_MIN_MOMENTS:
                    yield holder, anchor, records
    else:
        raise ValueError(f"no basis enumeration for q_type {q_type!r} "
                         f"(N4 is deferred — the extractor produces no deception records)")


def packs_for(film: FilmRecords, timeline: Timeline, q_type: str,
              anchored_only: bool = True, limit: Optional[int] = None) -> List[ContextPack]:
    out: List[ContextPack] = []
    for holder, scene_id, basis in enumerate_basis(film, q_type, timeline):
        pack = build_pack(film, timeline, q_type, holder, scene_id, basis,
                          anchored_only=anchored_only)
        if pack is not None:
            out.append(pack)
            if limit and len(out) >= limit:
                break
    return out
