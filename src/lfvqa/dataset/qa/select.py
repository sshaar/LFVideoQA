"""Pack selection — decide WHAT to draft before paying for a single call.

    python -m lfvqa.dataset.qa.select --report              # score the persisted packs, spend nothing
    python -m lfvqa.dataset.qa.select --report --sample 200 # ...and preview exactly that draw

The pool is ~19k packs and Phase 3 needs ~1,500 questions, so the corpus is never
drafted whole — WHICH packs get the budget decides the dataset. S1 used to pick
uniformly at random within each (film, q_type) cell. Uniform is fair but blind,
and it pays full price for three measurable pathologies:

  * **near-duplicates** — a false belief persists across consecutive scenes, so one
    (film, holder) contributes many packs that differ only in anchor. Two of them
    become the same question asked twice, at ~2k tokens each.
  * **thin packs** — a lone one-line proposition, or a cast that is mostly
    forbidden names, drafts a vague question. 15/108 first-run rubrics collapsed
    to a single positive item, and the README already calls the fix "upstream of
    S3": stop anchoring questions on lone facts.
  * **constant priors** — every old-style Q7 pack encoded "hearer rejects", so 7/9
    golds opened with a flat "No" and the type itself leaked the answer.
  * **concentration** — ranking says which pack of a kind to draft and never how
    many questions one moment deserves, so a 100-question draw for one film put
    21 of them on a single scene of conclave-2024 and never visited 11 others.
    See COVERAGE below and :func:`_coverage_draw`.

Everything here is deterministic code over the pack alone — no model, no API, no
cost — and seeded, so the same arguments give the same draw (the property
`lfvqa.dataset.qa.pack` already promises). The cell round-robin is kept from the original
sampler: every film and every type contributes before any contributes twice,
because a plain ranked-global take would hand the whole budget to Q4 on the
biggest films. Scoring only changes the order WITHIN a cell: best-first instead
of shuffled, with near-duplicates suppressed and Q7 polarity interleaved.

COVERAGE (default since 2026-08-19) adds the axis the round-robin never had. A
cell still gets its even turn, but when its turn comes it offers the pack that
adds most to what has already been drawn — its score discounted by how often that
scene, that holder and that decile of runtime are already in the set — instead of
simply the next one down its list. "100 questions about a film" now walks the
film. Pass ``--select scored`` for the pre-coverage arm.

One thing to be careful reading: a pool cap is NOT a sample. ``packs_for(limit=N)``
truncates the enumeration, which is holder-major, so ``--pool-per-cell 40`` did not
take 40 representative packs — it took the first 40 and made 10 of challengers'
26 belief-holders unreachable. The discarded half scored identically to the kept
half (median 0.69 vs 0.69). Cap after ranking with :func:`cap_cells` instead, or
not at all: enumerating a film whole costs 0.2s.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple


from lfvqa.dataset.qa.context import ARC_MAX_MOMENTS, ARC_TYPES, ContextPack
from lfvqa.dataset.qa.packgate import record_has_tension, refusals

from lfvqa import paths

PACK_DIR = paths.PACKS_DIR

#: Two packs in the same (film, q_type) cell whose basis text overlaps this much
#: are the same question twice; the lower-scoring one is dropped. 0.6 keeps
#: legitimately related-but-different moments (a belief plus its later revision
#: share vocabulary) while catching the persisting-belief repeats.
DEDUP_JACCARD = 0.6

#: Free-text fields a basis record can carry its content in, across all Q-types.
_TEXT_KEYS = ("proposition", "claim", "false_belief", "prior_belief", "revised_to",
              "description")

#: List-valued fields on a pass-2a update whose ITEMS carry the text. The arc types
#: (Q8, N1, N2) ship one such update per scene, so their propositions live here
#: rather than at the top level. Named explicitly rather than recursing blindly:
#: `basis` and `witnessed_event_ids` are event-id lists and must never be read as
#: prose.
_NESTED_KEYS = ("told", "inferred", "revisions", "false_beliefs_held",
                "new_or_changed", "updates")


# --- features ----------------------------------------------------------------

def basis_text(basis: List[dict]) -> List[str]:
    """Every free-text proposition a basis carries, at any nesting depth.

    Flat for the scene types — a Q3 record IS ``{false_belief, scene_id}`` — but the
    arc types (Q8, N1, N2) carry a pass-2a *update* per scene and keep their text
    one level down, in ``told[].proposition``, ``inferred[].claim``,
    ``revisions[].prior_belief`` and ``false_beliefs_held[]``.

    Reading only the top level therefore returned **nothing at all** for every arc
    pack, and three things quietly depended on it:

    * ``_dedup`` never suppressed a near-duplicate in a Q8/N1/N2 cell, because an
      empty signature short-circuits the jaccard test;
    * ``select``'s cross-type dedup could not see that N1 and Q8 draw byte-identical
      basis records — which is how the first P1-v2 batch drew both for ``CLIFF
      s_111`` and produced two near-identical questions;
    * ``score``'s ``substance`` term was 0.0 for every arc pack regardless of
      content, docking the full 0.20 weight from three whole types.

    ``false_beliefs_held`` is a list of bare strings; the rest are lists of dicts.
    Both are handled, and the walk is depth-limited to what the schemas actually
    nest rather than being fully recursive, so a deep ``basis``/``witnessed_event_ids``
    id list can never leak in as prose.
    """
    out: List[str] = []

    def take(value) -> None:
        if isinstance(value, str) and value:
            out.append(value)

    for record in basis:
        if not isinstance(record, dict):
            take(record)
            continue
        for key, value in record.items():
            if key in _TEXT_KEYS:
                take(value)
            elif key in _NESTED_KEYS and isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        for sub in _TEXT_KEYS:
                            take(item.get(sub))
                    else:
                        take(item)          # false_beliefs_held: bare strings
    return out


def _tokens(texts: List[str]) -> FrozenSet[str]:
    toks = set()
    for text in texts:
        toks.update(w for w in "".join(c.lower() if c.isalnum() else " "
                                       for c in text).split() if len(w) > 3)
    return frozenset(toks)


def q7_polarity(pack: ContextPack) -> Optional[str]:
    """'mixed' | 'rejected' | 'accepted' for a Q7 pack, None otherwise.

    Read off the basis rather than stored on the pack: the basis IS the fact,
    and a stored copy could silently disagree with it.
    """
    if pack.q_type != "Q7":
        return None
    seen = {t.get("believed_by_c") for t in pack.basis}
    if seen == {False}:
        return "rejected"
    if seen == {True}:
        return "accepted"
    return "mixed"


def _type_bonus(pack: ContextPack) -> float:
    """0..1: does this pack have the tension its OWN question type runs on?

    Each type's bonus rewards the thing that makes that type's reasoning
    non-trivial — a Q1 with everyone in the same knowledge state, or an N1 arc
    where nothing is ever revised, is the type in name only.
    """
    basis, q = pack.basis, pack.q_type
    if not basis:
        return 0.0
    if q == "Q1":
        # A cohort split is interesting in proportion to how split it is:
        # 4p(1-p) is 1.0 at 50/50 and falls toward 0 as one side dominates.
        knowing = sum(1 for c in basis if c.get("knows")) / len(basis)
        return 4 * knowing * (1 - knowing)
    if q in ("Q2", "N3"):
        # A revision/chain the record ties to concrete events is checkable;
        # one without links grades on vibes.
        linked = sum(1 for r in basis if r.get("trigger_event_ids") or r.get("basis"))
        return linked / len(basis)
    if q == "Q3":
        return min(len({r.get("false_belief") for r in basis}), 3) / 3
    if q == "Q4":
        # Source attribution is only a question when >1 source kind is in play.
        return min(len({r.get("source") for r in basis}), 2) / 2
    if q in ("Q5", "Q6"):
        grounded = sum(1 for r in basis if r.get("basis")) / len(basis)
        targets = min(len({r.get("about") for r in basis}), 2) / 2
        return 0.5 * grounded + 0.5 * targets
    if q == "Q7":
        # Mixed is the premier form — the hearer's sorting of claims is itself
        # the question, so the polarity prior is broken per question, not just
        # across the dataset. The two pure forms rank equal to each other; the
        # interleave below balances them.
        return {"mixed": 1.0, "rejected": 0.6, "accepted": 0.6}[q7_polarity(pack)]
    if q in ("Q8", "N1"):
        # An arc where beliefs get REVISED beats monotone accumulation: ordering
        # or tracing what never changed is list recall, not epistemics.
        return sum(1 for r in basis if r.get("revisions")) / len(basis)
    if q == "N2":
        return min(len({r.get("scene_id") for r in basis}), 8) / 8
    return 0.5


def tension(pack: ContextPack) -> float:
    """Fraction of basis records where a belief is false, disputed or revised.

    The component the first version of this function did not have, and the reason
    it ranked "Camilla thinks Heather believes smoking is allowed here, because
    Jess tossed her a lighter" first in its cell. Everything else in
    :func:`score` measures how *rich* a pack is — long claims, several records, a
    named cast, witnessed events. None of it asks whether a careful viewer could
    get the question wrong, which is the only property that makes a benchmark item
    discriminate.

    For Q4/Q5/Q6/N2 this reads ``target_holds_false_belief``, which exists only
    because :func:`lfvqa.dataset.qa.context.join_target_state` puts it there. Before
    that join those four types — 38% of the shipped corpus — had no field that
    could carry the answer, so this term would have returned 0.0 for every one of
    them. It now separates 45–58% of their packs from the rest.
    """
    if not pack.basis:
        return 0.0
    return sum(record_has_tension(r) for r in pack.basis) / len(pack.basis)


#: A pack carries full substance at this many basis records and this many distinct
#: propositions; below either, :func:`substance` scales down in proportion.
#:
#: Both thresholds are read off a blind hand grade (2026-08-20): 60 packs, 30 either
#: side of the supply page's saturation knee across five films, positions hidden,
#: graded 0-2 on whether the pack could carry a non-trivial question. Mean grade ran
#: 0.23 for one-record packs, 0.83 at two, 1.44 at three or four, 1.58 at five or
#: more; by distinct proposition, 0.12 / 0.67 / 1.41 / 1.83 over 1, 2-3, 4-7 and 8+.
#: Clipped at these thresholds the pair tracks the hand grades at r=+0.73, against
#: +0.23 for :func:`score` and -0.03 for :func:`tension` on the same 60.
SUBSTANCE_RECORDS = 3
SUBSTANCE_PROPS = 4


def substance(pack: ContextPack) -> float:
    """0..1: is there enough material here for the question to be worth asking?

    Deliberately NOT part of :func:`score` and NOT consulted by :func:`select` —
    the shipped corpus was drawn by the sampler as it stands, and a floor here
    would move that draw. It exists for measurement: ``build_supply_page`` uses it
    to decide when a film's material has run out, because "how many distinct
    scenes has the draw touched" turned out to be the wrong question (a scene with
    six characters supports six belief questions, and the arc types are not
    scene-scoped at all — 16 of ``bottoms-2023``'s live questions anchor on
    ``s_066``, one arc per holder).

    Two terms rather than one because they measure different failures. Records are
    the people or moments the question can compare — a Q1 with one record has no
    cohort to split. Propositions are what there is to be right or wrong about.
    A pack can fail either way, and the hand grades penalised both.
    """
    props = len(set(basis_text(pack.basis)))
    return round(0.5 * min(1.0, props / SUBSTANCE_PROPS)
                 + 0.5 * min(1.0, len(pack.basis) / SUBSTANCE_RECORDS), 6)


def score(pack: ContextPack) -> float:
    """Deterministic interestingness in [0, 1]. Higher drafts first.

    Weights are judgment, not fit — there is no labelled 'interesting' set to
    regress on. The components are the failure modes observed on the first run
    (module docstring), each normalised to [0, 1].

    ``tension`` was added 2026-08-17 at 0.20, taken proportionally from the four
    structural terms. Two things it does NOT do, deliberately: it does not gate
    (a corpus of only dramatic beliefs is its own bias — see
    :mod:`lfvqa.dataset.qa.packgate` for what is refused outright), and it does not
    dominate, because a pack can carry a false belief and still be unaskable.
    Scores from before this change are not comparable to scores after it.
    """
    texts = basis_text(pack.basis)
    mean_len = sum(map(len, texts)) / len(texts) if texts else 0.0
    # 'Michelle is a high-ranking official in the Andromedan royal court' (58ch)
    # anchors a specific question; 'accepted' (8ch) anchors nothing. Saturates at
    # 80ch — longer is not more interesting, just longer.
    substance = max(0.0, min(1.0, (mean_len - 15) / 65))

    if pack.q_type in ARC_TYPES:
        moments = len({r.get("scene_id") for r in pack.basis if r.get("scene_id")})
        volume = min(moments, ARC_MAX_MOMENTS) / ARC_MAX_MOMENTS
    else:
        volume = min(len(pack.basis), 4) / 4

    # A pack whose cast is mostly never-named characters drafts 'the woman doing
    # yoga' questions — legal, but strained. Named people ground better.
    involved = max(len(pack.roster), 1)
    name_safety = 1.0 - len(pack.forbidden_names) / involved

    witnessed = sum(1 for s in pack.scenes
                    for e in s.get("canonical_events", []) or [] if e.get("witnesses"))
    support = min(witnessed, 4) / 4

    return round(0.20 * substance + 0.16 * volume + 0.16 * name_safety
                 + 0.12 * support + 0.16 * _type_bonus(pack)
                 + 0.20 * tension(pack), 6)


# --- within-cell ordering ----------------------------------------------------

def _dedup(ranked: List[ContextPack]) -> Tuple[List[ContextPack], int]:
    """Greedy near-duplicate suppression down a ranked cell (best survivor wins)."""
    kept: List[ContextPack] = []
    sigs: List[FrozenSet[str]] = []
    for pack in ranked:
        sig = _tokens(basis_text(pack.basis))
        if sig and any(s and len(sig & s) / len(sig | s) >= DEDUP_JACCARD
                       for s in sigs):
            continue
        kept.append(pack)
        sigs.append(sig)
    return kept, len(ranked) - len(kept)


def _interleave_q7(ranked: List[ContextPack], film_id: str) -> List[ContextPack]:
    """Alternate Q7 polarity down the cell so any prefix of the cell is balanced.

    The starting polarity rotates by film (stable hash, not the run seed) —
    otherwise depth 0 of EVERY film's Q7 cell would be its 'mixed' pack and a
    small cross-film draw would skew all-mixed.
    """
    groups: Dict[str, List[ContextPack]] = {"mixed": [], "rejected": [], "accepted": []}
    for pack in ranked:
        groups[q7_polarity(pack)].append(pack)
    names = ["mixed", "rejected", "accepted"]
    start = int(hashlib.sha1(film_id.encode()).hexdigest(), 16) % 3
    names = names[start:] + names[:start]
    out: List[ContextPack] = []
    while any(groups.values()):
        for name in names:
            if groups[name]:
                out.append(groups[name].pop(0))
    return out


def order_cell(packs: List[ContextPack], film_id: str,
               q_type: str) -> Tuple[List[ContextPack], int]:
    """Rank one (film, q_type) cell: score desc, dedup, Q7 polarity interleave."""
    ranked = sorted(packs, key=lambda p: (-score(p), p.holder, p.anchor["scene_id"]))
    ranked, dropped = _dedup(ranked)
    if q_type == "Q7":
        ranked = _interleave_q7(ranked, film_id)
    return ranked, dropped


# --- selection ---------------------------------------------------------------

def slot_of(pack: ContextPack) -> tuple:
    """The material a pack is about: one film, one holder, one anchored moment."""
    return (pack.film_id, pack.holder, pack.anchor.get("scene_id"))


def _overlaps(sig: FrozenSet[str], taken: List[FrozenSet[str]]) -> bool:
    """Does this basis signature repeat one already drawn in the same slot?"""
    if not sig:
        return False
    return any(other and len(sig & other) / len(sig | other) >= DEDUP_JACCARD
               for other in taken)


def _same_material(pack: ContextPack, taken: List[FrozenSet[str]]) -> bool:
    """Has an already-drawn pack in this slot got substantially the same basis?"""
    return _overlaps(_tokens(basis_text(pack.basis)), taken)


# --- coverage ----------------------------------------------------------------
#
# Ranking within a cell fixed WHICH pack of a kind gets drafted; it never asked
# how many questions one moment should get. Measured on a 100-question draw from
# a single film, ``mode='scored'`` gave:
#
#     film                scenes touched   biggest scene   top holder
#     challengers-2024        34 / 50           16 q          37%
#     american-fiction-2023   40 / 82            8 q          40%
#     conclave-2024           34 / 45           21 q          32%
#
# A fifth of "100 questions about Conclave" landed on one scene and eleven scenes
# were never visited. Nothing in the sampler was wrong — ``_dedup`` only fires at
# 0.6 basis overlap, and Q4/Q5/Q6/Q7 on one moment are genuinely four different
# questions — but the round-robin balances the *type* axis and no other, so the
# type mix came out even and the material did not.

#: Coverage decay strengths. A candidate's value is its :func:`score` divided by
#: ``(1 + w * times_already_drawn)`` once per facet, so a scene's second question
#: is worth half its first, the third a third, and so on. Multiplicative rather
#: than additive: a pack that repeats the scene AND the holder AND the act should
#: pay on all three, and one fresh facet should not launder two stale ones.
#:
#: The three numbers are deliberately *not* tuned. Sweeping the scene weight from
#: 0.5 to 3.0 over the three films above moved scenes-covered by at most 7 and
#: max-per-scene not at all: once the draw is made to spread, what it can reach is
#: set by what the film supplies, not by the size of the discount. They are
#: ordered scene > holder > runtime because that is the order in which a repeat
#: turns two questions into the same question.
SCENE_DECAY = 1.0
HOLDER_DECAY = 0.5
RUNTIME_DECAY = 0.5

#: Runtime is binned into deciles rather than read continuously: the question is
#: "did this set visit the third act", not "are these two anchors 90s apart".
RUNTIME_BINS = 10

#: A pack scoring below this quantile of the gated pool is a last resort — taken
#: only once its cell has nothing above the line left. Coverage on its own will
#: buy a fresh scene with a bottom-quartile pack: unfloored, 20-23% of a
#: 100-question draw came from the pool's worst quarter, against 6-7% for
#: ``mode='scored'``. The floor restores that 6-7% and costs, on the widest film
#: measured, 7 scenes of 72.
QUALITY_FLOOR_Q = 0.25


def film_durations(pool: List[ContextPack]) -> Dict[str, float]:
    """Each film's runtime, taken as the last anchor end in the pool.

    Read off the packs rather than the timeline so selection stays a pure function
    of what it was handed — the same property that lets ``--report`` work on
    persisted packs with no film records on disk.
    """
    end: Dict[str, float] = {}
    for pack in pool:
        end[pack.film_id] = max(end.get(pack.film_id, 0.0),
                                float(pack.anchor.get("t_end") or 0.0))
    return end


def runtime_bin(pack: ContextPack, duration: float) -> int:
    """Which decile of its film's runtime this pack's anchor falls in."""
    if duration <= 0:
        return 0
    start = float(pack.anchor.get("t_start") or 0.0)
    return min(int(RUNTIME_BINS * start / duration), RUNTIME_BINS - 1)


def _facets(pack: ContextPack, durations: Dict[str, float]) -> tuple:
    """The three things a draw can repeat: a scene, a holder, a stretch of runtime.

    Every key carries the film id — two films' ``s_001`` are different scenes, and
    a multi-film draw must not discount one for the other's account.
    """
    film = pack.film_id
    return ((film, pack.anchor.get("scene_id")),
            (film, pack.holder),
            (film, runtime_bin(pack, durations.get(film, 0.0))))


def _coverage_draw(cells: Dict[tuple, List[ContextPack]], order: List[tuple],
                   n: int, cross_type_dedup: bool, durations: Dict[str, float],
                   floor: float) -> List[ContextPack]:
    """Round-robin the cells, each offering its most *additive* pack, not its next.

    The cell rotation is kept exactly as it was — it is what holds the type mix
    even, and a plain global argmax would hand the budget to whichever type the
    extractor happened to emit most of. What changes is which pack a cell offers
    when its turn comes: instead of the next one down its ranked list, the one
    that maximises

        score / (1 + a·seen[scene]) / (1 + b·seen[holder]) / (1 + c·seen[decile])

    over the counts of what has already been drawn. Each facet's return
    diminishes, so the draw spreads until spreading stops being worth more than
    quality — greedy maximisation of a diminishing-returns objective, which is
    deterministic and needs no target quota to be set per film.

    ``floor`` enters as the first half of the sort key rather than as a filter: a
    cell whose whole remainder is under the floor still contributes its best,
    because starving a type here would undo the round-robin above.

    Score and basis signature are computed once per pack at entry. Both are
    O(basis) and the inner loop reads them every round, which is what made the
    first version of this quadratic.
    """
    remaining: Dict[tuple, List[Tuple[ContextPack, float, FrozenSet[str]]]] = {
        key: [(p, score(p), _tokens(basis_text(p.basis))) for p in packs]
        for key, packs in cells.items()}
    seen_scene: Dict[tuple, int] = {}
    seen_holder: Dict[tuple, int] = {}
    seen_bin: Dict[tuple, int] = {}
    drawn: Dict[tuple, List[FrozenSet[str]]] = {}
    out: List[ContextPack] = []

    while len(out) < n:
        took = 0
        for key in order:
            candidates = remaining[key]
            if not candidates:
                continue
            best_i, best_rank, best_facets = -1, None, None
            for i, (pack, base, sig) in enumerate(candidates):
                if cross_type_dedup and _overlaps(sig, drawn.get(slot_of(pack), [])):
                    continue
                facets = _facets(pack, durations)
                value = base / ((1 + SCENE_DECAY * seen_scene.get(facets[0], 0))
                                * (1 + HOLDER_DECAY * seen_holder.get(facets[1], 0))
                                * (1 + RUNTIME_DECAY * seen_bin.get(facets[2], 0)))
                # Above-floor first, then value. Ties go to the earlier index,
                # i.e. the better-ranked pack, so the draw stays deterministic.
                rank = (base >= floor, value)
                if best_rank is None or rank > best_rank:
                    best_i, best_rank, best_facets = i, rank, facets
            if best_i < 0:              # every survivor repeats drawn material
                remaining[key] = []
                continue
            pack, _, sig = candidates.pop(best_i)
            scene_key, holder_key, bin_key = best_facets
            seen_scene[scene_key] = seen_scene.get(scene_key, 0) + 1
            seen_holder[holder_key] = seen_holder.get(holder_key, 0) + 1
            seen_bin[bin_key] = seen_bin.get(bin_key, 0) + 1
            drawn.setdefault(slot_of(pack), []).append(sig)
            out.append(pack)
            took += 1
            if len(out) >= n:
                break
        if not took:                    # every cell exhausted
            break
    return out


def _ranked_draw(cells: Dict[tuple, List[ContextPack]], order: List[tuple],
                 n: int, cross_type_dedup: bool) -> List[ContextPack]:
    """Round-robin the cells, each offering the next pack down its own order.

    The pre-coverage draw, kept as the control arm for ``mode='scored'`` and
    ``mode='random'``: it takes cell order at face value and spreads over nothing
    but (film, q_type).
    """
    # A per-cell cursor rather than a shared depth index: a cell that skips a
    # duplicate must advance to its next candidate, not forfeit the round. With
    # a shared index, one cell's skip silently cost it a slot every round.
    cursor: Dict[tuple, int] = {key: 0 for key in order}
    drawn: Dict[tuple, List[FrozenSet[str]]] = {}
    out: List[ContextPack] = []
    while len(out) < n:
        took = 0
        for key in order:
            i = cursor[key]
            while i < len(cells[key]):
                pack = cells[key][i]
                i += 1
                slot = slot_of(pack)
                if cross_type_dedup and _same_material(pack, drawn.get(slot, [])):
                    continue
                out.append(pack)
                drawn.setdefault(slot, []).append(_tokens(basis_text(pack.basis)))
                took += 1
                break
            cursor[key] = i
            if len(out) >= n:
                break
        if not took:                    # every cell exhausted
            break
    return out


def select(pool: List[ContextPack], n: int, seed: int,
           mode: str = "coverage", gated: bool = True,
           cross_type_dedup: bool = True) -> List[ContextPack]:
    """Pick ``n`` packs: round-robin over (film, q_type) cells, best-first within.

    Three arms, all deterministic given ``seed``:

    ``coverage`` (default)
        Ranks each cell as ``scored`` does, then lets it offer the pack that adds
        most to what has been drawn rather than simply its next — see
        :func:`_coverage_draw`. On a 100-question single-film draw this took
        scenes-touched from 34/45 to 45/45 on conclave-2024 and 40/82 to 65/82 on
        american-fiction-2023, the biggest scene's share from 21 questions to 8,
        and the top holder's from 32-40% to 9-11%.
    ``scored``
        The cell ranking with no spreading — the arm coverage is measured against.
    ``random``
        The original uniform-within-cell sampler, kept as the control for the
        *scoring* itself.

    What none of the three does is change the type mix: every film and every type
    contributes before any contributes twice, because a plain ranked-global take
    would hand the whole budget to Q4 on the biggest films. A type whose supply
    runs out (Q8 and N1 bottom out around 8 packs a film) delivers what it has and
    the slack goes to types that still have material.

    Coverage cannot manufacture spread the corpus does not hold. challengers-2024
    still puts 11 of 100 on ``s_069`` because the arc types anchor on an arc's LAST
    scene, and 14 of its 19 gate-passing Q8/N1/N2 packs end there: that is supply,
    not choice, and :func:`main` reports it as such rather than hiding it.

    ``gated`` applies :func:`lfvqa.dataset.qa.packgate.refusals` first, dropping 25%
    of the pool as unanswerable before anything is ranked. It runs for ALL modes
    on purpose: the random arm is a control for the *scoring*, not a licence to
    draft a belief held by someone who was not in the scene. Pass ``gated=False``
    only to measure what the gate costs.

    ``cross_type_dedup`` stops two q_type cells drawing the same *material*.
    :func:`_dedup` has always suppressed near-duplicates WITHIN a cell, and
    nothing looked across cells — but a (film, holder, scene) slot is occupied by
    more than one q_type in **95%** of cases, and for some type pairs the basis is
    literally the same records:

    ======  ==========  ===========================================
    pair    same basis  why
    ======  ==========  ===========================================
    N1+Q8      100%     context.py enumerates both from one branch
    Q4+Q5       52%     a meta record with a ``source`` AND
                        ``type=first_order_about_d`` lands in both
    Q4+Q6       31%     same, for ``about_third_party``
    N3+Q2       25%     revisions with trigger_event_ids in both
    ======  ==========  ===========================================

    526 near-identical cross-type pairs in the gate-passing pool. The first
    P1-v2 batch drew two of them and produced visibly duplicate questions — Q8
    and N1 both on ``CLIFF s_111``, both on ``CLIFF LEGRAND s_098``.

    Deduping on the *slot* would be wrong and would gut the pool: Q4 "how did C
    learn it" and Q5 "what does C take D to believe" over one moment are genuinely
    different questions. So the test is basis-content overlap at ``DEDUP_JACCARD``,
    scoped to the slot — the same measure ``_dedup`` already uses within a cell.

    Which type wins a collision is decided by the seeded cell shuffle, so it is
    arbitrary but reproducible, and no type is systematically starved.
    """
    if mode not in ("coverage", "scored", "random"):
        raise ValueError(f"unknown select mode {mode!r}; "
                         f"expected coverage, scored or random")
    if gated:
        pool = [p for p in pool if not refusals(p)]
    if not pool:
        return []
    rng = random.Random(seed)
    cells: Dict[tuple, List[ContextPack]] = {}
    for pack in pool:
        cells.setdefault((pack.film_id, pack.q_type), []).append(pack)
    for (film_id, q_type), packs in cells.items():
        if mode == "random":
            rng.shuffle(packs)
        else:
            packs[:] = order_cell(packs, film_id, q_type)[0]
    order = sorted(cells)
    rng.shuffle(order)

    if mode != "coverage":
        return _ranked_draw(cells, order, n, cross_type_dedup)

    scores = sorted(score(p) for p in pool)
    floor = scores[int(QUALITY_FLOOR_Q * (len(scores) - 1))]
    return _coverage_draw(cells, order, n, cross_type_dedup,
                          film_durations(pool), floor)


# --- pool shaping ------------------------------------------------------------

def cap_cells(pool: List[ContextPack], per_cell: Optional[int]) -> List[ContextPack]:
    """Keep the best ``per_cell`` packs of each (film, q_type) cell.

    A memory guard for a whole-corpus build, and the honest version of what
    ``--pool-per-cell`` used to do. The old spelling passed the cap down to
    :func:`lfvqa.dataset.qa.context.packs_for`, which stops enumerating once it has
    that many — and the enumeration is holder-major, so the cap was a prefix of
    the cast list rather than a sample of it:

    ======================  ==========  =========  ==================
    film                    limit=40    full       holders lost
    ======================  ==========  =========  ==================
    challengers-2024           344        797      10 of 26
    american-fiction-2023      384       1093      17 of 45
    conclave-2024              391       1187       4 of 27
    ======================  ==========  =========  ==================

    The lost half was not the worse half — median score 0.69/0.67/0.70 kept
    against 0.69/0.68/0.72 dropped, with over half the dropped packs above the
    kept median. Enumerating a film whole costs 0.2s and 40MB, so the cap now
    defaults to off and, when asked for, ranks first and cuts second.
    """
    if not per_cell or per_cell <= 0:
        return pool
    cells: Dict[tuple, List[ContextPack]] = {}
    for pack in pool:
        cells.setdefault((pack.film_id, pack.q_type), []).append(pack)
    out: List[ContextPack] = []
    for (film_id, q_type), packs in sorted(cells.items()):
        out.extend(order_cell(packs, film_id, q_type)[0][:per_cell])
    return out


# --- CLI report --------------------------------------------------------------

def load_persisted(pack_dir: Path = PACK_DIR) -> List[ContextPack]:
    packs: List[ContextPack] = []
    for path in sorted(pack_dir.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                packs.append(ContextPack.from_json(json.loads(line)))
    return packs


def coverage_report(chosen: List[ContextPack],
                    pool: List[ContextPack]) -> str:
    """How much of each film the draw actually walks, per film.

    Printed rather than merely computed because the numbers that matter are the
    ones a draw can NOT fix. When a film's top scene still takes a big share, the
    honest reading is usually supply: the arc types anchor on an arc's last scene,
    so challengers-2024 keeps 14 of its 19 gate-passing Q8/N1/N2 packs on
    ``s_069`` and no sampler can spread what only exists in one place. The
    ``(of N available)`` column is there so that reading can be checked instead of
    assumed.
    """
    available = [p for p in pool if not refusals(p)]
    durations = film_durations(available)
    by_film: Dict[str, List[ContextPack]] = {}
    for pack in chosen:
        by_film.setdefault(pack.film_id, []).append(pack)

    lines = ["coverage per film (gate-passing pool as the denominator)"]
    for film_id in sorted(by_film):
        picked = by_film[film_id]
        supply = [p for p in available if p.film_id == film_id]
        scenes: Dict[str, int] = {}
        holders: Dict[str, int] = {}
        bins: Dict[int, int] = {}
        for pack in picked:
            sid = pack.anchor.get("scene_id")
            scenes[sid] = scenes.get(sid, 0) + 1
            holders[pack.holder] = holders.get(pack.holder, 0) + 1
            b = runtime_bin(pack, durations.get(film_id, 0.0))
            bins[b] = bins.get(b, 0) + 1
        all_scenes = len({p.anchor.get("scene_id") for p in supply})
        all_holders = len({p.holder for p in supply})
        top_scene, top_n = max(scenes.items(), key=lambda kv: (kv[1], kv[0]))
        top_holder, top_h = max(holders.items(), key=lambda kv: (kv[1], kv[0]))
        lines.append(
            f"  {film_id}  {len(picked)} question(s)\n"
            f"    scenes   {len(scenes):3d} of {all_scenes:3d} available"
            f"   busiest {top_scene} x{top_n}\n"
            f"    holders  {len(holders):3d} of {all_holders:3d} available"
            f"   busiest {top_holder} {top_h / len(picked):.0%}\n"
            "    runtime  "
            + " ".join(f"{bins.get(i, 0):2d}" for i in range(RUNTIME_BINS))
            + "   (deciles, first to last)")
        if top_n >= 4:
            lines.append("    " + _busiest_note(top_scene, top_n, len(picked), supply))
    return "\n".join(lines)


def _busiest_note(scene_id: str, drawn: int, n_drawn: int,
                  supply: List[ContextPack]) -> str:
    """Why the busiest scene is busy — stated as two shares, not as a verdict.

    A scene taking several questions is only a selection artefact if it took more
    than it holds. Both numbers are printed so that can be read off rather than
    asserted, and any q_type whose film-wide supply lives mostly at this scene is
    named: those are the cells with nowhere else to go, which is the usual reason
    a spread draw still concentrates. challengers-2024's ``s_069`` is the case
    that motivated this — it holds 3 of 4 Q8 packs, 3 of 4 N1 and 8 of 11 N2,
    because an arc anchors on its LAST scene.
    """
    here = [p for p in supply if p.anchor.get("scene_id") == scene_id]
    by_type: Dict[str, int] = {}
    for pack in here:
        by_type[pack.q_type] = by_type.get(pack.q_type, 0) + 1
    total: Dict[str, int] = {}
    for pack in supply:
        total[pack.q_type] = total.get(pack.q_type, 0) + 1
    cornered = [f"{q} ({by_type[q]} of its {total[q]})"
                for q in sorted(by_type) if by_type[q] >= 0.5 * total[q]]
    note = (f"note: {scene_id} holds {len(here) / max(len(supply), 1):.0%} of the "
            f"gate-passing pool and took {drawn / max(n_drawn, 1):.0%} of the draw")
    if cornered:
        note += "; it is the only real supply for " + ", ".join(cornered)
    return note


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--report", action="store_true", required=True,
                   help="score the persisted packs and print distributions")
    p.add_argument("--sample", type=int, default=0,
                   help="also preview a draw of this size")
    p.add_argument("--film", action="append", default=None,
                   help="only this film (repeatable) — the 'N questions for one "
                        "movie' case, where spread is easiest to read")
    p.add_argument("--select", choices=("coverage", "scored", "random"),
                   default="coverage", help="which draw to preview")
    p.add_argument("--seed", type=int, default=20260715)
    p.add_argument("--packs", type=Path, default=PACK_DIR)
    args = p.parse_args(argv)

    pool = load_persisted(args.packs)
    if args.film:
        wanted = set(args.film)
        pool = [pack for pack in pool if pack.film_id in wanted]
    if not pool:
        print(f"no packs under {args.packs} — run: python -m lfvqa.dataset.qa.pack")
        return 1

    by_type: Dict[str, List[ContextPack]] = {}
    for pack in pool:
        by_type.setdefault(pack.q_type, []).append(pack)

    print(f"{len(pool)} packs, {len({p.film_id for p in pool})} films\n")
    print(f"{'type':5s} {'n':>6s} {'med':>6s} {'p90':>6s} {'dropped':>8s}  (dedup within film cells)")
    for q_type in sorted(by_type):
        packs = by_type[q_type]
        scores = sorted(score(p) for p in packs)
        dropped = 0
        cells: Dict[str, List[ContextPack]] = {}
        for pack in packs:
            cells.setdefault(pack.film_id, []).append(pack)
        for film_id, cell in cells.items():
            dropped += order_cell(cell, film_id, q_type)[1]
        med = statistics.median(scores)
        p90 = scores[int(0.9 * (len(scores) - 1))]
        print(f"{q_type:5s} {len(packs):6d} {med:6.2f} {p90:6.2f} {dropped:8d}")

    q7 = by_type.get("Q7", [])
    if q7:
        polarity: Dict[str, int] = {}
        for pack in q7:
            key = q7_polarity(pack)
            polarity[key] = polarity.get(key, 0) + 1
        print(f"\nQ7 polarity: {polarity}")
        if set(polarity) == {"rejected"}:
            print("  !! every persisted Q7 pack is 'rejected' — these packs predate "
                  "the polarity balance; re-run: python -m lfvqa.dataset.qa.pack")

    if args.sample:
        chosen = select(pool, args.sample, args.seed, mode=args.select)
        films = len({p.film_id for p in chosen})
        types: Dict[str, int] = {}
        for pack in chosen:
            types[pack.q_type] = types.get(pack.q_type, 0) + 1
        mean = sum(score(p) for p in chosen) / len(chosen)
        print(f"\ndraw of {len(chosen)} (seed {args.seed}, --select {args.select}): "
              f"{films} film(s), mean score {mean:.2f}")
        print("  " + "  ".join(f"{q}:{types[q]}" for q in sorted(types)))
        q7_chosen = [q7_polarity(p) for p in chosen if p.q_type == "Q7"]
        if q7_chosen:
            mix: Dict[str, int] = {}
            for pol in q7_chosen:
                mix[pol] = mix.get(pol, 0) + 1
            print(f"  Q7 polarity in draw: {mix}")
        print()
        print(coverage_report(chosen, pool))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
