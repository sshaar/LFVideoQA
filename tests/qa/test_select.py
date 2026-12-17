"""Tests for pack selection (lfvqa.dataset.qa.select) and the polar-question lint.

Synthetic packs throughout — scoring must be judgeable from the pack alone,
so the tests build exactly the pathologies selection exists to catch: thin
packs, near-duplicates, and Q7's constant-polarity prior.
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import pytest

from lfvqa.dataset.qa.context import ContextPack
from lfvqa.dataset.qa.draft import polar_lints
from lfvqa.dataset.qa.select import (DEDUP_JACCARD, QUALITY_FLOOR_Q, RUNTIME_BINS,
                                   cap_cells, coverage_report, film_durations,
                                   order_cell, q7_polarity, runtime_bin, score,
                                   select, substance, tension)


def pack(film="f", q_type="Q3", holder="ANNIE", scene="s_001", basis=None,
         scenes=None, roster=None, forbidden=None, t_start=0.0,
         t_end=10.0) -> ContextPack:
    return ContextPack(
        film_id=film, q_type=q_type, holder=holder,
        anchor={"scene_id": scene, "t_start": t_start, "t_end": t_end,
                "anchored": True},
        basis=basis or [], scenes=scenes or [],
        roster=roster if roster is not None else {holder: []},
        forbidden_names=forbidden or [])


def told(prop, believed, source="SMOKE"):
    return {"proposition": prop, "source_character": source,
            "scene_id": "s_001", "believed_by_c": believed}


class TestScore:
    def test_substance_a_specific_claim_outscores_a_stub(self):
        rich = pack(basis=[{"false_belief": "the tape recording proves Michelle "
                                            "is an Andromedan official"}])
        stub = pack(basis=[{"false_belief": "wrong"}])
        assert score(rich) > score(stub)

    def test_forbidden_heavy_casts_score_lower(self):
        named = pack(roster={"ANNIE": [], "SMOKE": []}, forbidden=[])
        unnamed = pack(roster={"ANNIE": [], "DETECTIVE": []},
                       forbidden=["DETECTIVE"])
        assert score(named) > score(unnamed)

    def test_q1_rewards_a_real_split_over_a_lopsided_one(self):
        even = pack(q_type="Q1", basis=[{"character": c, "knows": k}
                                        for c, k in [("A", True), ("B", True),
                                                     ("C", False), ("D", False)]])
        lopsided = pack(q_type="Q1", basis=[{"character": c, "knows": k}
                                            for c, k in [("A", True), ("B", True),
                                                         ("C", True), ("D", False)]])
        assert score(even) > score(lopsided)

    def test_score_is_deterministic(self):
        p = pack(basis=[{"false_belief": "the twin is alive and hiding"}])
        assert score(p) == score(p)


class TestDedup:
    def test_near_duplicate_basis_is_dropped_keeping_the_better_pack(self):
        # The persisting-belief case: the same false belief packed at two
        # consecutive scenes is the same question twice.
        a = pack(scene="s_001", basis=[
            {"false_belief": "Michelle Fuller is an alien wearing human skin"}],
            scenes=[{"canonical_events": [{"witnesses": ["ANNIE"]}]}])
        b = pack(scene="s_002", basis=[
            {"false_belief": "Michelle Fuller is an alien wearing human skin"}])
        kept, dropped = order_cell([a, b], "f", "Q3")
        assert len(kept) == 1 and dropped == 1
        assert kept[0].anchor["scene_id"] == "s_001"     # the scored-higher one

    def test_different_beliefs_both_survive(self):
        a = pack(scene="s_001", basis=[{"false_belief": "the mill is safe tonight"}])
        b = pack(scene="s_002", basis=[
            {"false_belief": "her brother made it out of the fire alive"}])
        kept, dropped = order_cell([a, b], "f", "Q3")
        assert len(kept) == 2 and dropped == 0

    def test_threshold_is_a_real_constant(self):
        assert 0 < DEDUP_JACCARD < 1


class TestQ7Polarity:
    def test_polarity_reads_off_the_basis(self):
        assert q7_polarity(pack(q_type="Q7", basis=[told("p", False)])) == "rejected"
        assert q7_polarity(pack(q_type="Q7", basis=[told("p", True)])) == "accepted"
        assert q7_polarity(pack(q_type="Q7", basis=[told("p", True),
                                                    told("q", False)])) == "mixed"
        assert q7_polarity(pack(q_type="Q3")) is None

    def test_cell_order_interleaves_polarities(self):
        # Distinct propositions so dedup keeps all; any prefix of the ordered cell
        # should mix polarities rather than exhaust one first.
        cell = ([pack(q_type="Q7", scene=f"s_{i:03d}",
                      basis=[told(f"claim about the {w} being a forgery", False)])
                 for i, w in enumerate(["ledger", "painting", "passport"])]
                + [pack(q_type="Q7", scene=f"s_1{i:02d}",
                        basis=[told(f"story of the {w} sinking offshore", True)])
                   for i, w in enumerate(["ferry", "trawler", "yacht"])])
        kept, _ = order_cell(cell, "some-film", "Q7")
        first_three = {q7_polarity(p) for p in kept[:3]}
        assert first_three == {"rejected", "accepted"}


class TestSelect:
    #: Distinct vocabulary per pack so the near-duplicate suppressor keeps all of
    #: them — these tests are about stratification, not dedup.
    TOPICS = ["the harbor master forged the ledger",
              "her brother survived the warehouse fire",
              "the inheritance rightfully belongs elsewhere",
              "nobody witnessed the midnight departure"]

    def _pool(self):
        pool = []
        for film in ("film-a", "film-b"):
            for q in ("Q3", "Q7"):
                for i, topic in enumerate(self.TOPICS):
                    basis = ([{"false_belief": topic}] if q == "Q3"
                             else [told(topic, i % 2 == 0)])
                    pool.append(pack(film=film, q_type=q, scene=f"s_{i:03d}",
                                     basis=basis))
        return pool

    def test_round_robin_over_cells_is_preserved(self):
        # Every (film, q_type) cell contributes before any contributes twice —
        # the property the original sampler existed for.
        chosen = select(self._pool(), 4, seed=1)
        cells = {(p.film_id, p.q_type) for p in chosen}
        assert len(cells) == 4

    def test_same_arguments_same_draw(self):
        a = select(self._pool(), 6, seed=7)
        b = select(self._pool(), 6, seed=7)
        assert [(p.film_id, p.q_type, p.anchor["scene_id"]) for p in a] == \
               [(p.film_id, p.q_type, p.anchor["scene_id"]) for p in b]

    def test_random_mode_still_stratifies(self):
        chosen = select(self._pool(), 4, seed=1, mode="random")
        assert len({(p.film_id, p.q_type) for p in chosen}) == 4

    def test_exhausted_pool_returns_what_exists(self):
        # 16 packs, but the fixture builds the Q3 and Q7 cells from the SAME topic
        # strings at the same scenes, so every slot holds a cross-type duplicate
        # and half are suppressed. That is the rule working, not a shortfall:
        # `cross_type_dedup=False` still returns the whole pool.
        assert len(select(self._pool(), 10_000, seed=1)) == 8
        assert len(select(self._pool(), 10_000, seed=1,
                          cross_type_dedup=False)) == 16


class TestPolarLint:
    def test_bare_polar_tail_is_flagged(self):
        assert polar_lints("Is his claim consistent with what the film has shown, "
                           "and do the others accept it?") == ["polar_tail"]
        assert polar_lints("Does Annie believe him?") == ["polar_tail"]

    def test_wh_question_passes(self):
        assert polar_lints("What does Annie believe is behind the door?") == []
        assert polar_lints("How does he come to that conclusion, and what does "
                           "he do next?") == []

    def test_alternative_question_passes(self):
        # An A-or-B alternative cannot be answered yes/no — Q4's canonical shape.
        assert polar_lints("How does Anna come to read the situation — is she "
                           "told, or is it from what she sees?") == []

    def test_wh_head_with_polar_restatement_still_flags_the_tail(self):
        # The head is open but the final clause invites yes/no anyway; a grader
        # would accept "yes" as touching it, so it flags.
        assert polar_lints("What does Mary claim, and does Agnes accept it?") == \
               ["polar_tail"]


class TestSubstance:
    """The 2026-08-20 addition: how much material a pack has to ask about.

    Added after a blind hand grade of 60 packs found that substance tracks whether
    a pack can carry a question (r=+0.73) where :func:`score` barely does (+0.23)
    and :func:`tension` does not at all (-0.03) — a one-line false belief has
    tension 1.0 and nothing to ask.
    """

    def test_a_full_pack_scores_one(self):
        full = pack(basis=[{"false_belief": f"belief {i} about the tape"}
                           for i in range(5)])
        assert substance(full) == 1.0

    def test_a_one_line_pack_scores_far_below_a_full_one(self):
        thin = pack(basis=[{"false_belief": "Hazel has no friends"}])
        assert substance(thin) < 0.5

    def test_a_pack_cannot_pad_itself_with_the_same_proposition_twice(self):
        """Real, from ``bottoms-2023`` s_040: a Q4 pack whose basis said 'Hazel
        knew the car would explode' twice and counted it as two propositions."""
        padded = pack(basis=[{"false_belief": "Hazel knew the car would explode"},
                             {"false_belief": "Hazel knew the car would explode"}])
        honest = pack(basis=[{"false_belief": "Hazel knew the car would explode"},
                             {"false_belief": "the car outside has exploded"}])
        assert substance(padded) < substance(honest)

    def test_records_and_propositions_are_both_counted(self):
        """One record holding four propositions is not the same pack as four
        records holding one each — a Q1 with one record has no cohort to split."""
        one_record = pack(basis=[{"proposition": "a claim about the tape",
                                  "claim": "a second claim about the letter",
                                  "false_belief": "a third about the ledger",
                                  "prior_belief": "a fourth about the key"}])
        four_records = pack(basis=[{"false_belief": f"claim {i} about the tape"}
                                   for i in range(4)])
        assert substance(four_records) == 1.0
        assert substance(one_record) < 1.0

    def test_substance_is_not_a_gate_on_the_draw(self):
        """It measures; it does not select. The shipped corpus was drawn by the
        sampler as it stands, and a floor here would move that draw."""
        thin = pack(q_type="Q5", holder="ANNIE", scene="s_001",
                    basis=[{"about": "IVAN", "claim": "on"}])
        assert substance(thin) < 0.5
        assert select([thin], 1, seed=1) == [thin]


class TestTensionAndGate:
    """The 2026-08-17 additions: a tension term, and refusing unanswerable packs."""

    def test_tension_separates_a_false_belief_from_a_bare_claim(self):
        bare = pack(q_type="Q5", basis=[{"about": "IVAN", "claim": "the party is on"}])
        tense = pack(q_type="Q5", basis=[{"about": "IVAN", "claim": "the party is on",
                                          "target_holds_false_belief": True}])
        assert tension(bare) == 0.0
        assert tension(tense) == 1.0
        assert score(tense) > score(bare)

    def test_tension_reads_the_joined_target_state(self):
        joined = pack(q_type="Q5", basis=[{"about": "IVAN", "claim": "c",
                                           "target_state": {"about": "IVAN",
                                                            "false_beliefs_held": ["x"]}}])
        assert tension(joined) == 1.0

    def test_tension_is_a_fraction_not_a_flag(self):
        half = pack(q_type="Q5", basis=[{"about": "A", "claim": "c"},
                                        {"about": "B", "claim": "c",
                                         "target_holds_false_belief": True}])
        assert tension(half) == 0.5

    def test_select_drops_an_unanswerable_pack(self):
        # A role-label holder names nobody a viewer can pick out.
        pool = [pack(q_type="Q5", holder="LINE JUDGE", scene="s_001"),
                pack(q_type="Q5", holder="ANNIE", scene="s_002")]
        chosen = select(pool, 2, seed=1)
        assert [p.holder for p in chosen] == ["ANNIE"]

    def test_gating_applies_to_the_random_control_arm_too(self):
        # 'random' is a control for the SCORING, not a licence to draft a question
        # nobody can answer.
        pool = [pack(q_type="Q5", holder="LINE JUDGE", scene=f"s_{i:03d}")
                for i in range(5)]
        assert select(pool, 5, seed=1, mode="random") == []

    def test_cross_type_dedup_keeps_one_of_a_duplicated_slot(self):
        # N1 and Q8 are enumerated from one branch in context.py, so their basis is
        # identical 46/46 times; the first P1-v2 batch drew both for CLIFF s_111.
        basis = [{"claim": "cliff learns the script is approved", "scene_id": "s_1"}]
        pool = [pack(q_type="Q8", holder="CLIFF", scene="s_111", basis=basis),
                pack(q_type="N1", holder="CLIFF", scene="s_111", basis=basis)]
        assert len(select(pool, 2, seed=1)) == 1
        assert len(select(pool, 2, seed=1, cross_type_dedup=False)) == 2

    def test_different_material_in_one_slot_survives(self):
        # Q4 "how did C learn it" and Q5 "what does C take D to believe" over one
        # moment are genuinely different questions; deduping the SLOT would gut the
        # pool, since 95% of slots hold more than one type.
        pool = [pack(q_type="Q4", holder="ANNIE", scene="s_1",
                     basis=[{"claim": "the ledger was forged by the harbour master"}]),
                pack(q_type="Q5", holder="ANNIE", scene="s_1",
                     basis=[{"claim": "her brother survived the warehouse fire"}])]
        assert len(select(pool, 2, seed=1)) == 2

    def test_a_skipped_duplicate_does_not_cost_the_cell_its_turn(self):
        # With a shared depth index, a cell that skipped a duplicate forfeited that
        # round; a per-cell cursor advances to its next candidate instead.
        dup = [{"claim": "one shared proposition about the ledger"}]
        pool = [pack(q_type="Q8", holder="CLIFF", scene="s_1", basis=dup),
                pack(q_type="N1", holder="CLIFF", scene="s_1", basis=dup),
                pack(q_type="N1", holder="CLIFF", scene="s_2",
                     basis=[{"claim": "a wholly different later revision"}])]
        got = select(pool, 3, seed=1)
        assert len(got) == 2
        assert {p.anchor["scene_id"] for p in got} == {"s_1", "s_2"}

    def test_gated_false_measures_what_the_gate_costs(self):
        pool = [pack(q_type="Q5", holder="LINE JUDGE", scene="s_001")]
        assert select(pool, 1, seed=1, gated=False) == pool

class TestCoverage:
    """The spread axes the cell round-robin never had.

    Every fixture below gives the sampler a *choice* — the same material is
    reachable from several scenes/holders — so a draw that concentrates is
    concentrating by preference, not because that is all there was.
    """

    #: Content words with nothing in common, one set per pack. `_tokens` drops
    #: anything <=3 characters, so a fixture built from a shared sentence frame
    #: gives every pack the SAME signature and near-duplicate suppression eats
    #: the cell — which is a property of the fixture, not of the sampler.
    NOUNS = ["ledger", "harbor", "warehouse", "inheritance", "departure",
             "manifest", "notary", "telegram", "cellar", "rehearsal",
             "passport", "quarry", "aviary", "vineyard", "monastery",
             "shipment", "auction", "greenhouse", "tribunal", "archive",
             "lighthouse", "orchard", "bursary", "conservatory", "foundry",
             "hangar", "printworks", "sanatorium", "boathouse", "seminary",
             "dovecote", "almshouse"]

    def _spread_pool(self, scenes=8, holders=4, q_types=("Q3", "Q7")):
        pool, n = [], 0
        for q in q_types:
            for s in range(scenes):
                for h in range(holders):
                    a = self.NOUNS[n % len(self.NOUNS)]
                    b = self.NOUNS[(n + 7) % len(self.NOUNS)]
                    topic = f"whoever countersigned the {a} {b} was already dead"
                    n += 1
                    basis = ([{"false_belief": topic}] if q == "Q3"
                             else [told(topic, (s + h) % 2 == 0)])
                    pool.append(pack(q_type=q, holder=f"HOLDER{h}",
                                     scene=f"s_{s:03d}", basis=basis,
                                     t_start=float(s * 100), t_end=float(s * 100 + 90),
                                     roster={f"HOLDER{h}": []}))
        return pool

    def _lopsided_pool(self):
        """One Q3 cell: a scene whose four packs are the richest in the film, and
        seven scenes that are merely fine.

        This is the shape that put 21 of 100 questions on one scene of
        conclave-2024, and it is deliberately ONE cell — Q7 would drag its
        polarity interleave in and Q1 its cohort basis, and neither is what is
        under test here. The type round-robin is covered separately.
        """
        pool = []
        for s in range(8):
            for h in range(4):
                n = s * 4 + h
                words = [self.NOUNS[(n + i * 5) % len(self.NOUNS)]
                         for i in range(4 if s == 0 else 1)]
                topic = ("whoever countersigned the " + " ".join(words)
                         + " ledger was already dead" if s == 0
                         else f"the {words[0]} moved")
                pool.append(pack(q_type="Q3", holder=f"HOLDER{h}",
                                 scene=f"s_{s:03d}",
                                 basis=[{"false_belief": topic}],
                                 t_start=float(s * 100), t_end=float(s * 100 + 90),
                                 roster={f"HOLDER{h}": []}))
        return pool

    def test_coverage_visits_more_scenes_than_ranking_alone(self):
        pool = self._lopsided_pool()
        cov = select(pool, 8, seed=3, mode="coverage")
        ranked = select(pool, 8, seed=3, mode="scored")
        assert len({p.anchor["scene_id"] for p in cov}) > \
               len({p.anchor["scene_id"] for p in ranked})

    def test_coverage_caps_what_the_richest_scene_takes(self):
        pool = self._lopsided_pool()
        cov = collections.Counter(p.anchor["scene_id"]
                                  for p in select(pool, 8, seed=3, mode="coverage"))
        ranked = collections.Counter(p.anchor["scene_id"]
                                     for p in select(pool, 8, seed=3, mode="scored"))
        # Ranking drains the rich scene before it looks anywhere else.
        assert ranked["s_000"] == 4
        assert cov["s_000"] < ranked["s_000"]

    def test_coverage_spreads_over_holders(self):
        pool = self._spread_pool()
        cov = select(pool, 16, seed=3, mode="coverage")
        busiest = max(collections.Counter(p.holder for p in cov).values())
        # 4 holders, 16 questions: an even walk gives 4 each. Ranking alone has
        # no reason to leave the first holder it likes.
        assert busiest <= 6

    def test_coverage_spreads_over_runtime(self):
        # Anchors run 0s..800s, so every decile of the 890s span is reachable.
        pool = self._spread_pool()
        cov = select(pool, 16, seed=3, mode="coverage")
        durations = film_durations(pool)
        bins = {runtime_bin(p, durations[p.film_id]) for p in cov}
        assert len(bins) >= 6

    def test_coverage_keeps_the_type_round_robin(self):
        # The user-facing guarantee that did NOT change: every cell contributes
        # before any contributes twice.
        pool = self._spread_pool()
        chosen = select(pool, 2, seed=3, mode="coverage")
        assert len({(p.film_id, p.q_type) for p in chosen}) == 2

    def test_quality_floor_prefers_a_good_pack_over_a_fresh_scene(self):
        # One rich pack on an already-visited scene against a stub on a fresh
        # one. Coverage alone buys the fresh scene; the floor is what stops it.
        rich = "the tape recording proves Michelle is an Andromedan official"
        pool = [pack(scene="s_001", holder="A", basis=[{"false_belief": rich}]),
                pack(scene="s_001", holder="B",
                     basis=[{"false_belief": "the harbor master forged the ledger "
                                             "and the notary countersigned it"}]),
                pack(scene="s_002", holder="C", basis=[{"false_belief": "no"}])]
        chosen = select(pool, 2, seed=3, mode="coverage")
        assert all(score(p) >= score(pool[2]) for p in chosen)

    def test_same_arguments_same_draw(self):
        pool = self._spread_pool()
        a = select(pool, 12, seed=11, mode="coverage")
        b = select(pool, 12, seed=11, mode="coverage")
        assert [id(x) for x in a] == [id(x) for x in b]

    def test_unknown_mode_is_refused_rather_than_silently_ranked(self):
        with pytest.raises(ValueError):
            select(self._spread_pool(), 4, seed=1, mode="stratified")

    def test_exhausted_pool_returns_what_exists(self):
        pool = self._spread_pool(scenes=2, holders=1, q_types=("Q3",))
        assert len(select(pool, 10_000, seed=1, mode="coverage")) == 2

    def test_report_names_the_type_a_busy_scene_corners(self):
        # Q7 exists only at s_000; Q3 is spread. The report must say so rather
        # than call the concentration a selection artefact.
        pool = [pack(q_type="Q3", scene=f"s_{s:03d}", holder="A",
                     basis=[{"false_belief": f"the {self.NOUNS[s]} was never sold"}])
                for s in range(6)]
        pool += [pack(q_type="Q7", scene="s_000", holder="A",
                      basis=[told(f"the {self.NOUNS[10 + i]} was altered in transit",
                                  True)])
                 for i in range(4)]
        chosen = select(pool, 10, seed=1, mode="coverage")
        assert "Q7 (4 of its 4)" in coverage_report(chosen, pool)


class TestCapCells:
    def test_zero_or_none_means_no_cap(self):
        pool = [pack(scene=f"s_{i:03d}", basis=[{"false_belief": f"claim {i}"}])
                for i in range(10)]
        assert len(cap_cells(pool, 0)) == 10
        assert len(cap_cells(pool, None)) == 10

    def test_cap_keeps_the_best_of_a_cell_not_the_first(self):
        # The bug this replaced: packs_for(limit=N) truncated the enumeration, so
        # the cap fell wherever the loop happened to be. A ranked cap keeps the
        # pack that scores highest whatever order it arrived in.
        stub = pack(scene="s_001", basis=[{"false_belief": "no"}])
        rich = pack(scene="s_002",
                    basis=[{"false_belief": "the tape recording proves Michelle "
                                            "is an Andromedan official"}])
        assert cap_cells([stub, rich], 1) == [rich]

    def test_cap_is_per_cell_not_global(self):
        pool = ([pack(q_type="Q3", scene=f"s_{i:03d}",
                      basis=[{"false_belief": f"the {noun} was never sold"}])
                 for i, noun in enumerate(TestCoverage.NOUNS[:5])]
                + [pack(q_type="Q1", scene=f"s_{i:03d}",
                        basis=[{"character": "A", "knows": True},
                               {"character": "B", "knows": False}])
                   for i in range(5)])
        capped = cap_cells(pool, 2)
        assert len(capped) == 4
        assert {p.q_type for p in capped} == {"Q3", "Q1"}
