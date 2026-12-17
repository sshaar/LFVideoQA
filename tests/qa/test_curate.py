"""Tests for S1c curation. No network: pure code over draft-shaped records.

The detector's two rules are pinned against the cases that tuned them on the
388-draft corpus — including the pair that must NEVER merge: two holders'
receptions of one accusation, 0.80 question-similarity, opposite verdicts.
"""
from __future__ import annotations

import json

from lfvqa.dataset.qa.curate import (curate, load_exclusions, near_dup_clusters,
                                   norm_question)


def rec(q, holder="ANNIE", scene="s_001", film="f", outline=(), lints=(),
        q_type="Q4"):
    return {"film_id": film, "q_type": q_type, "holder": holder,
            "anchor": {"scene_id": scene}, "question": q,
            "answer_outline": [{"claim": c} for c in outline],
            "lints": list(lints)}


class TestRuleA:
    def test_same_holder_wording_twins_merge(self):
        # The N3/Q2 pair measured at 0.78: one person, one moment, two type
        # templates.
        rs = [rec("At the casino bar, what chain leads Charlie to revise her "
                  "theory about Natalie's disappearance?", holder="CHARLIE",
                  outline=["a"]),
              rec("At the casino bar, when does Charlie revise her theory about "
                  "Natalie's disappearance?", holder="CHARLIE", outline=["b"])]
        assert near_dup_clusters(rs) == [[0, 1]]

    def test_different_scenes_never_merge(self):
        rs = [rec("At the bar, when does Charlie revise her theory?", scene="s_1"),
              rec("At the bar, when does Charlie revise her theory?", scene="s_2")]
        assert near_dup_clusters(rs) == []

    def test_reciprocal_perspectives_are_exempt_from_rule_a(self):
        # 0.80 wording similarity, different holders, OPPOSITE verdicts — the
        # pair the same-holder restriction exists to protect.
        rs = [rec("In the office, over the photograph, what does Cliff make of "
                  "Charlie's accusation about Caine?", holder="CLIFF",
                  outline=["Cliff does not accept the claim that Caine murdered "
                           "the housekeeper.",
                           "He argues the photograph provides no solid link."]),
              rec("In the office, over the photograph, what does Sterling make "
                  "of Charlie's accusation about Caine?", holder="STERLING",
                  outline=["Sterling is persuaded that Caine had the housekeeper "
                           "killed after she photographed his laptop.",
                           "He orders a robbery before contacting authorities."])]
        assert near_dup_clusters(rs) == []


class TestRuleB:
    def test_cross_holder_same_fact_merges_after_name_stripping(self):
        # Two colleagues witnessing one firing: names differ, fact identical.
        rs = [rec("During the compliance video, how does Campbell learn Quinn's "
                  "employment status?", holder="CAMPBELL",
                  outline=["Campbell learns through shared witnessing: he sees "
                           "Quinn's outburst and security restraining him.",
                           "From that public incident, Campbell understands "
                           "Quinn has been fired; nobody privately tells him."]),
              rec("During the compliance video, how does Emily learn Quinn's "
                  "employment status?", holder="EMILY",
                  outline=["Emily learns by witnessing Quinn dragged out by "
                           "security, rather than a private report.",
                           "From that shared sight she understands Quinn has "
                           "been fired."])]
        assert near_dup_clusters(rs) == [[0, 1]]


class TestCurate:
    def test_exclusions_apply_on_normalized_text(self, tmp_path):
        ex = tmp_path / "ex.jsonl"
        ex.write_text(json.dumps(
            {"question": "  At the bar,  WHEN does she leave? ",
             "reason": "trivial"}) + "\n")
        rs = [rec("At the bar, when does she leave?"),
              rec("At the bar, what does she believe?")]
        kept, dropped = curate(rs, load_exclusions([ex]))
        assert len(kept) == 1 and "trivial" in dropped[0]["curation_drop_reason"]

    def test_cluster_keeps_fewest_lints_then_fuller_outline(self):
        rs = [rec("At the bar, when does Charlie revise her theory?",
                  holder="C", outline=["a"], lints=["two_part"]),
              rec("At the bar, what chain leads Charlie to revise her theory?",
                  holder="C", outline=["a", "b"])]
        kept, dropped = curate(rs)
        assert len(kept) == 1 and kept[0]["answer_outline"][1]["claim"] == "b"
        assert "near_duplicate" in dropped[0]["curation_drop_reason"]

    def test_scene_cap(self):
        # Distinct content per record — a name-swapped fixture would (correctly)
        # trip Rule B before the cap ever ran.
        topics = ["the forged harbour ledger", "her brother surviving the fire",
                  "the inheritance rightfully belonging elsewhere",
                  "the midnight departure nobody witnessed",
                  "the poisoned decanter on the sideboard",
                  "the telegram hidden inside the piano"]
        rs = [rec(f"At the bar, what does P{i} believe about {t}?",
                  holder=f"P{i}", outline=[f"P{i} believes {t}."])
              for i, t in enumerate(topics)]
        kept, dropped = curate(rs, max_per_scene=4)
        assert len(kept) == 4
        assert all("scene_cap" in d["curation_drop_reason"] for d in dropped)

    def test_drop_linted_is_opt_in(self):
        rs = [rec("At the bar, what does she believe?", lints=["two_part"])]
        assert len(curate(rs)[0]) == 1
        kept, dropped = curate(rs, drop_linted=True)
        assert not kept and "lints" in dropped[0]["curation_drop_reason"]

    def test_every_drop_carries_a_reason(self):
        rs = [rec("At the bar, when does Charlie revise her theory?", holder="C"),
              rec("At the bar, what chain leads Charlie to revise her theory?",
                  holder="C")]
        _, dropped = curate(rs)
        assert all(d.get("curation_drop_reason") for d in dropped)
