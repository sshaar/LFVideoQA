"""P4s plumbing (scriptgate.py). No network: the stage's own spend discipline is
under test — a cache miss must never reach OpenAI unless ``--live`` — along with
verdict application, prior-belief origin lookup, and scene selection.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from lfvqa.common.openai import llm
from lfvqa.dataset.qa import batch as batch_mod
from lfvqa.dataset.qa import scriptgate as SG


def _rec(claims, retired=False):
    return {"example_id": "film_Q3_X_s_010_0", "film_id": "film", "q_type": "Q3",
            "holder": "X", "anchor": {"scene_id": "s_010"}, "question": "q?",
            "gold_answer": "gold", "claims": claims, "retired": retired,
            "retired_why": None, "prose_stale": False, "n_claims": len(claims),
            "n_kept": sum(c["verdict"] == "entailed" for c in claims),
            "n_core": sum(c["verdict"] == "entailed" and c["role"] == "core"
                          for c in claims),
            "gold_verdicts": {"c1": "asserted"}, "gold_recall": 1.0,
            "gold_gaps": [], "build_error": False}


def _claim(i, role="core", verdict="entailed"):
    return {"id": f"c{i}", "claim": f"claim {i}", "role": role, "verdict": verdict}


def _gate(verdicts, **extra):
    g = {"verdicts": {k: {"label": v[0], "rewrite": v[1] if len(v) > 1 else "",
                          "why": "w"} for k, v in verdicts.items()},
         "scenes": ["s_009", "s_010", "s_011"], "p4s_fingerprint": "abc",
         "answers_question": "yes", "revised_gold": "", "revised_question": "",
         "revised_type": "", "revision_note": ""}
    g.update(extra)
    return g


# --------------------------------------------------------------------------- #
# apply_gate
# --------------------------------------------------------------------------- #

def test_all_supported_changes_nothing_but_the_stamp():
    rec = _rec([_claim(1), _claim(2), _claim(3, "context")])
    out = SG.apply_gate(rec, _gate({"c1": ("supported",), "c2": ("supported",),
                                    "c3": ("supported",)}))
    assert not out["retired"] and not out["prose_stale"]
    assert out["gold_verdicts"] == {"c1": "asserted"}      # kept: nothing changed
    assert out["script_gate"]["changed"] is False
    assert out["script_gate"]["reason"] is None
    assert [c["verdict"] for c in out["claims"]] == ["entailed"] * 3
    assert rec["claims"][0].get("script_why") is None       # pure: input untouched


def test_unsupported_claim_is_dropped_and_prose_marked_stale():
    rec = _rec([_claim(1), _claim(2), _claim(3, "context")])
    out = SG.apply_gate(rec, _gate({"c1": ("supported",), "c2": ("supported",),
                                    "c3": ("unsupported",)}))
    assert out["claims"][2]["verdict"] == "script_unsupported"
    assert out["n_kept"] == 2 and out["n_core"] == 2
    assert not out["retired"]
    assert out["prose_stale"] is True
    # gold verdicts were certified against the old set: cleared, not kept
    assert "gold_verdicts" not in out and "gold_recall" not in out


def test_contradicted_core_retires_with_script_gate_reason():
    rec = _rec([_claim(1), _claim(2), _claim(3, "context")])
    out = SG.apply_gate(rec, _gate({"c1": ("contradicted",), "c2": ("supported",),
                                    "c3": ("supported",)}), policy="strict")
    assert out["retired"] and out["retired_why"] == "script_gate"
    assert out["script_gate"]["reason"] == "core_contradicted"
    assert out["claims"][0]["verdict"] == "script_contradicted"


def test_contradicted_context_does_not_retire_by_itself():
    rec = _rec([_claim(1), _claim(2), _claim(3, "context")])
    out = SG.apply_gate(rec, _gate({"c1": ("supported",), "c2": ("supported",),
                                    "c3": ("contradicted",)}))
    assert not out["retired"]
    assert out["script_gate"]["contradicted"] == 1


def test_kept_below_min_retires():
    rec = _rec([_claim(1), _claim(2)])
    out = SG.apply_gate(rec, _gate({"c1": ("supported",), "c2": ("unsupported",)}),
                        policy="strict")
    assert out["retired"] and out["script_gate"]["reason"] == "kept_below_min"


def test_no_core_retires():
    rec = _rec([_claim(1), _claim(2, "context"), _claim(3, "context")])
    out = SG.apply_gate(rec, _gate({"c1": ("unsupported",), "c2": ("supported",),
                                    "c3": ("supported",)}))
    assert out["retired"] and out["script_gate"]["reason"] == "no_core"


def test_rewrite_strips_the_qualifier_and_keeps_the_claim():
    rec = _rec([_claim(1), _claim(2)])
    rec["claims"][0]["claim"] = "Duncan falsely believes Bella stayed well."
    out = SG.apply_gate(rec, _gate({
        "c1": ("supported", "Duncan believes Bella stayed well."),
        "c2": ("supported",)}))
    c1 = out["claims"][0]
    assert c1["verdict"] == "entailed"
    assert c1["claim"] == "Duncan believes Bella stayed well."
    assert c1["script_rewrite_from"] == "Duncan falsely believes Bella stayed well."
    assert out["script_gate"]["rewritten"] == 1
    assert out["prose_stale"] is True         # the prose still says "falsely"
    assert not out["retired"]


def test_already_dropped_claims_are_not_judged():
    rec = _rec([_claim(1), _claim(2), _claim(3, verdict="not_entailed")])
    out = SG.apply_gate(rec, _gate({"c1": ("supported",), "c2": ("supported",),
                                    "c3": ("contradicted",)}))
    assert out["claims"][2]["verdict"] == "not_entailed"   # untouched
    assert out["script_gate"]["judged"] == 2


def test_already_retired_record_keeps_its_reason():
    rec = _rec([_claim(1), _claim(2)], retired=True)
    rec["retired_why"] = "gold_gate"
    out = SG.apply_gate(rec, _gate({"c1": ("contradicted",), "c2": ("supported",)}),
                        policy="strict")
    assert out["retired_why"] == "gold_gate"


# --------------------------------------------------------------------------- #
# prior-belief origin + scene selection
# --------------------------------------------------------------------------- #

def _film():
    return SimpleNamespace(first_order={"PATRICK": {"updates": [
        {"scene_id": "s_016", "inferred": [
            {"claim": "Patrick's immediate upcoming match opponent is Art Donaldson."}],
         "told": [], "revisions": [], "false_beliefs_held": []},
        {"scene_id": "s_020", "inferred": [], "told": [
            {"proposition": "Tashi is the junior champion"}],
         "revisions": [], "false_beliefs_held": []},
        {"scene_id": "s_028", "inferred": [], "told": [], "revisions": [
            {"prior_belief": "[B44] — Patrick's immediate upcoming match opponent is Art Donaldson.",
             "revised_to": "opposite sides of the draw"}],
         "false_beliefs_held": []},
    ]}}, scenes=[])


def test_prior_origin_resolves_the_tagged_text_to_its_first_scene():
    basis = [{"prior_belief": "[B44] — Patrick's immediate upcoming match opponent "
                              "is Art Donaldson.", "revised_to": "x",
              "trigger_event_ids": ["e_028_2"]}]
    assert SG.prior_origin_scenes(_film(), "PATRICK", basis, "s_028") == ["s_016"]


def test_prior_origin_ignores_scenes_at_or_after_the_anchor():
    basis = [{"prior_belief": "opposite sides of the draw"}]
    assert SG.prior_origin_scenes(_film(), "PATRICK", basis, "s_028") == []


def test_prior_origin_tolerates_minor_rewording():
    basis = [{"prior_belief": "[B1] Patrick's upcoming match opponent is Art Donaldson"}]
    assert SG.prior_origin_scenes(_film(), "PATRICK", basis, "s_028") == ["s_016"]


def test_scene_ids_window_plus_cited_plus_origin():
    rec = {"anchor": {"scene_id": "s_028"}, "holder": "PATRICK", "q_type": "Q2"}
    draft = {"answer_outline": [{"claim": "x", "source_path": "scenes[s_050].canonical_events[e_050_1]"}]}
    basis = [{"prior_belief": "[B44] — Patrick's immediate upcoming match opponent is Art Donaldson."}]
    sids, why = SG.scene_ids_for(rec, draft, _film(), basis)
    assert sids == ["s_016", "s_027", "s_028", "s_029", "s_050"]
    assert why["s_016"] == "prior_origin" and why["s_050"] == "cited"
    assert why["s_028"] == "anchor" and why["s_027"] == "window"


def test_q3_false_belief_origin_is_resolved_like_a_prior():
    film = SimpleNamespace(first_order={"D": {"updates": [
        {"scene_id": "s_030", "inferred": [], "told": [],
         "revisions": [], "false_beliefs_held": ["Bella stayed well in the streets."]},
        {"scene_id": "s_059", "inferred": [], "told": [], "revisions": [],
         "false_beliefs_held": ["Bella stayed well in the streets."]}]}}, scenes=[])
    rec = {"anchor": {"scene_id": "s_059"}, "holder": "D", "q_type": "Q3"}
    basis = [{"false_belief": "Bella stayed well in the streets.", "scene_id": "s_059"}]
    sids, why = SG.scene_ids_for(rec, None, film, basis)
    assert "s_030" in sids and why["s_030"] == "prior_origin"


def test_context_span_is_clipped_capped_and_nearest_first():
    ids = SG.context_scene_ids("s_010", ["s_009", "s_010", "s_011", "s_050"], n_scenes=60,
                               before=3, after=2, around=1, cap=100)
    assert ids == [f"s_{j:03d}" for j in (7, 8, 9, 10, 11, 12, 49, 50, 51)]
    # clipped to the film
    assert SG.context_scene_ids("s_002", ["s_002"], n_scenes=60, before=5, after=1,
                                around=0, cap=100) == ["s_001", "s_002", "s_003"]
    # capped: the scenes nearest the anchor survive
    capped = SG.context_scene_ids("s_010", ["s_050"], n_scenes=60, before=10, after=10,
                                  around=2, cap=5)
    assert capped == [f"s_{j:03d}" for j in (8, 9, 10, 11, 12)]
    assert SG.context_scene_ids("", [], n_scenes=60) == []


# --------------------------------------------------------------------------- #
# spend discipline
# --------------------------------------------------------------------------- #

@pytest.fixture
def no_live(monkeypatch):
    calls = []

    def boom(*a, **k):
        calls.append(a)
        raise AssertionError("live OpenAI call attempted")
    monkeypatch.setattr(llm, "run_pass", boom)
    monkeypatch.setattr("lfvqa.common.cache.get_cached_response", lambda key: None)
    monkeypatch.setattr("lfvqa.common.cache.set_active_model", lambda m: None)
    return calls


def test_cache_miss_without_live_is_pending_not_a_call(no_live):
    with pytest.raises(SG.Pending):
        SG._call("sys", "user", SG.GateOut, "[qagen-claims-scriptgate]:[x]", "m",
                 "medium", live=False)
    assert no_live == []


def test_cache_miss_under_collector_is_collected_not_called(no_live, monkeypatch):
    monkeypatch.setattr(batch_mod, "get_cached_response", lambda key: None,
                        raising=False)
    monkeypatch.setattr("lfvqa.common.cache.get_active_model", lambda: "m")
    with batch_mod._collector():
        with pytest.raises(batch_mod._Pending):
            SG._call("sys", "user", SG.GateOut, "[qagen-claims-scriptgate]:[x]", "m",
                     "medium", live=False)
        collected = dict(batch_mod._COLLECTED)
    assert list(collected) == ["[qagen-claims-scriptgate]:[x]"]
    assert collected["[qagen-claims-scriptgate]:[x]"]["schema"] is SG.GateOut
    assert no_live == []
    assert not batch_mod.is_collecting()


def test_cache_hit_is_served_without_any_call(no_live, monkeypatch):
    payload = {"verdicts": [{"id": "c1", "label": "supported", "rewrite": "", "why": "w"}],
               "answers_question": "yes", "revised_gold": "", "revised_question": "",
               "revised_type": "", "revision_note": ""}
    monkeypatch.setattr("lfvqa.common.cache.get_cached_response", lambda key: payload)
    got = SG._call("sys", "user", SG.GateOut, "[qagen-claims-scriptgate]:[x]", "m",
                   "medium", live=False)
    assert got.verdicts[0].label == "supported"
    assert no_live == []


def test_gate_question_defaults_a_skipped_claim_to_unsupported(monkeypatch):
    rec = _rec([_claim(1), _claim(2)])
    monkeypatch.setattr(SG, "build_prompt", lambda r, d, *a: ("user", "dig", ["s_010"]))
    monkeypatch.setattr(SG, "_call", lambda *a, **k: SG.GateOut(verdicts=[
        SG._GateVerdict(id="c1", label="supported", rewrite="", why="w"),
        SG._GateVerdict(id="c9", label="supported", rewrite="", why="stray id")],
        answers_question="yes", revised_gold="", revised_question="",
        revised_type="", revision_note=""))
    gate = SG.gate_question(rec, None)
    assert gate["verdicts"]["c1"]["label"] == "supported"
    assert gate["verdicts"]["c2"]["label"] == "unsupported"
    assert "c9" not in gate["verdicts"]


def test_stratified_spreads_over_types_deterministically():
    rows = [{"q_type": t, "example_id": f"{t}_{i}"} for t in ("Q1", "Q7", "N1")
            for i in range(10)]
    a = SG.stratified(rows, 6, seed=1)
    b = SG.stratified(rows, 6, seed=1)
    assert [r["example_id"] for r in a] == [r["example_id"] for r in b]
    assert sorted(r["q_type"] for r in a) == ["N1", "N1", "Q1", "Q1", "Q7", "Q7"]


def test_select_by_ids_reports_missing(tmp_path, capsys):
    rows = [{"q_type": "Q1", "example_id": "a", "film_id": "f", "retired": False},
            {"q_type": "Q1", "example_id": "b", "film_id": "f", "retired": True}]
    ids = tmp_path / "ids.txt"
    ids.write_text("a\nb\nzzz\n")
    args = SimpleNamespace(ids=ids, film=None, q_type=None, sample=None)
    picked = SG.select(rows, args)
    assert [r["example_id"] for r in picked] == ["a"]
    assert "2 id(s) not live" in capsys.readouterr().out


def test_write_outputs_is_a_drop_in_replacement(tmp_path):
    rows = [_rec([_claim(1), _claim(2)]), {**_rec([_claim(1), _claim(2)]),
                                          "example_id": "other"}]
    gated = [SG.apply_gate(rows[0], _gate({"c1": ("supported",), "c2": ("unsupported",)}),
                           policy="strict")]
    path = SG.write_outputs(rows, [_gate({})], gated, [], tmp_path, {"total": {}})
    back = [json.loads(l) for l in path.read_text().splitlines()]
    assert [r["example_id"] for r in back] == [rows[0]["example_id"], "other"]
    assert back[0]["retired"] and back[0]["retired_why"] == "script_gate"
    assert "script_gate" not in back[1]
    assert (tmp_path / "gate.jsonl").exists() and (tmp_path / "report.json").exists()


# --------------------------------------------------------------------------- #
# policies and the revision path
# --------------------------------------------------------------------------- #

def test_guarded_policy_keeps_a_question_with_one_contradicted_core_of_many():
    rec = _rec([_claim(1), _claim(2), _claim(3), _claim(4, "context")])
    out = SG.apply_gate(rec, _gate({"c1": ("contradicted",), "c2": ("supported",),
                                    "c3": ("supported",), "c4": ("supported",)}))
    assert not out["retired"]
    assert out["script_gate"]["policy"] == "guarded"
    assert out["script_gate"]["core_contradicted"] == 1


def test_guarded_policy_retires_when_contradicted_cores_reach_survivors():
    rec = _rec([_claim(1), _claim(2), _claim(3)])
    out = SG.apply_gate(rec, _gate({"c1": ("contradicted",), "c2": ("contradicted",),
                                    "c3": ("supported",)}))
    assert out["retired"] and out["script_gate"]["reason"] == "core_mostly_contradicted"


def test_lenient_policy_keeps_until_no_core_survives():
    rec = _rec([_claim(1), _claim(2), _claim(3)])
    out = SG.apply_gate(rec, _gate({"c1": ("contradicted",), "c2": ("contradicted",),
                                    "c3": ("supported",)}), policy="lenient")
    assert not out["retired"]
    out = SG.apply_gate(rec, _gate({"c1": ("contradicted",), "c2": ("contradicted",),
                                    "c3": ("unsupported",)}), policy="lenient")
    assert out["retired"] and out["script_gate"]["reason"] == "no_core"


def test_revised_gold_replaces_prose_and_clears_stale():
    rec = _rec([_claim(1), _claim(2), _claim(3)])
    out = SG.apply_gate(rec, _gate({"c1": ("supported",), "c2": ("supported",),
                                    "c3": ("unsupported",)},
                                   revised_gold="New gold asserting claim 1 and claim 2."))
    assert out["gold_answer"] == "New gold asserting claim 1 and claim 2."
    assert out["gold_answer_s2"] == "gold"
    assert out["prose_repaired"] and not out["prose_stale"]
    assert out["s2b_fingerprint"] == "scriptgate:abc"


def test_revised_question_accepted_when_clean_and_same_type():
    rec = _rec([_claim(1), _claim(2), _claim(3)])
    out = SG.apply_gate(rec, _gate(
        {"c1": ("unsupported",), "c2": ("supported",), "c3": ("supported",)},
        answers_question="no", revised_type="Q3",
        revised_question="At the mill window, what does Bo take the situation to be?",
        revised_gold="Bo takes it that claim 2 and claim 3."))
    assert not out["retired"]
    assert out["question"].startswith("At the mill window")
    assert out["question_revised_from"] == "q?"
    assert out["script_gate"]["revision"]["revised"] is True
    assert out["gold_answer"].startswith("Bo takes")


def test_revised_question_rejected_by_lints_retires_not_answerable():
    rec = _rec([_claim(1), _claim(2), _claim(3)])
    out = SG.apply_gate(rec, _gate(
        {"c1": ("unsupported",), "c2": ("supported",), "c3": ("supported",)},
        answers_question="no", revised_type="Q3",
        revised_question="At the mill, does Bo believe claim 2, or claim 3?"))
    assert out["retired"] and out["script_gate"]["reason"] == "not_answerable"
    assert "disjunctive" in out["script_gate"]["revision"]["lints"]


def test_revised_question_of_other_type_retires_unless_allowed():
    rec = _rec([_claim(1), _claim(2), _claim(3)])
    g = _gate({"c1": ("unsupported",), "c2": ("supported",), "c3": ("supported",)},
              answers_question="no", revised_type="N3",
              revised_question="At the mill window, what leads Bo toward Grace?",
              revised_gold="x")
    out = SG.apply_gate(rec, g)
    assert out["retired"] and out["script_gate"]["reason"] == "not_answerable"
    assert out["script_gate"]["revision"]["lints"] == ["type_changed:N3"]
    out = SG.apply_gate(rec, g, allow_retype=True)
    assert not out["retired"] and out["q_type"] == "N3" and out["q_type_original"] == "Q3"


def test_not_answerable_without_a_revision_retires():
    rec = _rec([_claim(1), _claim(2), _claim(3)])
    out = SG.apply_gate(rec, _gate({"c1": ("unsupported",), "c2": ("supported",),
                                    "c3": ("supported",)}, answers_question="no"))
    assert out["retired"] and out["script_gate"]["reason"] == "not_answerable"
    assert out["script_gate"]["revision"]["lints"] == ["no_revision"]


def test_answers_yes_ignores_a_stray_revised_question():
    rec = _rec([_claim(1), _claim(2), _claim(3)])
    out = SG.apply_gate(rec, _gate({"c1": ("unsupported",), "c2": ("supported",),
                                    "c3": ("supported",)},
                                   answers_question="yes", revised_question="Why?"))
    assert out["question"] == "q?" and not out["retired"]


def test_type_code_is_parsed_from_the_echoed_description():
    assert SG._type_code("Q1 cohort knowledge split (what each ...)") == "Q1"
    assert SG._type_code("n3 causal chain to a belief") == "N3"
    assert SG._type_code("") == ""


def test_revision_lints_forgive_verb_pairs_and_named_cohorts():
    core = [{"claim": "Camilla believes the shots contain snake venom."},
            {"claim": "Heather believes the shots contain snake venom."}]
    q = "At the pool, what do Camilla, Heather, and Frida believe the bright green shots contain?"
    assert SG.revision_lints(q, core, "CAMILLA", "Q1", "At the pool, what does each woman think?") == []
    q2 = "During the raid, what do Monk and Carl understand or believe about the object?"
    assert "disjunctive" not in SG.revision_lints(q2, core, "CARL", "Q1", "x?")
    q3 = "At the pool, does Camilla believe venom, or tequila?"
    assert "disjunctive" in SG.revision_lints(q3, core, "CAMILLA", "Q1", "x?")
    leak = "At the pool, what does Camilla believe about the snake venom in the shots?"
    assert "answer_in_question" in SG.revision_lints(leak, core, "CAMILLA", "Q1", "x?")


def test_revision_must_keep_the_holder():
    core = [{"claim": "Bo Chow sings toward Grace Chow."}]
    orig = "At the mill window, how does Joan work out whom Bo is addressing?"
    moved = "At the mill window, how does Grace Chow determine whom Bo Chow is addressing?"
    assert "holder_changed" in SG.revision_lints(moved, core, "JOAN", "Q4", orig)
    kept = "At the mill window, what does Joan make of Bo's singing?"
    assert "holder_changed" not in SG.revision_lints(kept, core, "JOAN", "Q4", orig)
    # a holder the original never named (descriptor questions) is not enforced
    assert "holder_changed" not in SG.revision_lints(moved, core, "JOAN", "Q4",
                                                     "At the window, what does the singer see?")


# --------------------------------------------------------------------------- #
# outline mode (drafts in, gold + claims + verdicts out)
# --------------------------------------------------------------------------- #

def _draft():
    return {"example_id": "f_Q2_X_s_010_0", "film_id": "f", "q_type": "Q2", "holder": "X",
            "anchor": {"scene_id": "s_010"}, "question": "When does X change her mind?",
            "distractor": "d", "answer_outline": [
                {"claim": "She initially expects the order to work.", "source_path": "a"},
                {"claim": "When they refuse, she realizes it failed and leaves.", "source_path": "b"},
                {"claim": "", "source_path": ""}]}


def test_drafts_as_claims_builds_provisional_records():
    recs = SG.drafts_as_claims([_draft()])
    assert len(recs) == 1
    r = recs[0]
    assert r["from_draft"] and r["gold_answer"] == ""
    assert [c["id"] for c in r["claims"]] == ["c1", "c2"]        # blank dropped
    assert all(c["role"] == "core" and c["verdict"] == "entailed" for c in r["claims"])


def test_outline_mode_applies_final_wording_roles_and_gold():
    rec = SG.drafts_as_claims([_draft()])[0]
    g = _gate({"c1": ("supported",), "c2": ("supported",)},
              revised_gold="X expects the order to work; when they refuse she realizes it failed.")
    g["verdicts"]["c1"].update({"final": "X initially expects her order to make the crowd leave.", "role": "context"})
    g["verdicts"]["c2"].update({"final": "X realizes her order has failed when the crowd refuses.", "role": "core"})
    out = SG.apply_gate(rec, g)
    assert out["claims"][0]["claim"].startswith("X initially expects")
    assert out["claims"][0]["outline_claim"].startswith("She initially")
    assert out["claims"][0]["role"] == "context" and out["claims"][1]["role"] == "core"
    assert out["gold_answer"].startswith("X expects") and not out["prose_stale"]
    assert out["n_core"] == 1 and not out["retired"]
    assert out["script_gate"]["changed"] is True


def test_outline_mode_retires_when_no_core_survives():
    rec = SG.drafts_as_claims([_draft()])[0]
    g = _gate({"c1": ("supported",), "c2": ("unsupported",)}, revised_gold="x")
    g["verdicts"]["c1"].update({"final": "X expects it to work.", "role": "context"})
    g["verdicts"]["c2"].update({"final": "", "role": "core"})
    out = SG.apply_gate(rec, g)
    assert out["retired"] and out["script_gate"]["reason"] == "no_core"


# --------------------------------------------------------------------------- #
# salvage — the second wave on a no-core retirement
# --------------------------------------------------------------------------- #

_REVISED = "At the mill window, what does Bo take the situation to be?"


def _no_core(n_survivors=2, revised=_REVISED, revised_type="Q3"):
    """A record the gate retired for no_core: the one core claim died and
    ``n_survivors`` context claims survived, with a replacement on offer."""
    claims = [_claim(1)] + [_claim(i, "context") for i in range(2, 2 + n_survivors)]
    verdicts = {"c1": ("unsupported",)}
    verdicts.update({c["id"]: ("supported",) for c in claims[1:]})
    gate = _gate(verdicts, answers_question="no", revised_question=revised,
                 revised_type=revised_type, revised_gold="x")
    gated = SG.apply_gate(_rec(claims), gate)
    assert gated["retired"] and gated["script_gate"]["reason"] == "no_core"
    return gated, gate


def _gate2(roles, gold="Bo takes claim 2 to hold; claim 3 follows."):
    g = _gate({cid: ("supported",) for cid in roles}, revised_gold=gold)
    for cid, role in roles.items():
        g["verdicts"][cid].update({"final": f"claim {cid[1:]} final", "role": role})
    return g


def test_salvage_record_needs_no_core_two_survivors_and_a_replacement():
    gated, gate = _no_core()
    cand, why = SG.salvage_record(gated, gate)
    assert why == "" and cand is not None
    assert cand["question"] == _REVISED and cand["question_revised_from"] == "q?"
    assert cand["from_draft"] is True and cand["gold_answer"] == ""
    assert not cand["retired"] and "script_gate" not in cand
    assert cand["salvage_from"]["reason"] == "no_core"
    survivors = [c for c in cand["claims"] if c["verdict"] == "entailed"]
    assert [c["id"] for c in survivors] == ["c2", "c3"]          # ids kept
    assert all(c["role"] == "core" and c["salvage_role_from"] == "context"
               for c in survivors)
    assert cand["claims"][0]["verdict"] == "script_unsupported"  # provenance kept
    assert gated["retired"]                                        # pure

    assert SG.salvage_record(*_no_core(n_survivors=1)) == (None, "survivors_below_min")
    assert SG.salvage_record(*_no_core(revised="")) == (None, "no_revision")
    live = SG.apply_gate(_rec([_claim(1), _claim(2)]),
                         _gate({"c1": ("supported",), "c2": ("supported",)}))
    assert SG.salvage_record(live, _gate({})) == (None, "not_no_core")


def test_salvage_record_honours_the_type_rule_and_the_lints():
    gated, gate = _no_core(revised_type="N3")
    assert SG.salvage_record(gated, gate) == (None, "type_changed:N3")
    cand, why = SG.salvage_record(gated, gate, allow_retype=True)
    assert why == "" and cand["q_type"] == "N3" and cand["q_type_original"] == "Q3"
    gated, gate = _no_core(revised="At the mill, does Bo believe claim 2, or claim 3?")
    cand, why = SG.salvage_record(gated, gate)
    assert cand is None and why.startswith("lints:") and "disjunctive" in why


def test_apply_salvage_recovers_the_question_with_roles_and_gold():
    cand, _ = SG.salvage_record(*_no_core())
    out = SG.apply_salvage(cand, _gate2({"c2": "core", "c3": "context"}))
    assert not out["retired"] and out["salvaged"] is True
    assert out["question"] == _REVISED and out["question_revised_from"] == "q?"
    assert out["gold_answer"].startswith("Bo takes") and not out["prose_stale"]
    roles = {c["id"]: c["role"] for c in out["claims"] if c["verdict"] == "entailed"}
    assert roles == {"c2": "core", "c3": "context"} and out["n_core"] == 1
    assert out["script_gate"]["salvaged"] is True
    assert out["script_gate"]["salvage_from"]["reason"] == "no_core"
    assert "from_draft" not in out and "salvage_from" not in out
    assert "gold_verdicts" not in out                 # the new gold is uncertified


def test_apply_salvage_does_not_chase_a_third_question():
    cand, _ = SG.salvage_record(*_no_core())
    g = _gate2({"c2": "core", "c3": "core"})
    g.update(answers_question="no", revised_question="Why?", revised_type="Q3")
    out = SG.apply_salvage(cand, g)
    assert out["retired"] and out["script_gate"]["reason"] == "not_answerable"
    assert out["salvaged"] is False and out["question"] == _REVISED


def test_apply_salvage_fails_when_no_core_survives_the_second_call():
    cand, _ = SG.salvage_record(*_no_core())
    out = SG.apply_salvage(cand, _gate2({"c2": "context", "c3": "context"}))
    assert out["retired"] and out["script_gate"]["reason"] == "no_core"


def _args(**over):
    base = dict(model="m", effort="medium", live=False, context="whole",
                policy="guarded", allow_retype=False, salvage=True,
                repair_prose=False, selftest=False)
    base.update(over)
    return SimpleNamespace(**base)


def _fake_gate_question(gate1, gate2):
    def fake(rec, draft, *a, **k):
        if rec.get("salvage_from"):
            if isinstance(gate2, Exception):
                raise gate2
            return gate2
        return gate1
    return fake


def test_run_salvages_a_no_core_retirement(monkeypatch):
    claims = [_claim(1), _claim(2, "context"), _claim(3, "context")]
    gate1 = _gate({"c1": ("unsupported",), "c2": ("supported",), "c3": ("supported",)},
                  answers_question="no", revised_question=_REVISED,
                  revised_type="Q3", revised_gold="x")
    gate2 = _gate2({"c2": "core", "c3": "context"})
    monkeypatch.setattr(SG, "gate_question", _fake_gate_question(gate1, gate2))

    gates, gated, pending = SG.run([_rec(claims)], {}, _args(), out_dir=None)
    assert pending == [] and len(gated) == 1
    assert not gated[0]["retired"] and gated[0]["salvaged"]
    assert gated[0]["question"] == _REVISED
    assert gates[0]["salvage"] is gate2

    gates, gated, pending = SG.run([_rec(claims)], {}, _args(salvage=False), out_dir=None)
    assert gated[0]["retired"] and gated[0]["script_gate"]["reason"] == "no_core"
    assert "salvage" not in gated[0]["script_gate"] and "salvage" not in gates[0]


def test_run_writes_the_first_wave_while_the_salvage_call_is_pending(monkeypatch):
    claims = [_claim(1), _claim(2, "context"), _claim(3, "context")]
    gate1 = _gate({"c1": ("unsupported",), "c2": ("supported",), "c3": ("supported",)},
                  answers_question="no", revised_question=_REVISED,
                  revised_type="Q3", revised_gold="x")
    monkeypatch.setattr(SG, "gate_question",
                        _fake_gate_question(gate1, SG.Pending("not cached")))
    gates, gated, pending = SG.run([_rec(claims)], {}, _args(), out_dir=None)
    assert pending == ["film_Q3_X_s_010_0"]                # --promote must wait
    assert len(gated) == 1 and gated[0]["retired"]          # but the record is written
    assert gated[0]["script_gate"]["salvage"] == "pending"

    # a candidate the type rule excludes is reported, not called
    gate1["revised_type"] = "N3"
    gates, gated, pending = SG.run([_rec(claims)], {}, _args(), out_dir=None)
    assert pending == [] and gated[0]["script_gate"]["salvage"] == "type_changed:N3"


def test_salvage_call_has_its_own_cache_namespace(monkeypatch):
    seen = []
    payload = SG.DraftGateOut(verdicts=[], answers_question="yes", revised_gold="g",
                              revised_question="", revised_type="", revision_note="")
    monkeypatch.setattr(SG, "build_prompt", lambda r, d, *a: ("user", "dig", ["s_010"]))
    monkeypatch.setattr(SG, "_call", lambda s, u, schema, key, *a: (seen.append(key), payload)[1])
    cand, _ = SG.salvage_record(*_no_core())
    SG.gate_question(cand, None)
    draft = SG.drafts_as_claims([_draft()])[0]
    SG.gate_question(draft, None)
    assert seen[0].startswith("[qagen-claims-salvage]:")
    assert seen[1].startswith("[qagen-claims-draftgate]:")
    assert batch_mod._schema_for(seen[0]) is SG.DraftGateOut


def test_holder_named_only_in_the_anchor_does_not_keep_the_holder():
    # The record's holder is Rhodes and the original asked about him. A
    # replacement that keeps his name in the anchor clause but asks about Josie
    # has moved to another character; one that says "he" in the body has not.
    core = [{"claim": "Josie panics after hearing that violence is expected."}]
    orig = "In Rhodes's RV, when does he revise his view of Josie's composure?"
    assert "holder_changed" in SG.revision_lints(
        "At Rhodes's trailer and RV, how does Josie's reaction change?",
        core, "RHODES", "Q2", orig)
    assert "holder_changed" not in SG.revision_lints(
        "At Rhodes's trailer, what does he make of Josie's reaction?",
        core, "RHODES", "Q2", orig)
    assert "holder_changed" not in SG.revision_lints(
        "At the trailer, what does Rhodes make of Josie's reaction?",
        core, "RHODES", "Q2", orig)
    # the body test only applies when the opening clause is an anchor
    assert "holder_changed" not in SG.revision_lints(
        "What does Rhodes make of Josie, and when?", core, "RHODES", "Q2", orig)


def test_selftest_covers_untouched_records_that_were_never_gold_gated(monkeypatch):
    # An all-supported gate changes nothing, so the old rule skipped the gold
    # gate; a record that never had one (no gold_verdicts) must still get it.
    claims = [_claim(1), _claim(2)]
    gate1 = _gate({"c1": ("supported",), "c2": ("supported",)})
    monkeypatch.setattr(SG, "gate_question", _fake_gate_question(gate1, None))
    called = []
    monkeypatch.setattr(SG, "_selftest", lambda rec, args: (called.append(rec["example_id"]),
                                                           {"gold_verdicts": {"c1": "asserted"}})[1])
    rec = _rec(claims); rec.pop("gold_verdicts")
    _, gated, _ = SG.run([rec], {}, _args(salvage=False, selftest=True), out_dir=None)
    assert called == ["film_Q3_X_s_010_0"] and gated[0]["gold_verdicts"]
    # ...and a record that already carries one is left alone
    called.clear()
    _, gated, _ = SG.run([_rec(claims)], {}, _args(salvage=False, selftest=True), out_dir=None)
    assert called == [] and gated[0]["gold_verdicts"] == {"c1": "asserted"}


def test_apply_salvage_rereads_the_lints_with_the_assigned_roles():
    # As a set the survivors pass the lints (the leak sits in c3, which is not
    # first); once the second call makes c3 the only CORE claim, the
    # answer-leak lint is read against it and must fire.
    gated, gate = _no_core()
    gated["claims"][2]["claim"] = "Bo takes the situation to be a trap at the mill window."
    gate["revised_question"] = "At the mill window, what does Bo take the situation to be?"
    cand, why = SG.salvage_record(gated, gate)
    assert cand is not None, why
    g = _gate2({"c2": "context", "c3": "core"})
    g["verdicts"]["c3"]["final"] = gated["claims"][2]["claim"]   # the wording survives
    out = SG.apply_salvage(cand, g)
    assert out["retired"] and out["script_gate"]["reason"] == "not_answerable"
    assert "answer_in_question" in out["script_gate"]["revision"]["lints"]
    assert out["salvaged"] is False
    # ...and with the innocuous claim as core it stays recovered
    out = SG.apply_salvage(cand, _gate2({"c2": "core", "c3": "context"}))
    assert not out["retired"] and out["salvaged"]
