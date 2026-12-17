"""``transcribe`` (restored 2026-09-09): a dialogue window, {span, dialogue}, one
realization at every tier."""

import pytest

from lfvqa.experiments.tools import transcribe as tr
from lfvqa.experiments.tools.spec import Evidence


def args(t0=100.0, t1=160.0):
    return tr.TranscribeArgs(t_start=t0, t_end=t1)


CUES = [{"t": 106.0, "t_end": 107.5, "text": "That ain't no man.", "speaker": "ANNIE"},
        {"t": 102.0, "t_end": 104.0, "text": "Took you  long\nenough.", "speaker": "SMOKE"},
        {"t": 150.0, "t_end": 151.0, "text": "   "},
        {"t": 300.0, "t_end": 302.0, "text": "later line"}]


def cues_in(t0, t1):
    return [c for c in CUES if c["t"] < t1 and c["t_end"] > t0]


# --- contract ----------------------------------------------------------------

def test_span_cap_is_three_hundred_seconds_with_an_instructive_error():
    # The <=10s "moment" contract of 2026-08-31 drew 10,336 refusals in one
    # sweep (median ask 22s, p90 83s). The window is back.
    with pytest.raises(ValueError, match="narrow the window"):
        tr.SPEC.validate(args(0.0, 301.0))
    tr.SPEC.validate(args(0.0, 300.0))             # at the cap is fine
    tr.SPEC.validate(args(0.0, 83.0))              # the p90 ask of the gold sweep


def test_reversed_span_is_rejected():
    with pytest.raises(ValueError, match="greater than"):
        args(50.0, 40.0)


def test_spec_is_heard_only_no_waiver_needed():
    assert tr.SPEC.evidence == frozenset({Evidence.heard})
    assert tr.SPEC.list_caps == {"dialogue": tr.MAX_LINES}
    assert tr.SPEC.max_obs_bytes == tr.MAX_OBS_BYTES


def test_description_teaches_the_window_and_the_paging_rule():
    assert "300s" in tr.DESCRIPTION and "120s" in tr.DESCRIPTION
    assert "next_t" in tr.DESCRIPTION and "character_presence" in tr.DESCRIPTION


# --- the realization ---------------------------------------------------------

def test_returns_the_windows_cues_in_time_order_unattributed():
    obs = tr.from_cues(cues_in, 7000.0, args())
    assert obs["span"] == {"t_start": 100.0, "t_end": 160.0}
    assert [d["t"] for d in obs["dialogue"]] == [102.0, 106.0]
    assert obs["dialogue"][0] == {"t": 102.0, "utterance": "Took you long enough."}
    assert "speaker" not in obs["dialogue"][0]
    assert "ANNIE" not in str(obs)


def test_blank_cues_are_dropped_not_rendered():
    obs = tr.from_cues(cues_in, 7000.0, args(140.0, 160.0))
    assert obs["dialogue"] == []


def test_span_is_clamped_to_the_film():
    obs = tr.from_cues(cues_in, 120.0, args(100.0, 400.0))
    assert obs["span"] == {"t_start": 100.0, "t_end": 120.0}
    assert [d["t"] for d in obs["dialogue"]] == [102.0, 106.0]


def test_unknown_runtime_keeps_the_asked_window():
    obs = tr.from_cues(cues_in, 0.0, args(290.0, 310.0))
    assert obs["span"] == {"t_start": 290.0, "t_end": 310.0}
    assert [d["t"] for d in obs["dialogue"]] == [300.0]


def test_the_tool_caps_itself_and_the_span_is_what_it_shows():
    # 80 complete, unattributed lines 1 s apart: nothing merges. The tool keeps
    # MAX_LINES, ends the span at the first dropped line and says where to
    # continue — until 2026-09-10 the caps layer trimmed the list and the span
    # still claimed the whole window.
    many = [{"t": float(i), "t_end": i + 0.5, "text": f"line {i}."} for i in range(80)]
    obs = tr.from_cues(lambda a, b: many, 7000.0, args(0.0, 80.0))
    assert len(obs["dialogue"]) == tr.MAX_LINES
    assert obs["next_t"] == float(tr.MAX_LINES)
    assert obs["span"] == {"t_start": 0.0, "t_end": float(tr.MAX_LINES)}
    # and a window that fits carries no next_t at all
    obs = tr.from_cues(lambda a, b: many[:5], 7000.0, args(0.0, 80.0))
    assert obs.keys() == {"span", "dialogue"} and obs["span"]["t_end"] == 80.0


def test_the_byte_budget_caps_before_the_line_cap():
    long = [{"t": float(i), "t_end": i + 0.5, "text": "x" * 400 + "."} for i in range(40)]
    obs = tr.from_cues(lambda a, b: long, 7000.0, args(0.0, 40.0))
    assert 0 < len(obs["dialogue"]) < tr.MAX_LINES and "next_t" in obs
    assert len(str(obs)) < tr.MAX_OBS_BYTES + 200


# --- cues become lines (2026-09-10) -------------------------------------------

def test_same_speaker_fragments_merge_into_one_line():
    rows = [{"t": 95.8, "t_end": 97.0, "text": "I think", "speaker": "GUY"},
            {"t": 97.3, "t_end": 99.9, "text": "the white guy and the Asian girl are a couple,", "speaker": "GUY"},
            {"t": 100.1, "t_end": 103.0, "text": "and the Asian guy is her brother.", "speaker": "GUY"},
            {"t": 103.6, "t_end": 105.0, "text": "Or the Asian girl", "speaker": "GIRL"}]
    obs = tr.from_cues(lambda a, b: rows, 7000.0, args(90.0, 110.0), attributed=True)
    assert [d["speaker"] for d in obs["dialogue"]] == ["GUY", "GIRL"]
    assert obs["dialogue"][0] == {"t": 95.8, "speaker": "GUY", "utterance":
        "I think the white guy and the Asian girl are a couple, and the Asian guy is her brother."}


def test_same_speaker_does_not_merge_across_a_long_finished_pause():
    rows = [{"t": 10.0, "t_end": 11.0, "text": "Fine.", "speaker": "A"},
            {"t": 15.0, "t_end": 16.0, "text": "Let's go.", "speaker": "A"}]
    obs = tr.from_cues(lambda a, b: rows, 7000.0, args(0.0, 20.0), attributed=True)
    assert len(obs["dialogue"]) == 2
    # ...but an unfinished line reaches across it
    rows[0]["text"] = "Fine, but"
    obs = tr.from_cues(lambda a, b: rows, 7000.0, args(0.0, 20.0), attributed=True)
    assert [d["utterance"] for d in obs["dialogue"]] == ["Fine, but Let's go."]


def test_unattributed_lines_merge_only_when_unfinished():
    rows = [{"t": 10.0, "t_end": 11.0, "text": "Who's there?"},
            {"t": 11.5, "t_end": 12.0, "text": "Me."},
            {"t": 12.5, "t_end": 13.0, "text": "I was going to"},
            {"t": 13.5, "t_end": 14.0, "text": "call you."}]
    obs = tr.from_cues(lambda a, b: rows, 7000.0, args(0.0, 20.0))
    assert [d["utterance"] for d in obs["dialogue"]] == ["Who's there?", "Me.", "I was going to call you."]


def test_a_labeled_line_never_merges_with_an_unlabeled_one():
    rows = [{"t": 10.0, "t_end": 11.0, "text": "I was going to", "speaker": "A"},
            {"t": 11.2, "t_end": 12.0, "text": "call you.", "speaker": ""}]
    obs = tr.from_cues(lambda a, b: rows, 7000.0, args(0.0, 20.0), attributed=True)
    assert len(obs["dialogue"]) == 2


def test_a_two_speaker_cue_is_split_and_carries_no_label():
    rows = [{"t": 10.0, "t_end": 11.0, "text": "- Bye. - Bye.", "speaker": "A"},
            {"t": 20.0, "t_end": 21.0, "text": "A well-known man.", "speaker": "B"}]
    obs = tr.from_cues(lambda a, b: rows, 7000.0, args(0.0, 30.0), attributed=True)
    assert [(d["t"], d["utterance"], d.get("speaker")) for d in obs["dialogue"]] == [
        (10.0, "Bye.", None), (10.0, "Bye.", None), (20.0, "A well-known man.", "B")]
    assert tr.split_cue("- I'll send you an email. - Hmm.") == ["I'll send you an email.", "Hmm."]
    assert tr.split_cue("a lone - dash") == ["a lone - dash"]


# --- attribution: the oracle arm has gold ------------------------------------

def test_gold_binding_attaches_the_alignments_speaker_where_known():
    obs = tr.from_cues(cues_in, 7000.0, args(), attributed=True)
    assert [d.get("speaker") for d in obs["dialogue"]] == ["SMOKE", "ANNIE"]
    # a cue the alignment could not attribute has NO speaker key, not null
    rows = [{"t": 1.0, "t_end": 2.0, "text": "who said this", "speaker": ""}]
    obs = tr.from_cues(lambda a, b: rows, 7000.0, args(0.0, 5.0), attributed=True)
    assert obs["dialogue"][0].keys() == {"t", "utterance"}


def test_the_default_binding_never_reads_the_speaker():
    obs = tr.from_cues(cues_in, 7000.0, args())
    assert all("speaker" not in d for d in obs["dialogue"])
