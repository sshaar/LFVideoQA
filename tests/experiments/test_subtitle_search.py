"""``subtitle_search``: the contract, all three realizations, gold cue-snapping.

Cues, grid windows and script lines are literals; search is canned. No film on
disk, no model.
"""

import pytest

from lfvqa.experiments.tools import subtitle_search as ss
from lfvqa.experiments.tools.spec import Evidence, Range


class FakeSearch:
    def __init__(self, ranked):
        self.ranked = ranked

    def __call__(self, query, candidates=None):
        pool = None if candidates is None else set(candidates)
        return [(i, s) for i, s in self.ranked if pool is None or i in pool]


def args(query="the mine", in_range=None):
    return ss.SubtitleSearchArgs(query=query, in_range=in_range)


def cues(n, span=5.0):
    return [{"t": i * span, "t_end": (i + 1) * span - 0.5, "text": f"line {i}"}
            for i in range(n)]


# --- contract ----------------------------------------------------------------

def test_query_validator():
    with pytest.raises(ValueError, match="empty"):
        ss.SPEC.validate(args(query=" "))
    with pytest.raises(ValueError, match="distinctive phrase"):
        ss.SPEC.validate(args(query="one two three four five six seven eight "
                                    "nine ten eleven"))
    ss.SPEC.validate(args())


def test_dialogue_is_heard_class_with_no_waiver_needed():
    assert ss.SPEC.reads(Evidence.heard)
    assert not ss.SPEC.reads(Evidence.read) and not ss.SPEC.waiver


def test_hits_are_time_ordered_not_rank_ordered():
    search = FakeSearch([(7, 9.0), (2, 5.0), (4, 4.0)])
    obs = ss.from_cues(search, cues(10), 60.0, args())
    ts = [h["t"] for h in obs["hits"]]
    assert ts == sorted(ts) and len(ts) == 3


def test_no_speaker_field_in_any_hit():
    obs = ss.from_cues(FakeSearch([(0, 1.0)]), cues(3), 20.0, args())
    assert set(obs["hits"][0].keys()) == {"t", "t_end", "utterance"}


# --- regular: cue index ------------------------------------------------------

def test_in_range_restricts_candidates():
    search = FakeSearch([(0, 9.0), (8, 5.0)])
    obs = ss.from_cues(search, cues(10), 60.0,
                       args(in_range=[Range(t_start=38, t_end=50)]))
    assert len(obs["hits"]) == 1 and obs["hits"][0]["t"] == 40.0


def test_multi_range_is_the_shared_instructive_error():
    two = [Range(t_start=0, t_end=10), Range(t_start=30, t_end=40)]
    with pytest.raises(ValueError, match="call once per range"):
        ss.from_cues(FakeSearch([]), cues(5), 60.0, args(in_range=two))


def test_hits_cap_at_max():
    search = FakeSearch([(i, 20.0 - i) for i in range(15)])
    obs = ss.from_cues(search, cues(20), 120.0, args())
    assert len(obs["hits"]) == ss.MAX_HITS


# --- fast: 10s grid ----------------------------------------------------------

def test_grid_hits_are_window_spans_with_window_dialogue():
    windows = [{"t_start": 0.0, "t_end": 10.0, "text": "hello there general"},
               {"t_start": 730.0, "t_end": 740.0, "text": "the mine is flooded"}]
    obs = ss.from_grid(FakeSearch([(1, 3.0)]), windows, 800.0, args())
    h = obs["hits"][0]
    assert (h["t"], h["t_end"]) == (730.0, 740.0)
    assert h["utterance"] == "the mine is flooded"


def test_grid_utterances_are_clipped_not_unbounded():
    windows = [{"t_start": 0.0, "t_end": 10.0, "text": "word " * 200}]
    obs = ss.from_grid(FakeSearch([(0, 1.0)]), windows, 20.0, args())
    assert len(obs["hits"][0]["utterance"]) <= ss.MAX_UTTERANCE_CHARS + 1


# --- gold: script dialogue + cue snapping ------------------------------------

SCENE = (100.0, 220.0)


def lines_one(text):
    return [{"text": text, "t_start": SCENE[0], "t_end": SCENE[1]}]


def scene_cues(rows):
    def cues_in(t0, t1):
        return [c for c in rows if c["t"] < t1 and c["t_end"] > t0]
    return cues_in


def test_gold_returns_the_scripts_wording_at_the_matching_cues_time():
    line = "There are legends of people born with the gift of making music"
    rows = [{"t": 130.0, "t_end": 134.0, "text": "There are legends of people"},
            {"t": 134.2, "t_end": 138.0, "text": "born with the gift of making music"},
            {"t": 180.0, "t_end": 183.0, "text": "something else entirely here"}]
    obs = ss.from_script(FakeSearch([(0, 4.0)]), lines_one(line),
                         scene_cues(rows), 400.0, args())
    h = obs["hits"][0]
    assert h["utterance"] == line                       # script wording
    assert (h["t"], h["t_end"]) == (130.0, 138.0)       # snapped + extended


def test_gold_unmatched_line_keeps_its_scene_span():
    rows = [{"t": 130.0, "t_end": 134.0, "text": "completely unrelated words"}]
    obs = ss.from_script(FakeSearch([(0, 4.0)]),
                         lines_one("a paraphrased moment nothing echoes"),
                         scene_cues(rows), 400.0, args())
    h = obs["hits"][0]
    assert (h["t"], h["t_end"]) == SCENE                # honest coarse span


def test_gold_in_range_filters_by_scene_span():
    lines = [{"text": "early line", "t_start": 0.0, "t_end": 50.0},
             {"text": "late line", "t_start": 500.0, "t_end": 560.0}]
    obs = ss.from_script(FakeSearch([(0, 5.0), (1, 4.0)]), lines,
                         scene_cues([]), 600.0,
                         args(in_range=[Range(t_start=480, t_end=600)]))
    assert len(obs["hits"]) == 1 and obs["hits"][0]["utterance"] == "late line"


def test_snap_threshold_refuses_weak_matches():
    assert ss._snap("nothing shared at all",
                    [{"t": 1.0, "t_end": 2.0, "text": "different words here"}]) is None


def test_snap_does_not_extend_across_a_silence_gap():
    line = "one two three four five six"
    rows = [{"t": 10.0, "t_end": 12.0, "text": "one two three"},
            # 8s of silence: the next cue matches lexically but is another moment
            {"t": 20.0, "t_end": 22.0, "text": "four five six"}]
    span = ss._snap(line, rows)
    assert span is not None
    lo, hi = span
    assert hi - lo <= 3.0                               # did not bridge the gap


# --- conformance -------------------------------------------------------------

def test_all_realizations_return_the_same_shape():
    a = args()
    reg = ss.from_cues(FakeSearch([(0, 1.0)]), cues(3), 20.0, a)
    fast = ss.from_grid(FakeSearch([(0, 1.0)]),
                        [{"t_start": 0.0, "t_end": 10.0, "text": "x"}], 20.0, a)
    gold = ss.from_script(FakeSearch([(0, 1.0)]), lines_one("x"),
                          scene_cues([]), 400.0, a)
    for obs in (reg, fast, gold):
        assert obs.keys() == {"span", "hits"}
        assert obs["span"]["t_end"] >= obs["span"]["t_start"]
        for h in obs["hits"]:
            assert h.keys() == {"t", "t_end", "utterance"}
            assert h["t_end"] > h["t"]


# --- the window searched is always reported ----------------------------------

def test_an_empty_windowed_result_names_the_window_it_searched():
    # "never said" vs "not said here": the span is the whole observation.
    obs = ss.from_cues(FakeSearch([]), cues(3), 20.0,
                       args(in_range=[Range(t_start=100, t_end=900)]))
    assert obs == {"span": {"t_start": 100.0, "t_end": 100.0}, "hits": []}  # past the film
    obs = ss.from_cues(FakeSearch([]), cues(3), 2000.0,
                       args(in_range=[Range(t_start=100, t_end=900)]))
    assert obs == {"span": {"t_start": 100.0, "t_end": 900.0}, "hits": []}


def test_whole_film_search_reports_the_films_bounds():
    obs = ss.from_grid(FakeSearch([]), [], 5400.0, args())
    assert obs["span"] == {"t_start": 0.0, "t_end": 5400.0}


# --- attribution: gold has it, the other tiers cannot -------------------------

def test_gold_hits_carry_the_scripts_speaker():
    lines = [{"text": "x", "t_start": SCENE[0], "t_end": SCENE[1], "speaker": "SMOKE"},
             {"text": "y", "t_start": SCENE[0], "t_end": SCENE[1], "speaker": ""}]
    obs = ss.from_script(FakeSearch([(0, 2.0), (1, 1.0)]), lines, scene_cues([]), 400.0, args())
    by_text = {h["utterance"]: h for h in obs["hits"]}
    assert by_text["x"]["speaker"] == "SMOKE"
    assert "speaker" not in by_text["y"]                 # unknown -> absent, not null


def test_regular_never_reads_a_speaker_even_if_the_cue_row_has_one():
    rows = [{"t": 0.0, "t_end": 4.0, "text": "line", "speaker": "ANNIE"}]
    obs = ss.from_cues(FakeSearch([(0, 1.0)]), rows, 20.0, args())
    assert obs["hits"][0].keys() == {"t", "t_end", "utterance"}
