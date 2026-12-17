"""``find_clips``: the contract, all three realizations, and their conformance.

No film on disk, no model, no GPU: scenes and captions are literals, embeddings
are hand-built vectors, and the query encoder is a dict lookup.
"""

from dataclasses import dataclass

import pytest

from lfvqa.experiments.tools import find_clips as fc
from lfvqa.experiments.tools.spec import Evidence, Range


@dataclass
class Cap:
    t_start: float
    t_end: float
    text: str


class FakeSearch:
    """A `search(query, candidates)` returning canned (idx, score) pairs,
    filtered to the candidate pool like the real BM25."""

    def __init__(self, ranked):
        self.ranked = ranked

    def __call__(self, query, candidates=None):
        pool = None if candidates is None else set(candidates)
        return [(i, s) for i, s in self.ranked if pool is None or i in pool]


class FakeClips:
    """Duck-typed ClipIndex over unit vectors."""

    def __init__(self, rows):
        # rows: (t_start, t_end, vector)
        self.t_start = [r[0] for r in rows]
        self.t_end = [r[1] for r in rows]
        self.vectors = [r[2] for r in rows]

    def __len__(self):
        return len(self.t_start)


class Vec(list):
    def __matmul__(self, other):
        return sum(a * b for a, b in zip(self, other))


def args(query="the fight", k=5, in_range=None):
    return fc.FindClipsArgs(query=query, k=k, in_range=in_range)


def scenes(n, span=60.0):
    return [{"t_start": i * span, "t_end": (i + 1) * span,
             "summary": f"scene {i}"} for i in range(n)]


def caps10(n):
    return [Cap(i * 10.0, (i + 1) * 10.0, f"caption {i}") for i in range(n)]


# --- contract ----------------------------------------------------------------

def test_query_validator_rejects_empty_and_sentences():
    with pytest.raises(ValueError, match="empty"):
        fc.SPEC.validate(args(query="  "))
    with pytest.raises(ValueError, match="distinctive phrase"):
        fc.SPEC.validate(args(query="a very long sentence that nobody would type "
                                    "as a retrieval query at all"))
    fc.SPEC.validate(args(query="haint"))          # fine


def test_k_is_clamped_not_errored():
    obs = fc.from_scenes(FakeSearch([(i, 10.0 - i) for i in range(20)]),
                         scenes(20), 1200.0, args(k=50))
    assert len(obs["results"]) == fc.MAX_HITS


def test_multiple_in_range_windows_are_an_instructive_error():
    two = [Range(t_start=0, t_end=100), Range(t_start=500, t_end=600)]
    with pytest.raises(ValueError, match="call once per range"):
        fc.from_scenes(FakeSearch([]), scenes(3), 180.0, args(in_range=two))


def test_spec_declares_read_evidence_with_a_waiver():
    # Gold ranks by screenplay summaries (read-class); the waiver records that
    # only timestamps and scores ever reach the observation.
    assert fc.SPEC.reads(Evidence.read) and fc.SPEC.waiver


# --- normalization: one score semantics everywhere ---------------------------

def test_scores_are_normalized_to_the_best_hit():
    obs = fc.from_scenes(FakeSearch([(0, 8.0), (1, 4.0), (2, 2.0)]),
                         scenes(3), 180.0, args())
    scores = [r["score"] for r in obs["results"]]
    assert scores[0] == 1.0 and scores == sorted(scores, reverse=True)
    assert scores[1] == 0.5


def test_negative_cosines_still_rank_and_land_in_unit_interval():
    q = Vec([1.0, 0.0])
    rows = [(0.0, 10.0, Vec([1.0, 0.0])),      # cos 1.0
            (30.0, 40.0, Vec([0.0, 1.0])),     # cos 0.0
            (60.0, 70.0, Vec([-1.0, 0.0]))]    # cos -1.0
    obs = fc.from_embeddings(lambda text: q, FakeClips(rows), args(k=3), 100.0)
    scores = [r["score"] for r in obs["results"]]
    assert scores[0] == 1.0
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert obs["results"][0]["t_start"] == 0.0


# --- gold: scene spans, honest resolution ------------------------------------

def test_gold_hits_return_their_scene_span_unclamped():
    sc = [{"t_start": 100.0, "t_end": 250.0, "summary": "the fight"}]  # 150s scene
    obs = fc.from_scenes(FakeSearch([(0, 3.0)]), sc, 300.0, args())
    r = obs["results"][0]
    assert (r["t_start"], r["t_end"]) == (100.0, 250.0)   # scene-wide, not 90s


def test_gold_in_range_restricts_the_candidate_scenes():
    search = FakeSearch([(0, 9.0), (5, 5.0)])
    obs = fc.from_scenes(search, scenes(10), 600.0,
                         args(in_range=[Range(t_start=290, t_end=400)]))
    # only scene 5 (300-360) overlaps the window; scene 0's better score is out.
    assert len(obs["results"]) == 1
    assert obs["results"][0]["t_start"] == 300.0


def test_gold_no_match_is_empty_not_an_error():
    assert fc.from_scenes(FakeSearch([]), scenes(3), 180.0, args())["results"] == []


# --- fast: caption windows merge -----------------------------------------------

def test_adjacent_caption_hits_merge_into_one_span():
    # a 40s moment matches 4 consecutive 10s windows; unmerged it would spend
    # four of the agent's k slots on one moment (measured at 41% of calls).
    search = FakeSearch([(3, 9.0), (4, 8.0), (5, 7.0), (6, 6.0)])
    obs = fc.from_captions(search, caps10(20), 200.0, args())
    assert len(obs["results"]) == 1
    r = obs["results"][0]
    assert (r["t_start"], r["t_end"]) == (30.0, 70.0) and r["score"] == 1.0


def test_merged_spans_never_exceed_the_vqa_cap():
    search = FakeSearch([(i, 20.0 - i) for i in range(12)])   # 120s of adjacency
    obs = fc.from_captions(search, caps10(20), 200.0, args(k=3))
    for r in obs["results"]:
        assert r["t_end"] - r["t_start"] <= fc.MAX_CLIP_S


def test_fast_in_range_narrows_through_candidates_not_after():
    search = FakeSearch([(i, 10.0 - i) for i in range(20)])
    obs = fc.from_captions(search, caps10(20), 200.0,
                           args(k=3, in_range=[Range(t_start=100, t_end=150)]))
    for r in obs["results"]:
        assert r["t_start"] >= 100.0 and r["t_end"] <= 150.0


# --- regular: embeddings -----------------------------------------------------

def test_embedding_hits_merge_like_caption_hits():
    q = Vec([1.0, 0.0])
    near = Vec([0.9, 0.1])
    rows = [(0.0, 10.0, near), (10.0, 20.0, near), (50.0, 60.0, Vec([0.5, 0.5]))]
    obs = fc.from_embeddings(lambda text: q, FakeClips(rows), args(k=5), 100.0)
    assert len(obs["results"]) == 2
    assert (obs["results"][0]["t_start"], obs["results"][0]["t_end"]) == (0.0, 20.0)


def test_embedding_in_range_filters_windows():
    q = Vec([1.0])
    rows = [(0.0, 10.0, Vec([1.0])), (500.0, 510.0, Vec([0.9]))]
    obs = fc.from_embeddings(lambda text: q, FakeClips(rows),
                             args(in_range=[Range(t_start=490, t_end=520)]), 600.0)
    assert len(obs["results"]) == 1 and obs["results"][0]["t_start"] == 500.0


# --- conformance: same envelope, whatever the source -------------------------

@pytest.mark.parametrize("window", [None, (0.0, 300.0)])
def test_all_realizations_return_the_same_shape(window):
    rng = [Range(t_start=window[0], t_end=window[1])] if window else None
    a = args(in_range=rng, k=4)
    gold = fc.from_scenes(FakeSearch([(0, 5.0), (2, 3.0)]), scenes(10), 600.0, a)
    fast = fc.from_captions(FakeSearch([(1, 5.0), (8, 3.0)]), caps10(30), 300.0, a)
    q = Vec([1.0])
    reg = fc.from_embeddings(lambda t: q,
                             FakeClips([(0.0, 10.0, Vec([0.8])),
                                        (200.0, 210.0, Vec([0.6]))]), a, 300.0)
    for obs in (gold, fast, reg):
        assert obs.keys() == {"results"}
        assert len(obs["results"]) <= 4
        for r in obs["results"]:
            assert r.keys() == {"t_start", "t_end", "score"}
            assert 0.0 <= r["score"] <= 1.0
            assert r["t_end"] > r["t_start"]


# --- gold: direction lines bracketed by dialogue -----------------------------

def _scene(n, lo, hi):
    return {"scene_number": n, "t_start": lo, "t_end": hi}


def _cue(t, text):
    return {"t": t, "t_end": t + 2.0, "text": text, "norm": text.lower()}


def test_direction_lines_are_bracketed_by_the_matched_dialogue_around_them():
    scenes = [_scene(1, 100.0, 200.0)]
    events = {1: [{"type": "direction", "text": "Paul walks in and sits."},
                  {"type": "dialogue", "text": "Rémy Martin. Louis XIII."},
                  {"type": "direction", "text": "Woodrup pours two glasses."},
                  {"type": "dialogue", "text": "Christmas gift from the Board of Trustees."},
                  {"type": "direction", "text": "Paul sniffs the cognac."}]}
    cues = [_cue(110.0, "Rémy Martin. Louis XIII."), _cue(130.0, "Christmas gift from the board of trustees"),
            _cue(300.0, "a line from the next scene")]
    docs = fc.direction_docs(scenes, lambda sc: events[sc["scene_number"]], cues)
    assert [(d["t_start"], d["t_end"]) for d in docs] == [(100.0, 110.0), (112.0, 130.0), (132.0, 200.0)]
    assert docs[1]["text"] == "Woodrup pours two glasses." and docs[1]["scene"] == 1
    # a heading is a document over the whole scene
    scenes[0]["heading"] = "INT. BOWLING ALLEY - NIGHT"
    docs = fc.direction_docs(scenes, lambda sc: events[sc["scene_number"]], cues)
    assert docs[0] == {"t_start": 100.0, "t_end": 200.0, "text": "INT. BOWLING ALLEY - NIGHT", "scene": 1}
    assert len(docs) == 4


def test_a_scene_without_matched_dialogue_falls_back_to_its_span_and_narrow_gaps_widen():
    scenes = [_scene(2, 500.0, 560.0)]
    events = {2: [{"type": "direction", "text": "Snow falls on the quad."},
                  {"type": "dialogue", "text": "Hello."},
                  {"type": "direction", "text": "He nods."},
                  {"type": "dialogue", "text": "Goodbye."}]}
    docs = fc.direction_docs(scenes, lambda sc: events[2], [])       # nothing aligned
    assert [(d["t_start"], d["t_end"]) for d in docs] == [(500.0, 560.0), (500.0, 560.0)]
    cues = [_cue(520.0, "Hello."), _cue(522.5, "Goodbye.")]           # 0.5 s between them
    docs = fc.direction_docs(scenes, lambda sc: events[2], cues)
    a, b = docs[1]["t_start"], docs[1]["t_end"]
    assert b - a >= fc.MIN_BRACKET_S - 1e-6 and 520.0 <= a < b <= 526.0


def test_gold_hits_are_the_bracketed_spans_merged_within_a_scene():
    docs = [{"t_start": 100.0, "t_end": 110.0, "text": "a snow globe on the desk", "scene": 1},
            {"t_start": 110.0, "t_end": 118.0, "text": "he shakes the snow globe", "scene": 1},
            {"t_start": 400.0, "t_end": 430.0, "text": "a globe of the world", "scene": 7}]
    search = FakeSearch([(0, 3.0), (1, 2.5), (2, 1.0)])
    obs = fc.from_directions(search, docs, 7000.0, fc.FindClipsArgs(query="snow globe", k=5))
    assert obs["results"][0] == {"t_start": 100.0, "t_end": 118.0, "score": 1.0}   # two lines, one span
    assert obs["results"][1]["t_start"] == 400.0 and len(obs["results"]) == 2
    obs = fc.from_directions(search, docs, 7000.0,
                             fc.FindClipsArgs(query="snow globe", k=5, in_range=[{"t_start": 300.0, "t_end": 500.0}]))
    assert [r["t_start"] for r in obs["results"]] == [400.0]
