"""``browse_timeline``: the contract, both realizations, and that they agree.

The tests worth having here are the ones the old layout could not express. When a
tool's bucketing lived in each backend, "do the two realizations return the same
shape?" had no place to be asked, and the answer was no for two years: 3/8 segments
at Tier-0 against 6/10/16 at the index for the same call. Now both route through one
assembler, so the question is a test, and it is the one at the bottom of this file.
"""

from dataclasses import dataclass

import pytest

from lfvqa.experiments.schemas import ToolName
from lfvqa.experiments.tools import browse_timeline as bt
from lfvqa.experiments.tools.caps import apply_obs_caps
from lfvqa.experiments.tools.spec import Evidence


@dataclass
class Cap:
    """Stand-in for a caption row: the two bounds and the text."""
    t_start: float
    t_end: float
    text: str


def scenes(n, span=30.0, summary="Something happens here. Then a second sentence."):
    return [{"t_start": i * span, "t_end": (i + 1) * span, "scene_id": f"s_{i:03d}",
             "summary": f"Scene {i}. {summary}"} for i in range(n)]


def captions(n, span=10.0):
    return [Cap(i * span, (i + 1) * span, f"Caption {i}. A second sentence.")
            for i in range(n)]


def lookup(items):
    """The accessor shape both realizations take."""
    def _f(t0, t1):
        return [x for x in items
                if (x["t_end"] if isinstance(x, dict) else x.t_end) > t0
                and (x["t_start"] if isinstance(x, dict) else x.t_start) < t1]
    return _f


def args(t_start=None, t_end=None):
    return bt.BrowseTimelineArgs(t_start=t_start, t_end=t_end)


# --- the contract ------------------------------------------------------------

def test_both_bounds_or_neither():
    with pytest.raises(ValueError, match="both t_start and t_end, or neither"):
        args(t_start=10.0)
    with pytest.raises(ValueError, match="both t_start and t_end, or neither"):
        args(t_end=10.0)
    assert args().whole_film
    assert not args(10.0, 20.0).whole_film


def test_a_zero_width_or_reversed_window_is_rejected_with_the_fix():
    # "omit both" is the actionable part: a model that wanted the whole film and
    # guessed at (0, 0) should be told what to do instead, not just told no.
    with pytest.raises(ValueError, match="omit both"):
        args(50.0, 50.0)
    with pytest.raises(ValueError, match="omit both"):
        args(90.0, 30.0)


def test_the_spec_declares_its_evidence_and_justifies_the_read_class():
    # A gold browse returns screenplay summaries, which narrate intent. That is
    # `read`-class evidence, admitted by decision -- and a spec that reads `read`
    # without a waiver is refused at construction, so this cannot become silent.
    assert bt.SPEC.reads(Evidence.read) and bt.SPEC.waiver
    assert not bt.SPEC.reads(Evidence.heard)


# --- span: what the tool answered about --------------------------------------

def test_whole_film_span_is_the_films_own_bounds():
    obs = bt.from_scenes(lookup(scenes(5)), 150.0, args())
    assert obs["span"] == {"t_start": 0.0, "t_end": 150.0}


def test_a_window_past_the_end_is_narrowed_not_echoed():
    obs = bt.from_scenes(lookup(scenes(3)), 90.0, args(60.0, 9999.0))
    assert obs["span"] == {"t_start": 60.0, "t_end": 90.0}


def test_an_empty_window_still_reports_where_it_looked():
    # An empty result is evidence about where NOT to look, which is only usable if
    # the observation says where that was.
    obs = bt.from_scenes(lookup(scenes(3)), 90.0, args(200.0, 300.0))
    assert obs["segments"] == [] and obs["span"]["t_start"] == 200.0


# --- coarseness is a consequence of window width -----------------------------

def test_few_items_are_returned_one_per_segment_uncondensed():
    obs = bt.from_scenes(lookup(scenes(4)), 120.0, args())
    assert len(obs["segments"]) == 4
    assert obs["segments"][0]["description"].startswith("Scene 0.")


def test_many_items_collapse_to_the_segment_cap():
    obs = bt.from_scenes(lookup(scenes(200)), 6000.0, args())
    assert len(obs["segments"]) == bt.MAX_SEGMENTS


def test_bucketing_is_gapless_and_covers_every_item():
    # A bucketing that dropped the remainder would tell the agent the film ends
    # early -- the one wrong answer coarsening must never produce.
    sc = scenes(101)
    obs = bt.from_scenes(lookup(sc), 3030.0, args())
    segs = obs["segments"]
    assert segs[0]["t_start"] == sc[0]["t_start"]
    assert segs[-1]["t_end"] == sc[-1]["t_end"]
    for a, b in zip(segs, segs[1:]):
        assert a["t_end"] == b["t_start"]


def test_a_grouped_segment_describes_the_group_not_its_first_member():
    obs = bt.from_scenes(lookup(scenes(60)), 1800.0, args())
    first = obs["segments"][0]["description"]
    # five scenes share this segment: their leading sentences, not one full summary.
    assert "Scene 0." in first and "Scene 1." in first


def test_narrowing_the_window_buys_detail():
    # Detail is per unit of film, not per byte: the same stretch that arrived as a
    # string of leading sentences comes back as whole summaries once the window is
    # narrow enough that a segment holds one scene.
    sc = scenes(200)
    wide = bt.from_scenes(lookup(sc), 6000.0, args())
    narrow = bt.from_scenes(lookup(sc), 6000.0, args(0.0, 120.0))
    assert len(narrow["segments"]) == 4                      # one per scene
    assert "Then a second sentence." in narrow["segments"][0]["description"]
    assert "Then a second sentence." not in wide["segments"][0]["description"]
    assert bt._description_budget(4) > bt._description_budget(bt.MAX_SEGMENTS)


# --- byte budget -------------------------------------------------------------

@pytest.mark.parametrize("body", [
    "Something happens here. Then a second sentence.",
    # A budget counted in characters against a cap counted in bytes: one curly
    # apostrophe is 1 char and 6 JSON bytes. Real scene summaries are full of them,
    # and this is what pushed a 12-segment browse of bugonia-2025 over the cap and
    # cost it a segment.
    "Teddy\u2019s porch \u2014 he says \"it\u2019s the bees\". Then a second sentence.",
    "\u4f60\u597d\u4e16\u754c\u3002 " * 12,
])
def test_the_observation_fits_its_own_budget_without_the_caps_layer_popping(body):
    # If assembly overruns, the caps layer trims by POPPING segments -- coverage
    # lost to detail, the exact trade this tool must never make.
    obs = bt.from_scenes(lookup(scenes(200, summary=body)), 6000.0, args())
    capped, truncated = apply_obs_caps(ToolName.browse_timeline, obs)
    assert not truncated
    assert len(capped["segments"]) == len(obs["segments"]) == bt.MAX_SEGMENTS


def test_a_single_long_summary_is_clipped_not_dropped():
    long = [{"t_start": 0.0, "t_end": 60.0, "summary": "word " * 4000}]
    obs = bt.from_scenes(lookup(long), 60.0, args())
    d = obs["segments"][0]["description"]
    assert d.endswith("…") and len(d) < bt.MAX_OBS_BYTES


def test_descriptions_never_shrink_below_the_readable_floor():
    obs = bt.from_scenes(lookup(scenes(200)), 6000.0, args())
    assert all(len(s["description"]) >= 40 for s in obs["segments"])


# --- realization: captions (fast) --------------------------------------------

def test_fast_is_the_caption_map_with_no_model_in_the_loop():
    # Restored 2026-09-09: fast was an alias for the VLM realization, which put
    # the "precomputed" tier on a multimodal server and in the path of the video
    # transport bug. A caption bucket map needs neither.
    obs = bt.from_captions(lookup(captions(720)), 7200.0, args())
    assert obs["span"] == {"t_start": 0.0, "t_end": 7200.0}
    assert len(obs["segments"]) == bt.MAX_SEGMENTS
    assert obs["segments"][0]["t_start"] == 0.0
    assert obs["segments"][-1]["t_end"] == 7200.0


def test_fast_whole_film_buckets_sample_across_the_bucket_not_its_opening():
    # 60 captions per bucket: leading sentences spread over the ten minutes,
    # not the first three captions with the rest clipped.
    obs = bt.from_captions(lookup(captions(720)), 7200.0, args())
    first = obs["segments"][0]["description"]
    assert "Caption 0." in first and "Caption 59." in first


def test_fast_strips_the_captioners_preamble():
    caps = [Cap(0.0, 10.0, "The video shows a man walking in."),
            Cap(10.0, 20.0, "The clip depicts a woman leaving.")]
    obs = bt.from_captions(lookup(caps), 20.0, args())
    descs = [s["description"] for s in obs["segments"]]
    assert descs == ["a man walking in.", "a woman leaving."]


def test_fast_narrow_window_is_one_caption_per_segment():
    obs = bt.from_captions(lookup(captions(720)), 7200.0, args(100.0, 150.0))
    assert [s["t_start"] for s in obs["segments"]] == [100.0, 110.0, 120.0, 130.0, 140.0]


# --- realization: video (regular) --------------------------------------------

def fake_ask(reply):
    """An `ask` that records what it was asked and returns a canned reply."""
    calls = []

    def _ask(t_start, t_end, system, user, *, max_frames, **kw):
        calls.append({"t_start": t_start, "t_end": t_end, "user": user,
                      "max_frames": max_frames, **kw})
        return reply

    _ask.calls = calls
    return _ask


def test_video_segments_map_frames_to_film_seconds():
    # The model reports frame indices; the mapping to the film's clock is ours,
    # linear over the span — the model is never asked to do clock arithmetic.
    n = bt.MAX_FRAMES
    ask = fake_ask('{"parts": ['
                   '{"first_frame": 1, "last_frame": %d, "description": "first half"},'
                   '{"first_frame": %d, "last_frame": %d, "description": "second half"}]}'
                   % (n // 2, n // 2 + 1, n))
    obs = bt.from_video(ask, 6400.0, args(0.0, 6400.0))
    assert ask.calls[0]["max_frames"] == n
    assert len(obs["segments"]) == 2
    assert obs["segments"][0]["t_start"] == 0.0
    # frame n/2's bucket ends at exactly half the span
    assert obs["segments"][0]["t_end"] == pytest.approx(3200.0)
    assert obs["segments"][1]["t_end"] == pytest.approx(6400.0)


def test_video_prose_reply_degrades_to_one_segment_not_an_error():
    ask = fake_ask("A man walks into a bar and orders a drink.")
    obs = bt.from_video(ask, 100.0, args(0.0, 100.0))
    assert len(obs["segments"]) == 1
    assert obs["segments"][0]["t_start"] == 0.0 and obs["segments"][0]["t_end"] == 100.0
    assert "walks into a bar" in obs["segments"][0]["description"]


def test_video_overlapping_parts_are_clamped_in_order():
    ask = fake_ask('{"parts": ['
                   '{"first_frame": 1, "last_frame": 40, "description": "aa"},'
                   '{"first_frame": 20, "last_frame": 64, "description": "bb"}]}')
    obs = bt.from_video(ask, 640.0, args(0.0, 640.0))
    segs = obs["segments"]
    assert len(segs) == 2 and segs[0]["t_end"] == segs[1]["t_start"]


def test_a_caption_that_is_only_preamble_survives_whole():
    # Empty reads as a gap in the timeline; dull reads as a dull moment.
    assert bt.strip_caption_preamble("The video shows.") == "The video shows."


# --- the conformance check ---------------------------------------------------

@pytest.mark.parametrize("window", [None, (0.0, 600.0), (300.0, 305.0), (9000.0, 9600.0)])
def test_all_realizations_return_the_same_shape(window):
    """Same call, same shape, whatever the source.

    Not the same *content* -- a screenplay and a VLM genuinely see different
    things, and that difference is the honest one. What must not differ is the
    envelope: the keys, the segment cap, and monotone bounds. This is the build
    gate that replaced the paired gold/served trace set (GOLD_TOOLS.md D3).
    """
    a = args(*window) if window else args()
    gold = bt.from_scenes(lookup(scenes(400)), 12000.0, a)
    reply = ('{"parts": [{"first_frame": 1, "last_frame": 32, "description": "aa"},'
             '{"first_frame": 33, "last_frame": 64, "description": "bb"}]}')
    served = bt.from_video(fake_ask(reply), 12000.0, a)
    fast = bt.from_captions(lookup(captions(1200)), 12000.0, a)

    assert gold.keys() == served.keys() == fast.keys() == {"span", "segments"}
    assert gold["span"] == served["span"] == fast["span"]
    assert len(gold["segments"]) <= bt.MAX_SEGMENTS
    assert len(served["segments"]) <= bt.MAX_SEGMENTS
    assert len(fast["segments"]) <= bt.MAX_SEGMENTS
    for obs in (gold, served, fast):
        for seg in obs["segments"]:
            assert seg.keys() == {"t_start", "t_end", "description"}
            assert seg["t_end"] > seg["t_start"]


def test_video_fenced_and_truncated_json_is_salvaged_part_by_part():
    # The first regular probe (2026-09-10): every reply was the asked JSON in a
    # ```json fence, cut mid-object by the 512-token cap, and came back as ONE
    # segment holding the raw text. The complete parts are the observation.
    reply = ('```json\n{"parts": [\n'
             '{"first_frame": 1, "last_frame": 16, "description": "A snowy quad."},\n'
             '{"first_frame": 17, "last_frame": 32, "description": "Two men \\"argue\\" in an office."},\n'
             '{"first_frame": 33, "last_frame": 48, "description": "A dining hall at brea')
    ask = fake_ask(reply)
    obs = bt.from_video(ask, 6400.0, args(0.0, 6400.0))
    segs = obs["segments"]
    # the cut part is dropped; the survivor before it is stretched to the span's end
    assert [(g["t_start"], g["t_end"]) for g in segs] == [(0.0, 1600.0), (1600.0, 6400.0)]
    assert segs[1]["description"] == 'Two men "argue" in an office.'
    assert "```" not in segs[0]["description"]
    assert ask.calls[0]["max_tokens"] == bt.VIDEO_MAX_TOKENS


# --- text realizations (2026-09-10): the model summarises the substrate -------

def fake_ask_text(reply):
    def _ask(system, user, *, max_tokens=None):
        _ask.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        return reply
    _ask.calls = []
    return _ask


def items(n, span=10.0):
    return [(i * span, (i + 1) * span, f"caption {i} describes a thing.") for i in range(n)]


def test_text_parts_map_items_to_film_seconds():
    ask = fake_ask_text('{"parts": ['
                        '{"first_item": 1, "last_item": 3, "description": "opening"},'
                        '{"first_item": 4, "last_item": 6, "description": "middle"}]}')
    obs = bt.from_text(ask, items(6), 60.0, args(), what="captions")
    assert [(g["t_start"], g["t_end"], g["description"]) for g in obs["segments"]] == [
        (0.0, 30.0, "opening"), (30.0, 60.0, "middle")]
    call = ask.calls[0]
    assert call["system"] == bt.TEXT_SYSTEM["captions"] and call["max_tokens"] == bt.TEXT_MAX_TOKENS
    assert "[1] 0-10s: caption 0" in call["user"] and "[6] 50-60s" in call["user"]
    assert "6 numbered clip descriptions" in call["user"]


def test_text_window_lists_only_the_items_inside_it():
    ask = fake_ask_text('{"parts": [{"first_item": 1, "last_item": 2, "description": "x"}]}')
    obs = bt.from_text(ask, items(100), 1000.0, args(200.0, 220.0), what="captions")
    assert "[3]" not in ask.calls[0]["user"] and "[1] 200-210s" in ask.calls[0]["user"]
    assert obs["segments"] == [{"t_start": 200.0, "t_end": 220.0, "description": "x"}]


def test_text_whole_film_is_spread_to_the_item_cap():
    ask = fake_ask_text('{"parts": [{"first_item": 1, "last_item": 96, "description": "all"}]}')
    obs = bt.from_text(ask, items(800), 8000.0, args(), what="captions")
    assert f"[{bt.MAX_TEXT_ITEMS}]" in ask.calls[0]["user"]
    assert f"[{bt.MAX_TEXT_ITEMS + 1}]" not in ask.calls[0]["user"]
    assert obs["segments"][0]["t_start"] == 0.0 and obs["segments"][-1]["t_end"] >= 7990.0


def test_text_script_prompt_and_scene_items():
    scenes = [{"scene_number": 1, "t_start": 0.0, "t_end": 30.0, "heading": "INT. OFFICE - DAY"}]
    events = {1: [{"type": "direction", "text": "Paul stands."},
                  {"type": "dialogue", "character": "PAUL", "text": "Troglodyte."}]}
    its = bt.scene_items(scenes, lambda sc: events[sc["scene_number"]])
    assert its == [(0.0, 30.0, 'INT. OFFICE - DAY Paul stands. - "Troglodyte."')]
    ask = fake_ask_text('{"parts": [{"first_item": 1, "last_item": 1, "description": "office"}]}')
    bt.from_text(ask, its, 30.0, args(), what="script")
    assert ask.calls[0]["system"] == bt.TEXT_SYSTEM["script"]
    assert "screenplay scenes" in ask.calls[0]["user"] and "Troglodyte" in ask.calls[0]["user"]


def test_text_fenced_cut_reply_is_salvaged_and_prose_degrades():
    cut = ('```json\n{"parts": [{"first_item": 1, "last_item": 2, "description": "a"},'
           ' {"first_item": 3, "last_item": 4, "description": "b')
    obs = bt.from_text(fake_ask_text(cut), items(4), 40.0, args(), what="captions")
    assert [(g["t_start"], g["t_end"]) for g in obs["segments"]] == [(0.0, 40.0)]
    obs = bt.from_text(fake_ask_text("Just some prose."), items(4), 40.0, args(), what="captions")
    assert len(obs["segments"]) == 1 and "prose" in obs["segments"][0]["description"]
    obs = bt.from_text(fake_ask_text("x"), [], 40.0, args(), what="captions")
    assert obs["segments"] == []


def test_surplus_parts_are_merged_to_the_cap_not_cut_to_the_opening():
    # 32 two-frame parts over a whole film: the browse must still end at the
    # film's end, with 12 segments, not stop at frame 24.
    reply = '{"parts": [' + ",".join(
        f'{{"first_frame": {2*i+1}, "last_frame": {2*i+2}, "description": "p{i}"}}'
        for i in range(32)) + "]}"
    obs = bt.from_video(fake_ask(reply), 6400.0, args())
    segs = obs["segments"]
    assert len(segs) == bt.MAX_SEGMENTS
    assert segs[0]["t_start"] == 0.0 and segs[-1]["t_end"] == 6400.0
    assert all(a["t_end"] == b["t_start"] for a, b in zip(segs, segs[1:]))
    assert "p31" in segs[-1]["description"]                 # nothing dropped
    # same for the text realization
    reply = '{"parts": [' + ",".join(
        f'{{"first_item": {i+1}, "last_item": {i+1}, "description": "q{i}"}}'
        for i in range(40)) + "]}"
    obs = bt.from_text(fake_ask_text(reply), items(40), 400.0, args(), what="captions")
    assert len(obs["segments"]) == bt.MAX_SEGMENTS and obs["segments"][-1]["t_end"] == 400.0
    assert bt.merge_to([(0, 1, "a"), (1, 2, "b"), (2, 9, "c")], 2) == [(0, 2, "a b"), (2, 9, "c")]


def test_parts_that_stop_short_are_stretched_to_the_span():
    # the model covered frames 1-48 of 64: the last segment still ends at the
    # film's end, and a late start is pulled back to the span's start
    reply = ('{"parts": [{"first_frame": 3, "last_frame": 24, "description": "a"},'
             '{"first_frame": 25, "last_frame": 48, "description": "b"}]}')
    obs = bt.from_video(fake_ask(reply), 6400.0, args())
    segs = obs["segments"]
    assert segs[0]["t_start"] == 0.0 and segs[-1]["t_end"] == 6400.0 and len(segs) == 2
    reply = '{"parts": [{"first_item": 2, "last_item": 5, "description": "q"}]}'
    obs = bt.from_text(fake_ask_text(reply), items(10), 100.0, args(), what="captions")
    assert obs["segments"] == [{"t_start": 0.0, "t_end": 100.0, "description": "q"}]
