"""Tier-0 index tests (REFACTOR_PLAN Phase 2).

Synthetic fixtures throughout: the real assets are gitignored and cluster-local, so
CI must not depend on them. The numbers quoted in comments come from the real
sinners-2025 build and are recorded here as the behaviours these tests pin.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from lfvqa.dataset.align.align import (Anchor, DialogueLine, align, scene_spans,
                             speaker_for_cue)
from lfvqa.dataset.align.srt import normalize, parse_srt, parse_timestamp

SRT_TEXT = """1
00:00:01,000 --> 00:00:03,000
<i>There are legends of people</i>

2
00:00:03,500 --> 00:00:06,000
born with the gift

3
00:00:10,000 --> 00:00:12,000
This a haint we're dealin' with, Smoke.

4
00:00:12,500 --> 00:00:14,000

5
00:00:15,000 --> 00:00:17,000
Or worse.
"""


@pytest.fixture
def srt_file(tmp_path: Path) -> Path:
    path = tmp_path / "film.en.srt"
    path.write_text(SRT_TEXT, encoding="utf-8")
    return path


def test_parse_timestamp_handles_comma_and_dot():
    assert parse_timestamp("00:00:03,500") == pytest.approx(3.5)
    assert parse_timestamp("01:02:03.250") == pytest.approx(3723.25)


def test_parse_srt_strips_markup_and_drops_empty_cues(srt_file: Path):
    cues = parse_srt(srt_file)
    # Cue 4 is empty and must not become a cue; the other four survive.
    assert len(cues) == 4
    assert "<i>" not in cues[0].text
    assert cues[0].text == "There are legends of people"
    assert cues[0].t == pytest.approx(1.0)
    assert cues[0].t_end == pytest.approx(3.0)
    assert [c.idx for c in cues] == [0, 1, 2, 3]


def test_normalize_drops_apostrophes_and_parentheticals():
    # The two sources disagree on apostrophes constantly ("dealin'" vs "dealing");
    # normalization is what lets them align at all.
    assert normalize("This a haint we're dealin' with, Smoke.") == "this a haint were dealin with smoke"
    assert normalize("(beat) Or worse.") == "or worse"


def test_align_anchors_lines_to_real_cue_times(srt_file: Path):
    cues = parse_srt(srt_file)
    lines = [
        DialogueLine(1, "ANNIE", "There are legends of people born with the gift",
                     normalize("There are legends of people born with the gift")),
        DialogueLine(2, "ANNIE", "This a haint we're dealing with, Smoke. Or worse.",
                     normalize("This a haint we're dealing with, Smoke. Or worse.")),
    ]
    anchors = align(cues, lines)
    assert len(anchors) == 2
    # Line 1 spans two cues -> the envelope of both. This many-to-one split is why
    # alignment runs over token streams rather than per line.
    assert anchors[0].t == pytest.approx(1.0)
    assert anchors[0].t_end == pytest.approx(6.0)
    assert anchors[0].cue_idxs == [0, 1]
    assert [a.t for a in anchors] == sorted(a.t for a in anchors)


def test_align_skips_lines_absent_from_the_cut(srt_file: Path):
    # Cut/rewritten dialogue has no subtitle to match; it must produce no anchor
    # rather than a wrong one. ~51% of sinners-2025's lines land here.
    cues = parse_srt(srt_file)
    lines = [DialogueLine(1, "BERT", "jesus christ bert", normalize("jesus christ bert"))]
    assert align(cues, lines) == []


def test_align_ignores_too_short_lines(srt_file: Path):
    cues = parse_srt(srt_file)
    lines = [DialogueLine(1, "X", "Or worse.", normalize("Or worse."))]
    # Two tokens: below MIN_LINE_TOKENS, so it cannot anchor even though it matches.
    assert align(cues, lines) == []


def test_scene_spans_interpolates_unanchored_scenes():
    anchors = [Anchor(0, 1, "A", 10.0, 20.0, [0], 1.0),
               Anchor(1, 4, "B", 80.0, 90.0, [5], 1.0)]
    spans = scene_spans(anchors, [1, 2, 3, 4], runtime=100.0)
    assert spans[1]["anchored"] is True
    assert spans[4]["anchored"] is True
    # Scenes 2 and 3 have no dialogue anchor: they split the 20s..80s gap evenly and
    # are flagged so consumers never present them as observed fact.
    assert spans[2]["anchored"] is False and spans[3]["anchored"] is False
    assert spans[2]["t_start"] == pytest.approx(20.0)
    assert spans[3]["t_end"] == pytest.approx(80.0)
    assert spans[2]["t_end"] == pytest.approx(spans[3]["t_start"])


def test_scene_spans_are_monotonic_when_envelopes_overlap():
    # A stray late anchor can push one scene's envelope past the next scene's start
    # (1 of 49 on sinners-2025); the spans must still be ordered.
    anchors = [Anchor(0, 1, "A", 10.0, 50.0, [0], 1.0),
               Anchor(1, 2, "B", 30.0, 60.0, [1], 1.0)]
    spans = scene_spans(anchors, [1, 2], runtime=100.0)
    assert spans[1]["t_end"] <= spans[2]["t_start"]


def test_scene_spans_covers_every_scene():
    spans = scene_spans([], [1, 2, 3], runtime=90.0)
    assert set(spans) == {1, 2, 3}
    assert all(s["anchored"] is False for s in spans.values())
    assert spans[1]["t_start"] == pytest.approx(0.0)
    assert spans[3]["t_end"] == pytest.approx(90.0)


def test_speaker_for_cue_back_propagates_names():
    # The SRT has no speaker labels at all; every speaker_idx in the index exists
    # only because alignment carried the screenplay's names onto timed cues.
    anchors = [Anchor(0, 1, "ANNIE", 1.0, 6.0, [0, 1], 0.9)]
    assert speaker_for_cue(anchors, n_cues=4) == {0: "ANNIE", 1: "ANNIE"}


def test_speaker_for_cue_prefers_the_better_covered_anchor():
    anchors = [Anchor(0, 1, "WEAK", 1.0, 3.0, [0], 0.5),
               Anchor(1, 1, "STRONG", 1.0, 3.0, [0], 0.95)]
    assert speaker_for_cue(anchors, n_cues=2)[0] == "STRONG"


class TestNamingTable:
    """The as-of-t binding table (Decision 3)."""

    def _build(self, cues, characters, aliases=None):
        from lfvqa.dataset.align.build_index import _naming_table
        return _naming_table(cues, characters, {}, aliases or {})

    def test_role_labels_are_never_named_by_function_words(self, srt_file: Path):
        cues = parse_srt(srt_file)
        # Regression: splitting "FIGURE WITH RED EYES" into words once let it match
        # "with" in "born with the gift" and report the character named 37s in.
        table = self._build(cues, ["FIGURE WITH RED EYES", "THE TWINS", "GAMBLER 2"])
        assert table["FIGURE WITH RED EYES"] is None
        assert table["GAMBLER 2"] is None

    def test_leading_article_is_stripped(self, srt_file: Path):
        cues = parse_srt(srt_file)
        # "The Chows" must bind on "Chows", not on the article.
        table = self._build(cues, ["The Smoke"])
        assert table["The Smoke"] == pytest.approx(10.0)

    def test_binds_at_first_utterance_of_the_name(self, srt_file: Path):
        cues = parse_srt(srt_file)
        table = self._build(cues, ["SMOKE"])
        # "Smoke" is first spoken in cue 3 at t=10.0, not before.
        assert table["SMOKE"] == pytest.approx(10.0)

    def test_unnamed_character_stays_anonymous(self, srt_file: Path):
        cues = parse_srt(srt_file)
        assert self._build(cues, ["JEDIDIAH"])["JEDIDIAH"] is None


def test_store_roundtrip_and_as_of_t(tmp_path: Path):
    from lfvqa.dataset.align.store import IndexMissing, load_index
    film = "test-film"
    base = tmp_path / film
    base.mkdir()
    (base / "manifest.json").write_text(json.dumps({"film_id": film, "index_version": "abc123",
                                                    "runtime_s": 100.0}))
    (base / "cues.json").write_text(json.dumps([
        {"i": 0, "t": 1.0, "t_end": 3.0, "text": "hi", "norm": "hi", "speaker": "ANNIE", "speaker_idx": 0}]))
    (base / "scenes.json").write_text(json.dumps([
        {"scene_id": "s_001", "scene_number": 1, "t_start": 0.0, "t_end": 50.0, "anchored": True,
         "characters": ["ANNIE"], "summary": "x", "speaker_idxs": [0], "direction": []}]))
    (base / "speakers.json").write_text(json.dumps(
        {"speaker_idx": {"ANNIE": 0}, "named_at": {"ANNIE": 20.0, "GHOST": None}}))

    ix = load_index(film, root=tmp_path)
    assert ix.index_version == "abc123"
    assert ix.name_for_idx(0) == "ANNIE"
    assert ix.scene_at(10.0)["scene_id"] == "s_001"
    assert ix.scene_by_id("s_001")["scene_number"] == 1
    assert ix.cues_in(0.0, 2.0) and not ix.cues_in(50.0, 60.0)
    # as-of-t: the name is withheld before the film speaks it.
    assert ix.is_named_by("ANNIE", 19.9) is False
    assert ix.is_named_by("ANNIE", 20.0) is True
    assert ix.is_named_by("GHOST", 99.0) is False

    with pytest.raises(IndexMissing):
        load_index("no-such-film", root=tmp_path)
