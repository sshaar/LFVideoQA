"""The annotated-video method, from a detection to the clip the captioner reads.

No model and no video run here. What is being checked is the *logic* — when two
boxes are the same person, when a gap may be interpolated across, when a name is
allowed onto a frame, and which of a crowd's faces are worth drawing at all.
Putting a real detector or a real container in the loop would make these tests
slow and machine-dependent, and would not express the cases the thresholds exist
for: the cut that must break a track, the single-frame background face, the
stadium shot with thirty-five of them.

The renderer is tested for geometry rather than for appearance. Whether the
label is legible is a judgement call made by looking at a frame; whether it stays
inside the image when the box is at the edge is a bug that silently throws away
the annotation, and that is what is asserted.
"""

from __future__ import annotations

import numpy as np
import pytest

from lfvqa.baselines.annotated import render, track as track_mod, video as video_mod
from lfvqa.baselines.annotated.schemas import AnnotatedClip, TrackRow
from lfvqa.identity import engine
from lfvqa.identity.bank import Bank, Template


def person(seed: int, jitter: float = 0.0) -> np.ndarray:
    """A unit embedding for a made-up person, optionally perturbed."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=512).astype(np.float32)
    if jitter:
        v = v + rng.normal(size=512).astype(np.float32) * jitter
    return engine.l2(v)


def bank_of(*names_and_seeds) -> Bank:
    return Bank(film="test-film",
                templates=[Template(n, person(s), "headshot") for n, s in names_and_seeds])


def det(bbox, emb=None, score: float = 0.9) -> dict:
    return {"bbox_xyxy": list(bbox), "det_score": score,
            "embedding": person(1) if emb is None else emb}


# --------------------------------------------------------------------------- #
# render
# --------------------------------------------------------------------------- #

class TestRender:
    def test_colour_is_stable_for_a_name(self):
        # The property that matters is stability ACROSS PROCESSES: the builtin
        # hash() is salted per process, so it would give a character one colour
        # today and another tomorrow and the frames of one film would stop
        # agreeing with each other. crc32 has no such salt.
        assert render.colour_for("Tashi Donaldson") == render.colour_for("Tashi Donaldson")
        assert render.colour_for("Tashi") in render.PALETTE

    def test_different_names_generally_differ(self):
        names = ["Tashi", "Art", "Patrick", "Lily", "Monk", "Coraline"]
        assert len({render.colour_for(n) for n in names}) > 1

    def test_draws_without_touching_the_source_frame(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        out = render.draw(frame, [{"name": "Tashi", "bbox_xyxy": [20, 30, 60, 80],
                                   "colour_bgr": (0, 255, 0)}])
        assert out.shape == frame.shape
        assert frame.sum() == 0, "the caller's frame was mutated"
        assert out.sum() > 0, "nothing was drawn"

    def test_a_box_at_the_top_edge_still_gets_its_label(self):
        # The label goes above the box by preference and there is no room, so it
        # has to flip below. Losing it would leave a boxed, unnamed face — the
        # one thing this method must never produce.
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        out = render.draw(frame, [{"name": "Tashi", "bbox_xyxy": [10, 0, 50, 40],
                                   "colour_bgr": (0, 255, 0)}])
        assert out[:60].sum() > 0

    def test_a_box_filling_the_frame_still_gets_its_label(self):
        frame = np.zeros((60, 80, 3), dtype=np.uint8)
        out = render.draw(frame, [{"name": "Patrick", "bbox_xyxy": [0, 0, 80, 60],
                                   "colour_bgr": (0, 255, 0)}])
        assert out.sum() > 0

    def test_a_degenerate_box_is_skipped_not_drawn(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        out = render.draw(frame, [{"name": "X", "bbox_xyxy": [50, 50, 50, 50],
                                   "colour_bgr": (0, 255, 0)}])
        assert out.sum() == 0

    def test_a_box_outside_the_frame_is_clamped_not_crashed(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        render.draw(frame, [{"name": "X", "bbox_xyxy": [-40, -40, 900, 900],
                             "colour_bgr": (0, 255, 0)}])


# --------------------------------------------------------------------------- #
# video
# --------------------------------------------------------------------------- #

class TestGeometry:
    def test_iou_of_a_box_with_itself_is_one(self):
        assert video_mod.iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)

    def test_disjoint_boxes_score_zero(self):
        assert video_mod.iou([0, 0, 10, 10], [50, 50, 60, 60]) == 0.0

    def test_half_overlap(self):
        assert video_mod.iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)

    @pytest.mark.parametrize("degrees", [0, 90, 180, 270])
    def test_orientation_maps_a_box_into_the_rotated_image(self, degrees):
        frame = np.zeros((40, 60, 3), dtype=np.uint8)
        frame[10:20, 5:15] = 255                    # a marker in the top-left
        rotated, tf = video_mod.orient(frame, degrees)
        x1, y1, x2, y2 = tf([5, 10, 15, 20])
        h, w = rotated.shape[:2]
        assert 0 <= min(x1, x2) and max(x1, x2) <= w
        assert 0 <= min(y1, y2) and max(y1, y2) <= h
        # The mapped box must land on the marker, not merely inside the frame.
        assert rotated[min(y1, y2):max(y1, y2), min(x1, x2):max(x1, x2)].sum() > 0

    def test_an_unsupported_rotation_is_left_alone(self):
        frame = np.zeros((40, 60, 3), dtype=np.uint8)
        out, tf = video_mod.orient(frame, 37)
        assert out.shape == frame.shape
        assert tf([1, 2, 3, 4]) == [1, 2, 3, 4]


# --------------------------------------------------------------------------- #
# tracker
# --------------------------------------------------------------------------- #

class TestTracker:
    def test_a_moving_face_stays_one_track(self):
        t = track_mod.Tracker()
        for i in range(6):
            t.step(i, i / 6, [det((100 + 3 * i, 100, 160 + 3 * i, 180))])
        assert len(t.tracks) == 1
        assert len(t.tracks[0].observations) == 6

    def test_two_faces_stay_two_tracks(self):
        t = track_mod.Tracker()
        for i in range(4):
            t.step(i, i / 6, [det((100, 100, 160, 180)), det((400, 100, 460, 180))])
        assert len(t.tracks) == 2

    def test_a_jump_starts_a_new_track(self):
        # Below the IoU threshold is a different face, not the same one moved.
        t = track_mod.Tracker()
        t.step(0, 0.0, [det((100, 100, 160, 180))])
        t.step(1, 0.2, [det((600, 100, 660, 180))])
        assert len(t.tracks) == 2

    def test_a_cut_terminates_every_track(self):
        # Across a cut, the pixels at the same coordinates are a different
        # person often enough that IoU association is worse than useless.
        t = track_mod.Tracker()
        t.step(0, 0.0, [det((100, 100, 160, 180))])
        t.terminate_all()
        t.step(1, 0.2, [det((100, 100, 160, 180))])
        assert len(t.tracks) == 2, "a track walked across a shot boundary"

    def test_a_short_gap_is_interpolated(self):
        t = track_mod.Tracker(max_gap_frames=2, max_interpolation_frames=2)
        t.step(0, 0.0, [det((100, 100, 200, 200))])
        t.step(1, 0.2, [])                          # detector blink
        t.step(2, 0.4, [det((120, 100, 220, 200))])
        assert len(t.tracks) == 1
        sources = [o.source for o in sorted(t.tracks[0].observations,
                                            key=lambda o: o.frame_index)]
        assert sources == ["detected", "tracked", "detected"]

    def test_a_long_gap_ends_the_track(self):
        t = track_mod.Tracker(max_gap_frames=1, max_interpolation_frames=1)
        t.step(0, 0.0, [det((100, 100, 200, 200))])
        t.step(1, 0.2, [])
        t.step(2, 0.4, [])
        t.step(3, 0.6, [det((100, 100, 200, 200))])
        assert len(t.tracks) == 2

    def test_an_interpolated_gap_is_never_left_dangling(self):
        # A gap that never closes must not be drawn: it would put a box on empty
        # frames at the end of a clip.
        t = track_mod.Tracker(max_gap_frames=2, max_interpolation_frames=2)
        t.step(0, 0.0, [det((100, 100, 200, 200))])
        t.step(1, 0.2, [])
        t.terminate_all()
        assert all(o.source == "detected" for o in t.tracks[0].observations)


# --------------------------------------------------------------------------- #
# naming a track
# --------------------------------------------------------------------------- #

class TestIdentify:
    def test_a_clear_match_over_enough_frames_is_confirmed(self):
        bank = bank_of(("Tashi", 1), ("Art", 2))
        out = track_mod.identify([person(1, 0.1) for _ in range(5)], bank,
                                 threshold=engine.SAME_PERSON,
                                 margin=engine.MATCH_MARGIN)
        assert out["status"] == "confirmed"
        assert out["name"] == "Tashi"

    def test_the_same_match_on_two_frames_is_provisional_but_still_named(self):
        # Still drawn: a two-second reaction shot is exactly the material a
        # belief question turns on, and withholding the name makes it anonymous.
        bank = bank_of(("Tashi", 1), ("Art", 2))
        out = track_mod.identify([person(1, 0.1), person(1, 0.1)], bank,
                                 threshold=engine.SAME_PERSON,
                                 margin=engine.MATCH_MARGIN)
        assert out["status"] == "provisional"
        assert out["name"] == "Tashi"

    def test_nobody_close_enough_is_unknown(self):
        bank = bank_of(("Tashi", 1), ("Art", 2))
        out = track_mod.identify([person(99) for _ in range(5)], bank,
                                 threshold=engine.SAME_PERSON,
                                 margin=engine.MATCH_MARGIN)
        assert out["status"] == "unknown"
        assert out["name"] is None

    def test_two_candidates_within_the_margin_are_refused(self):
        # A confident coin flip between two cast members is worse than a blank:
        # a wrong attribution corrupts an answer a missing one merely weakens.
        shared = person(1)
        bank = Bank(film="t", templates=[Template("Tashi", shared, "headshot"),
                                         Template("Twin", shared, "headshot")])
        out = track_mod.identify([person(1, 0.05) for _ in range(5)], bank,
                                 threshold=engine.SAME_PERSON,
                                 margin=engine.MATCH_MARGIN)
        assert out["status"] == "ambiguous"
        assert out["name"] is None

    def test_the_mean_not_the_max_decides(self):
        # One lucky frame must not name a track. The earlier per-frame
        # recognisers scored 0.46-0.52 precision doing exactly that.
        bank = bank_of(("Tashi", 1), ("Art", 2))
        embeddings = [person(1)] + [person(99) for _ in range(9)]
        out = track_mod.identify(embeddings, bank, threshold=engine.SAME_PERSON,
                                 margin=engine.MATCH_MARGIN)
        assert out["status"] == "unknown"

    def test_no_embeddings_is_unknown_not_an_error(self):
        assert track_mod.identify([], bank_of(("Tashi", 1)), threshold=0.4,
                                  margin=0.06)["status"] == "unknown"

    def test_no_bank_is_unknown_not_an_error(self):
        assert track_mod.identify([person(1)], None, threshold=0.4,
                                  margin=0.06)["status"] == "unknown"

    def test_the_evidence_survives_a_rejection(self):
        # "rejected at 0.39 with a 0.02 margin" is a confusion between two cast
        # members and a fixable data problem; "rejected at 0.05" means this
        # person is not in the bank. A bare None cannot tell them apart.
        bank = bank_of(("Tashi", 1), ("Art", 2))
        out = track_mod.identify([person(99) for _ in range(4)], bank,
                                 threshold=engine.SAME_PERSON,
                                 margin=engine.MATCH_MARGIN)
        assert out["runner_up"] is not None
        assert out["observations"] == 4
        assert -1.0 <= out["score"] <= 1.0

    def test_an_unnamed_track_is_labelled_by_ordinal(self):
        out = track_mod.identify([], None, threshold=0.4, margin=0.06)
        assert track_mod.display_name(out, 3) == "Unknown 3"

    def test_a_named_track_keeps_its_name(self):
        assert track_mod.display_name({"name": "Tashi"}, 1) == "Tashi"


# --------------------------------------------------------------------------- #
# schemas
# --------------------------------------------------------------------------- #

class TestSchemas:
    def test_an_empty_name_list_is_not_the_same_as_a_missing_clip(self):
        # A completed clip with no names is a segment with nobody nameable in
        # it; a failed one is a hole in the run. The captioner must tell them
        # apart, and `status` is what carries that.
        empty = AnnotatedClip(segment_id="seg_00000", index=0, t_start=0.0,
                              t_end=10.0, strategy="uniform", clip="clips/a.mp4")
        broken = AnnotatedClip(segment_id="seg_00001", index=1, t_start=10.0,
                               t_end=20.0, strategy="uniform", status="failed",
                               error="unreadable")
        assert empty.status == "completed" and empty.names == []
        assert broken.status == "failed" and broken.clip is None

    def test_a_track_row_round_trips(self):
        row = TrackRow(segment_id="seg_00300", track_id="seg_00300_track_0001",
                       name="Tashi Donaldson", status="confirmed", score=0.46,
                       runner_up="Lily", runner_up_score=0.06, margin=0.4,
                       observations=13, t_first=3000.0, t_last=3001.2, frames=7)
        assert TrackRow.model_validate_json(row.model_dump_json()) == row


# --------------------------------------------------------------------------- #
# how the captioner consumes it
# --------------------------------------------------------------------------- #

class TestCaptionWiring:
    def test_drawn_is_an_identify_tier_and_an_annotated_one(self):
        from lfvqa.baselines.captions import identity as ident

        assert "drawn" in ident.TIERS
        assert "drawn" in ident.IDENTIFY_TIERS, "its names must enter the cache key"
        assert "drawn" in ident.ANNOTATED_TIERS, "it must read the annotated clip"

    def test_drawn_gets_no_roster_in_its_system_prompt(self):
        # A system-level cast list would re-open the guessing licence the drawn
        # annotation exists to close.
        from lfvqa.baselines.captions import identity as ident

        assert ident.system_suffix("challengers-2024", "drawn") == ""
        assert ident.user_suffix("challengers-2024", "drawn", 0.0, 10.0) == ""

    def test_the_drawn_suffix_lists_the_names_and_the_count(self):
        # User decision 2026-09-08: the names go in the TEXT as well as the
        # picture. This reverses the tier's original claim — drawn is now faces
        # plus boxes — so the assertion is inverted deliberately, not by drift.
        from lfvqa.baselines.captions import identity as ident

        text = ident.drawn_suffix(["Tashi Donaldson", "Patrick Zweig"])
        assert "Tashi Donaldson" in text and "Patrick Zweig" in text
        assert "2 characters are labelled" in text

    def test_the_drawn_prompt_text_is_keyed_so_v1_captions_do_not_replay(self):
        # The names digest already keys WHICH names; without this marker the ten
        # films holding v1 (count-only) drawn captions would replay them under
        # the v2 prompt. Bumping PROMPT_VERSION instead would void all 110
        # caption files in the corpus, which is why the bump is tier-local.
        from lfvqa.baselines.captions import caption as C
        from lfvqa.baselines.captions import identity as ident
        from lfvqa.baselines.schemas import Segment

        seg = Segment(segment_id="seg_00011", index=11, t_start=110.0,
                      t_end=120.0, strategy="uniform", keyframes=[],
                      clip="seg_00011.mp4")
        names = ["Tashi Donaldson", "Patrick Zweig"]
        drawn = C.cache_key("f", seg, "video", False, "m", "drawn", names)
        faces = C.cache_key("f", seg, "video", False, "m", "faces", names)
        none_ = C.cache_key("f", seg, "video", False, "m", "none", None)

        assert f"[dtxt={ident.DRAWN_PROMPT_VERSION}]" in drawn
        # ...and ONLY there: the tiers now on disk must keep their keys.
        assert "dtxt" not in faces and "dtxt" not in none_

    def test_an_empty_annotation_says_so(self):
        # Left unsaid, a model that saw names in the previous window reaches for
        # them in a window that has none.
        from lfvqa.baselines.captions import identity as ident

        assert "No character" in ident.drawn_suffix([])

    def test_the_drawn_system_prompt_forbids_describing_the_annotation(self):
        # The plain prompt asks for "any text on screen", and a captioner shown
        # burned-in labels obeys it. Both guards have to be present.
        from lfvqa.baselines.captions import caption

        prompt = caption.SYSTEM_PROMPT_DRAWN
        assert "NOT part of the film" in prompt
        assert "never describe them" in prompt
        assert "knows or believes" in prompt, "the anti-speculation guard was dropped"

    def test_the_names_change_the_cache_key(self):
        # Improving the annotation, re-running it and re-captioning must not
        # replay captions written from the OLD names.
        from lfvqa.baselines.captions import caption
        from lfvqa.baselines.schemas import Segment

        seg = Segment(segment_id="seg_00300", index=300, t_start=3000.0,
                      t_end=3010.0, strategy="uniform")
        a = caption.cache_key("f", seg, "video", False, "qwen3.6-27b", "drawn",
                              ["Tashi Donaldson"])
        b = caption.cache_key("f", seg, "video", False, "qwen3.6-27b", "drawn",
                              ["Tashi Donaldson", "Patrick Zweig"])
        assert a != b
        assert "id=drawn" in a

    def test_drawn_and_faces_never_share_a_key(self):
        from lfvqa.baselines.captions import caption
        from lfvqa.baselines.schemas import Segment

        seg = Segment(segment_id="seg_00300", index=300, t_start=3000.0,
                      t_end=3010.0, strategy="uniform")
        names = ["Tashi Donaldson"]
        assert (caption.cache_key("f", seg, "video", False, "m", "drawn", names)
                != caption.cache_key("f", seg, "video", False, "m", "faces", names))

    def test_a_missing_annotated_clip_raises_rather_than_reading_the_plain_one(
            self, tmp_path, monkeypatch):
        # Falling back would silently produce the `none` tier under this tier's
        # name — a measured-looking result from unannotated pixels.
        from lfvqa.baselines.captions import caption
        from lfvqa.baselines.schemas import Segment

        seg = Segment(segment_id="seg_00300", index=300, t_start=3000.0,
                      t_end=3010.0, strategy="uniform")
        monkeypatch.setattr(caption.paths, "annotated_clip",
                            lambda *a, **k: tmp_path / "nope.mp4")
        with pytest.raises(FileNotFoundError, match="annotated clip"):
            caption.build_content("f", seg, "video", None, "drawn", ["Tashi"])

    def test_the_manifest_reports_only_completed_clips(self, tmp_path, monkeypatch):
        # A segment absent from the mapping is a hole in the run; a segment
        # present with an empty list is a segment with nobody nameable in it.
        from lfvqa.baselines.annotated import run as annotate
        from lfvqa.baselines.schemas import write_jsonl

        dest = tmp_path / "manifest.jsonl"
        write_jsonl(dest, [
            AnnotatedClip(segment_id="seg_00000", index=0, t_start=0.0, t_end=10.0,
                          strategy="uniform", clip="clips/a.mp4",
                          names=["Tashi Donaldson"]),
            AnnotatedClip(segment_id="seg_00001", index=1, t_start=10.0, t_end=20.0,
                          strategy="uniform", clip="clips/b.mp4", names=[]),
            AnnotatedClip(segment_id="seg_00002", index=2, t_start=20.0, t_end=30.0,
                          strategy="uniform", status="failed", error="unreadable"),
        ])
        monkeypatch.setattr(annotate.paths, "annotated_manifest", lambda *a: dest)

        out = annotate.names_by_segment("f", "uniform")
        assert out["seg_00000"] == ["Tashi Donaldson"]
        assert out["seg_00001"] == []
        assert "seg_00002" not in out, "a failed clip must not look captionable"


class TestCarryForward:
    """Which boxes land on a frame the detector never looked at.

    Detection runs at 6 fps against a container at 24, so three frames in four
    have no boxes of their own. What happens on those frames is not a detail:
    get it wrong in one direction and the annotation strobes, wrong in the other
    and a name outlives the person it belongs to.
    """

    from lfvqa.baselines.annotated import run as _run

    def test_a_sampled_frame_uses_its_own_boxes(self):
        boxes = {100: [{"name": "Tashi"}]}
        assert self._run.boxes_for_frame(100, boxes, []) == [{"name": "Tashi"}]

    def test_an_unsampled_frame_keeps_the_previous_boxes(self):
        # Clearing here would strobe the annotation off for three frames in four.
        carried = [{"name": "Tashi"}]
        assert self._run.boxes_for_frame(101, {100: carried}, carried) is carried

    def test_a_sampled_frame_that_found_nobody_CLEARS_them(self):
        # The bug this function exists for. Observed on american-fiction
        # seg_00028: Monk leaves the shot, and because the detection frame that
        # found nobody had no entry at all, his boxed name stayed behind and was
        # drawn on a shoe for the rest of the clip.
        carried = [{"name": "Thelonious 'Monk' Ellison"}]
        assert self._run.boxes_for_frame(104, {100: carried, 104: []}, carried) == []

    def test_pass_one_seeds_an_entry_for_every_sampled_frame(self):
        # The invariant the clearing depends on: a detection frame is always a
        # key, whether or not it found anyone. Asserted on the source because
        # the alternative is decoding a real film in a unit test.
        import inspect

        from lfvqa.baselines.annotated import run as run_mod

        src = inspect.getsource(run_mod._pass_one)
        assert "{pts: [] for pts in pts_by_index.values()}" in src


class TestLabelLegibility:
    """The label has to survive the captioner's own downscaling.

    Qwen3.6-35B-A3B samples video at 2 fps into a 25.2M-pixel budget, so a
    ten-second 1920x816 clip reaches the vision encoder at 1696x704 — and that
    encoder reads 16px patches merged 2x2, one visual token per 32x32 pixels.
    A label sized in absolute pixels is therefore sized in the wrong unit, and
    the first version of this stage drew one that arrived 12.4px tall: under four
    tenths of a token, which is a name the model cannot read and so cannot use.
    """

    #: 1696/1920 — how much the captioner shrinks a 1080p-ish frame.
    PROCESS_SCALE = 0.883
    #: One merged visual token, in pixels of the processed frame.
    TOKEN_PX = 32

    def _processed_height(self, frame_h: int) -> float:
        import cv2

        from lfvqa.baselines.annotated import render

        scale, thickness = render.font_for(frame_h)
        (_w, h), _b = cv2.getTextSize("Patrick Zweig", cv2.FONT_HERSHEY_SIMPLEX,
                                      scale, thickness)
        return h * self.PROCESS_SCALE

    @pytest.mark.parametrize("frame_h", [692, 768, 816, 1080])
    def test_the_label_clears_most_of_a_visual_token(self, frame_h):
        # 0.8 rather than 1.0 because the smaller frames in the corpus cannot
        # reach a full token without a label that covers the face it names.
        assert self._processed_height(frame_h) / self.TOKEN_PX >= 0.8

    def test_the_old_fixed_size_would_have_failed_this(self):
        # The regression this guards, stated as a fact rather than a comment:
        # font_scale=0.5 is 14px, which is what shipped and what was wrong.
        import cv2

        (_w, h), _b = cv2.getTextSize("Patrick Zweig", cv2.FONT_HERSHEY_SIMPLEX,
                                      0.5, 1)
        assert h * self.PROCESS_SCALE / self.TOKEN_PX < 0.4

    def test_the_label_scales_with_the_frame(self):
        from lfvqa.baselines.annotated import render

        assert render.font_for(1080)[0] > render.font_for(692)[0]

    def test_the_box_outline_is_never_hairline(self):
        # A one-pixel rectangle is sub-pixel after an 0.88 downscale and can
        # vanish into the frame, leaving a floating label.
        from lfvqa.baselines.annotated import render

        assert all(render.font_for(h)[1] >= 2 for h in (532, 692, 816, 1080))

    def test_redrawing_invalidates_the_captions_drawn_from_the_old_clips(self):
        # The cache key holds no pixels, so without the render version a
        # re-render replays every caption written from the unreadable labels.
        from lfvqa.baselines.annotated import render
        from lfvqa.baselines.captions import caption
        from lfvqa.baselines.schemas import Segment

        seg = Segment(segment_id="seg_00013", index=13, t_start=130.0,
                      t_end=140.0, strategy="uniform")
        key = caption.cache_key("f", seg, "video", False, "m", "drawn", ["Monk"])
        assert f"draw={render.VERSION}" in key
        # ...and a non-annotated tier must NOT carry it, or every existing
        # caption on disk loses its key.
        assert "draw=" not in caption.cache_key("f", seg, "video", False, "m",
                                                "faces", ["Monk"])


class TestCorefTier:
    def test_coref_reads_the_annotated_clip_like_drawn(self):
        from lfvqa.baselines.captions import identity as ident

        assert "coref" in ident.TIERS
        assert "coref" in ident.ANNOTATED_TIERS
        assert "coref" in ident.IDENTIFY_TIERS

    def test_coref_and_drawn_never_share_a_caption(self):
        from lfvqa.baselines.captions import caption
        from lfvqa.baselines.schemas import Segment

        seg = Segment(segment_id="seg_1", index=1, t_start=0.0, t_end=10.0,
                      strategy="uniform")
        assert (caption.cache_key("f", seg, "video", False, "m", "coref", ["A"])
                != caption.cache_key("f", seg, "video", False, "m", "drawn", ["A"]))

    def test_coref_gets_its_own_system_prompt(self):
        from lfvqa.baselines.captions import caption

        p = caption.SYSTEM_PROMPT_COREF
        assert p != caption.SYSTEM_PROMPT_DRAWN
        # It keeps the guard that stops the model describing the annotation...
        assert "NOT part of the film" in p
        # ...and the one that stops it doing the benchmark's own reasoning.
        assert "knows or believes" in p
        # The licence to infer is bounded to the segment, not the film's cast.
        assert "THIS SEGMENT" in p
        assert "Never reach for a name from the film's cast" in p

    def test_the_coref_user_text_points_at_the_unlabelled_people(self):
        from lfvqa.baselines.captions import identity as ident

        assert "identify" in ident.coref_suffix(["Monk", "Arthur"])
        # An empty annotation is work to do, not an empty segment.
        assert "every person in it is unidentified" in ident.coref_suffix([])

    def test_coref_arms_are_distinct_from_every_other_rung(self):
        from lfvqa.baselines import arms

        ids = {arms.Arm(source="vlm", captioner="m", identity=t, answerer="m").id
               for t in ("none", "free", "roster", "faces", "drawn", "coref",
                         "dialogue", "speakers")}
        assert len(ids) == 8


class TestCastCap:
    """How deep into the billing the reference bank goes.

    The cap was 20 and that silently excluded 9.4% of the corpus's question
    holders — characters the questions are *about*, who could never be named by
    any tier because no photograph of them was ever fetched.
    """

    def test_the_cap_reaches_past_the_billed_leads(self):
        from lfvqa.identity import bank

        # 60 covers 99.2% of measured question holders; 20 covered 90.3%.
        assert bank.MAX_CAST >= 60

    def test_the_cap_is_part_of_the_bank_version(self):
        # A bank is cached per film. Without the cap in the version, raising it
        # leaves every existing bank at the old depth and the corpus is built
        # from two different reference sets with nothing recording the split.
        from lfvqa.identity import bank

        assert str(bank.MAX_CAST) in bank.VERSION

    def test_the_prompt_roster_is_a_separate_shorter_limit(self):
        # Not the same number and should not be: MAX_ROSTER is a list of names
        # READ TO A MODEL, where length invites reaching for a name it has no
        # evidence for. MAX_CAST is a set of photographs matched by cosine,
        # where an extra candidate can only win by beating everyone else.
        from lfvqa.baselines.captions import identity as ident
        from lfvqa.identity import bank

        assert ident.MAX_ROSTER < bank.MAX_CAST

    def test_the_roster_stage_fetches_exactly_what_the_bank_will_ask_for(self):
        # Fetching fewer would leave the bank reaching for the network from
        # inside a GPU job; fetching more would download pictures nothing embeds.
        from lfvqa.dataset.characters import rosters
        from lfvqa.identity import bank

        assert rosters.MAX_CAST == bank.MAX_CAST
        assert rosters.GALLERY == bank.GALLERY_IMAGES
