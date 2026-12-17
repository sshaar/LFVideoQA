"""The face spine, from a track to the table the captioner reads.

No model runs here. Every test builds embeddings by hand, because what is being
checked is the *logic* — when a track is allowed to grow, when two clusters are
one person, when a name may be committed — and putting a real detector in the
loop would make these tests slow, machine-dependent and unable to express the
adversarial cases (two people in overlapping boxes, a cluster near everything)
that the thresholds exist for.

The one thing deliberately not tested here is the engine itself. Whether
``buffalo_l`` embeds a given face well is a property of the model, not of this
repo, and asserting it would be asserting a downloaded artifact.
"""

from __future__ import annotations

import numpy as np
import pytest

from lfvqa.baselines.schemas import Segment
from lfvqa.identity import cluster as cluster_mod
from lfvqa.identity import engine, name as name_mod, project, track
from lfvqa.identity.bank import Bank, Template
from lfvqa.identity.detect import Detection
from lfvqa.identity.schema import Appearance


def person(seed: int, jitter: float = 0.0) -> np.ndarray:
    """A unit embedding for a made-up person, optionally perturbed.

    Distinct seeds give near-orthogonal vectors in 512 dimensions, which is what
    real face embeddings of different people look like — the three challengers
    leads score +0.010, -0.026 and +0.028 against each other.
    """
    rng = np.random.default_rng(seed)
    v = rng.normal(size=512).astype(np.float32)
    if jitter:
        v = v + rng.normal(size=512).astype(np.float32) * jitter
    return engine.l2(v)


def detection(t: float, bbox, emb, shot: int = 0, frame: int = 0) -> Detection:
    return Detection(t=t, frame=frame, bbox=bbox, det_score=0.9, embedding=emb,
                     frame_w=1280, frame_h=692, shot=shot)


def walk(seed: int, n: int, *, t0: float = 0.0, shot: int = 0, step: float = 1 / 3,
         x0: int = 100, jitter: float = 0.15):
    """One person drifting across ``n`` frames of one shot."""
    return [detection(t0 + i * step, (x0 + 2 * i, 100, 120, 160),
                      person(seed, jitter), shot=shot, frame=i)
            for i in range(n)]


# --------------------------------------------------------------------------- #
# engine
# --------------------------------------------------------------------------- #

class TestEngine:
    def test_similarity_is_a_plain_cosine_on_unit_vectors(self):
        a = person(1)
        assert engine.similarity(a, a) == pytest.approx(1.0, abs=1e-5)

    def test_two_made_up_people_are_near_orthogonal(self):
        """The premise every threshold in the package rests on."""
        assert abs(engine.similarity(person(1), person(2))) < 0.15

    def test_pooling_a_noisy_set_moves_towards_the_true_vector(self):
        """Why the spine pools at all: the mean of many views beats any one view."""
        truth = person(7)
        # One generator, forty independent draws. Seeding per view with the same
        # seeds `person` uses would make one view's noise the truth vector itself.
        rng = np.random.default_rng(1234)
        views = [engine.l2(truth + rng.normal(size=512).astype(np.float32) * 0.8)
                 for _ in range(40)]
        pooled = engine.pool(views)
        assert engine.similarity(pooled, truth) > max(
            engine.similarity(v, truth) for v in views)

    def test_pooling_nothing_is_an_error_not_a_zero_vector(self):
        with pytest.raises(ValueError):
            engine.pool([])


# --------------------------------------------------------------------------- #
# bank
# --------------------------------------------------------------------------- #

def small_bank() -> Bank:
    b = Bank(film="test-film")
    b.templates = [Template("Ada", person(1), "headshot"),
                   Template("Bo", person(2), "headshot")]
    return b


class TestBank:
    def test_a_clear_match_is_named(self):
        name, top, _runner = small_bank().best(person(1, jitter=0.3))
        assert name == "Ada"
        assert top >= engine.SAME_PERSON

    def test_a_stranger_is_not_named(self):
        name, top, _ = small_bank().best(person(99))
        assert name is None
        assert top < engine.SAME_PERSON

    def test_the_score_is_returned_even_when_it_is_rejected(self):
        """'rejected at 0.39' and 'rejected at 0.01' are different facts."""
        _name, top, _ = small_bank().best(person(99))
        assert top != 0.0

    def test_a_tie_between_two_cast_members_is_refused(self):
        """The margin, which the single-threshold version did not have. A
        confident coin flip between two characters is worse than no name."""
        b = small_bank()
        tie = engine.l2(person(1) + person(2))       # equidistant by construction
        name, top, runner = b.best(tie, threshold=0.0, margin=engine.MATCH_MARGIN)
        assert name is None
        assert top - runner < engine.MATCH_MARGIN

    def test_max_over_templates_beats_a_single_template(self):
        """Why several photographs per character are worth having."""
        b = Bank(film="f")
        query = person(1, jitter=0.9)
        b.templates = [Template("Ada", person(1), "headshot")]
        one = b.score(query)["Ada"]
        b.templates.append(Template("Ada", engine.l2(query + person(1)), "gallery"))
        assert b.score(query)["Ada"] > one

    def test_in_film_templates_are_capped(self):
        """The bank stays a reference; it does not become a copy of the cluster it
        came from, which would make the naming decision circular."""
        b = small_bank()
        added = b.add_in_film("Ada", [person(i) for i in range(50)])
        assert added <= 5
        assert len(b.templates_for("Ada")) == 1 + added


# --------------------------------------------------------------------------- #
# track
# --------------------------------------------------------------------------- #

class TestTrack:
    def test_iou_of_a_box_with_itself_is_one(self):
        assert track.iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)

    def test_disjoint_boxes_do_not_overlap(self):
        assert track.iou((0, 0, 10, 10), (50, 50, 10, 10)) == 0.0

    def test_one_person_walking_becomes_one_track(self):
        tracks = track.build(walk(1, 12))
        assert len(tracks) == 1
        assert len(tracks[0]) == 12

    def test_a_cut_ends_a_track(self):
        """Association across a cut hands one person's identity to whoever the
        next shot frames in the same place."""
        dets = walk(1, 6, shot=0) + walk(1, 6, t0=2.0, shot=1)
        tracks = track.build(dets)
        assert len(tracks) == 2
        assert {t.shot for t in tracks} == {0, 1}

    def test_two_people_in_overlapping_boxes_stay_apart(self):
        """IoU alone would swap them; the embedding gate is what refuses it."""
        dets = []
        for i in range(8):
            dets.append(detection(i / 3, (100 + 2 * i, 100, 120, 160), person(1, 0.1),
                                  frame=i))
            dets.append(detection(i / 3, (110 + 2 * i, 100, 120, 160), person(2, 0.1),
                                  frame=i))
        tracks = track.build(dets)
        assert len(tracks) == 2
        assert engine.similarity(tracks[0].embedding, tracks[1].embedding) < 0.3

    def test_a_glimpse_is_dropped(self):
        """Two detections pool to something barely better than one face, and
        letting those into the clustering is what fills it with junk."""
        assert track.build(walk(1, 2)) == []

    def test_a_track_of_one_person_is_cohesive(self):
        assert track.build(walk(1, 10))[0].cohesion > 0.7

    def test_the_pooled_embedding_favours_the_close_up(self):
        """A big face is a better look at a person than a small one, so an
        unweighted mean lets a run of distant frames drown out the close-up that
        actually identifies them."""
        truth, wrong = person(1), person(2)
        tr = track.Track(track_id=0, shot=0)
        for i in range(9):                    # many small, badly-embedded frames
            tr.add(detection(i / 3, (0, 0, 20, 20), wrong, frame=i))
        tr.add(detection(3.0, (0, 0, 600, 600), truth, frame=9))   # one close-up
        weighted = engine.similarity(tr.embedding, truth)
        flat = engine.similarity(
            engine.pool([d.embedding for d in tr.detections]), truth)
        assert weighted > flat


# --------------------------------------------------------------------------- #
# cluster
# --------------------------------------------------------------------------- #

def tracks_for(seed: int, groups: int, per: int, shot0: int = 0):
    out = []
    for g in range(groups):
        out.extend(track.build(walk(seed, per, t0=100.0 * (shot0 + g),
                                    shot=shot0 + g)))
    return out


class TestCluster:
    def test_one_person_across_many_shots_is_one_cluster(self):
        clusters = cluster_mod.build(tracks_for(1, 6, 8))
        assert len(clusters) == 1
        assert len(clusters[0].tracks) == 6

    def test_two_people_stay_two_clusters(self):
        clusters = cluster_mod.build(tracks_for(1, 4, 8) + tracks_for(2, 4, 8, shot0=10))
        assert len(clusters) == 2

    def test_a_small_cluster_is_not_nameable(self):
        """A cluster of two tracks is a passer-by, not evidence about a film."""
        small = cluster_mod.build(tracks_for(1, 2, 4))[0]
        assert not small.nameable

    def test_an_anonymous_cluster_gets_a_stable_id_not_a_name(self):
        c = cluster_mod.build(tracks_for(1, 5, 8))[0]
        assert c.name is None
        assert c.label == f"anon_{c.cluster_id}"

    def test_clusters_are_ordered_by_how_much_was_seen(self):
        clusters = cluster_mod.build(tracks_for(1, 6, 10) + tracks_for(2, 2, 4, shot0=20))
        assert clusters[0].observations >= clusters[-1].observations
        assert [c.cluster_id for c in clusters] == list(range(len(clusters)))


# --------------------------------------------------------------------------- #
# name
# --------------------------------------------------------------------------- #

class TestName:
    def test_a_recognised_cluster_takes_the_cast_name(self):
        clusters = cluster_mod.build(tracks_for(1, 6, 8))
        assert name_mod.bind(clusters, small_bank()) == 1
        assert clusters[0].name == "Ada"

    def test_an_unrecognised_cluster_is_left_anonymous(self):
        clusters = cluster_mod.build(tracks_for(42, 6, 8))
        assert name_mod.bind(clusters, small_bank()) == 0
        assert clusters[0].name is None

    def test_no_bank_means_no_names_rather_than_a_crash(self):
        """poker-face has no character bank at all, and every stage has to survive
        that rather than take the corpus down with it."""
        clusters = cluster_mod.build(tracks_for(1, 6, 8))
        assert name_mod.bind(clusters, Bank(film="f")) == 0

    def test_two_clusters_with_one_name_are_merged_not_dropped(self):
        """Dropping the smaller one throws away every observation in it."""
        a = cluster_mod.build(tracks_for(1, 6, 10))[0]
        b = cluster_mod.build(tracks_for(1, 4, 5, shot0=50))[0]
        a.name = b.name = "Ada"
        a.cluster_id, b.cluster_id = 0, 1
        out = name_mod.unify([a, b])
        assert len(out) == 1
        assert out[0].observations == 60 + 20

    def test_in_film_templates_are_promoted_from_named_clusters_only(self):
        clusters = cluster_mod.build(tracks_for(1, 6, 8))
        bank = small_bank()
        name_mod.bind(clusters, bank)
        assert name_mod.promote(clusters, bank) > 0
        assert all(t.character == "Ada" for t in bank.templates if t.kind == "in-film")


# --------------------------------------------------------------------------- #
# project
# --------------------------------------------------------------------------- #

def segments(n: int, span: float = 10.0):
    return [Segment(segment_id=f"seg_{i:05d}", index=i, t_start=i * span,
                    t_end=(i + 1) * span, strategy="uniform") for i in range(n)]


class TestProject:
    def test_a_person_lands_in_the_segments_they_were_seen_in(self):
        segs = segments(4)
        clusters = cluster_mod.build(track.build(walk(1, 12, t0=10.0)))
        clusters[0].name = "Ada"
        rows = project.appearances(clusters, segs, {s.segment_id: 30 for s in segs})
        assert {r.segment_id for r in rows} == {"seg_00001"}
        assert rows[0].label == "Ada" and rows[0].named

    def test_every_segment_gets_a_row_even_the_empty_ones(self):
        """A missing row and an empty row are different claims — 'never looked'
        against 'looked and found no one'."""
        segs = segments(5)
        table = project.identified([], segs, scores={}, model="m",
                                   strategy="uniform", mode="video", smoothed=False)
        assert len(table) == 5
        assert all(r.names == [] for r in table)

    def test_a_one_segment_hole_is_filled(self):
        segs = segments(3)
        rows = [Appearance(segment_id="seg_00000", t_start=0, t_end=10, label="Ada",
                           named=True, cluster_id=0, frames=9, frames_total=30,
                           max_height=0.3, mean_height=0.2, t_first=0, t_last=9),
                Appearance(segment_id="seg_00002", t_start=20, t_end=30, label="Ada",
                           named=True, cluster_id=0, frames=9, frames_total=30,
                           max_height=0.3, mean_height=0.2, t_first=20, t_last=29)]
        assert project.smooth(rows, segs) == 1
        assert {r.segment_id for r in rows} == {"seg_00000", "seg_00001", "seg_00002"}

    def test_a_filled_row_does_not_claim_a_detection(self):
        """Inferred presence and measured presence have to stay distinguishable."""
        segs = segments(3)
        rows = [Appearance(segment_id="seg_00000", t_start=0, t_end=10, label="Ada",
                           named=True, cluster_id=0, frames=9, frames_total=30,
                           max_height=0.3, mean_height=0.2, t_first=0, t_last=9),
                Appearance(segment_id="seg_00002", t_start=20, t_end=30, label="Ada",
                           named=True, cluster_id=0, frames=9, frames_total=30,
                           max_height=0.3, mean_height=0.2, t_first=20, t_last=29)]
        project.smooth(rows, segs)
        filled = [r for r in rows if r.segment_id == "seg_00001"][0]
        assert filled.frames == 0 and filled.visibility == 0.0

    def test_a_two_segment_gap_is_not_filled(self):
        """One hole is a detector blink; two is a person who left the room."""
        segs = segments(4)
        rows = [Appearance(segment_id="seg_00000", t_start=0, t_end=10, label="Ada",
                           named=True, cluster_id=0, frames=9, frames_total=30,
                           max_height=0.3, mean_height=0.2, t_first=0, t_last=9),
                Appearance(segment_id="seg_00003", t_start=30, t_end=40, label="Ada",
                           named=True, cluster_id=0, frames=9, frames_total=30,
                           max_height=0.3, mean_height=0.2, t_first=30, t_last=39)]
        assert project.smooth(rows, segs) == 0

    def test_anonymous_people_are_reported_apart_from_named_ones(self):
        segs = segments(1)
        rows = [Appearance(segment_id="seg_00000", t_start=0, t_end=10, label="Ada",
                           named=True, cluster_id=0, frames=20, frames_total=30,
                           max_height=0.4, mean_height=0.3, t_first=0, t_last=9),
                Appearance(segment_id="seg_00000", t_start=0, t_end=10, label="anon_3",
                           named=False, cluster_id=3, frames=5, frames_total=30,
                           max_height=0.1, mean_height=0.1, t_first=1, t_last=4)]
        table = project.identified(rows, segs, scores={0: 0.61}, model="m",
                                   strategy="uniform", mode="video", smoothed=False)
        assert table[0].names == ["Ada"]
        assert table[0].anon == ["anon_3"]
        assert table[0].scores == [0.61]

    def test_visibility_cannot_exceed_one(self):
        """Counting detections rather than distinct frames let a tracking error
        report a person as more than fully present: two boxes in one frame are one
        person seen once, not twice."""
        segs = segments(1)
        c = cluster_mod.Cluster(cluster_id=0)
        for i in range(4):                       # enough tracks to clear the floors
            tr = track.Track(track_id=i, shot=i)
            for j in range(4):
                t = i + j / 3
                tr.add(detection(t, (0, 0, 100, 100), person(1, 0.1)))
                tr.add(detection(t, (200, 0, 100, 100), person(1, 0.1)))
            c.add(tr)
        rows = project.appearances([c], segs, {"seg_00000": 30})
        assert rows and all(r.visibility <= 1.0 for r in rows)

    def test_a_face_seen_once_is_not_given_an_anonymous_id(self):
        """`anon_7` says a recurring person is present. A cluster of one short
        track is a detector firing once, and reporting it as a person is a claim
        about the film that nothing supports."""
        segs = segments(1)
        c = cluster_mod.Cluster(cluster_id=0)
        tr = track.Track(track_id=0, shot=0)
        for j in range(3):
            tr.add(detection(j / 3, (0, 0, 100, 100), person(5)))
        c.add(tr)
        assert not c.nameable
        assert project.appearances([c], segs, {"seg_00000": 30}) == []
