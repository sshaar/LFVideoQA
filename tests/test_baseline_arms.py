"""Standing guard over the two defects that invalidated every baseline number.

Both were silent. Neither raised, neither produced a malformed file, and both
reported as "the baseline is weak" — which is the most expensive kind of bug in a
benchmark, because the wrong conclusion is the deliverable.

1. ``prompts.question_id`` was ``film|q_type|draft_index``. That is a *bucket*:
   699 corpus questions collapse into 211 of them, so 488 questions (70%) were
   never asked at all — they replayed the cached answer to a different question in
   the same bucket, which was then graded against their own rubric.

2. Two arms could share an answer cache key. The Batch-API path assembled the
   cache tag without the identity tier, so every hosted arm above ``none``
   addressed ``none``'s entries and "comparing the tiers" compared one run to
   itself.
"""

from __future__ import annotations

import pytest

from lfvqa.baselines import arms as arms_mod
from lfvqa.baselines.arms import SOURCES, Arm
from lfvqa.baselines.captions.identity import TIERS
from lfvqa.baselines.textqa import prompts


class TestQuestionIdIsUnique:
    BUCKET = {"film_id": "challengers-2024", "q_type": "Q4", "draft_index": 0}

    def test_two_questions_in_one_bucket_get_different_ids(self):
        a = prompts.question_id({**self.BUCKET, "question": "Who knows Art lost?"})
        b = prompts.question_id({**self.BUCKET, "question": "Who knows Tashi left?"})
        assert a != b

    def test_the_same_question_gets_the_same_id(self):
        """The id is a cache key; a re-run has to hit, or every replay re-bills."""
        a = prompts.question_id({**self.BUCKET, "question": "Who knows Art lost?"})
        b = prompts.question_id({**self.BUCKET, "question": "Who knows Art lost?"})
        assert a == b

    def test_whitespace_and_case_do_not_change_the_id(self):
        """Matches score.rubric_key's normalisation, so the answer cache and the
        rubric join agree on what "the same question" is."""
        a = prompts.question_id({**self.BUCKET, "question": "Who  knows Art lost?"})
        b = prompts.question_id({**self.BUCKET, "question": "who knows art lost?\n"})
        assert a == b

    def test_the_id_still_carries_the_readable_axes(self):
        """A cache key has to stay greppable by film and question type."""
        qid = prompts.question_id({**self.BUCKET, "question": "Who knows Art lost?"})
        assert qid.startswith("challengers-2024|Q4|0|")

    def test_the_corpus_has_no_id_collisions(self):
        """The regression itself, over the real question set when it is present."""
        import json

        from lfvqa import paths
        src = paths.ANSWERS_DIR / "answers.jsonl"
        if not src.exists():
            pytest.skip("no answers.jsonl in this checkout")
        rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
        ids = {prompts.question_id(r) for r in rows}
        questions = {(r.get("film_id"), " ".join(str(r.get("question")).split()).lower())
                     for r in rows}
        assert len(ids) == len(questions), (
            f"{len(questions) - len(ids)} question(s) share an id; each one would "
            f"replay another question's answer")


class TestArmsAreAddressableAndDistinct:
    def test_every_source_is_its_own_arm(self):
        seen = {Arm(source=s, captioner="c", answerer="a").id for s in SOURCES}
        assert len(seen) == len(SOURCES)

    def test_every_source_is_its_own_cache_namespace(self):
        seen = {Arm(source=s, captioner="c", answerer="a").cache_tag() for s in SOURCES}
        assert len(seen) == len(SOURCES)

    def test_the_subtitle_sources_carry_no_captioner_in_their_name(self):
        """There is no captioner in an srt arm, and spelling one would claim a
        distinction that does not exist — two 'different' srt arms that are the
        same document."""
        a = Arm(source="srt", captioner="qwen3.6-27b", answerer="x")
        b = Arm(source="srt", captioner="internvl3.5-8b", answerer="x")
        assert a.id == b.id == "srt.x"

    def test_a_vlm_arm_names_every_axis(self):
        arm = Arm(source="vlm", strategy="uniform", mode="video",
                  captioner="qwen3.5-4b", identity="faces", answerer="qwen3.5-27b")
        assert arm.id == "vlm.uniform.video.qwen3.5-4b.faces.qwen3.5-27b"

    def test_changing_only_the_answerer_keeps_the_transcript_id(self):
        """The cross-answerer slice depends on one transcript being addressable
        independently of who reads it — otherwise it is re-captioned per reader."""
        base = Arm(source="vlm", captioner="c", identity="faces")
        assert base.transcript_id == base.with_answerer("other").transcript_id
        assert base.id != base.with_answerer("other").id

    def test_an_unknown_source_is_refused_at_construction(self):
        with pytest.raises(ValueError):
            Arm(source="vlm+telepathy")

    def test_transcript_arms_collapses_readers(self):
        readers = ["a", "b", "c"]
        got = arms_mod.transcript_arms(arms_mod.answerer_slice(readers))
        assert len(got) == 1


class TestUpperBoundsAreLabelled:
    """Arms that read the screenplay are not fair baselines, and a table that
    ranks them beside the fair ones reports an upper bound as a result."""

    def test_speaker_sources_are_flagged(self):
        assert Arm(source="srt-speaker").reads_script
        assert Arm(source="vlm+srt-speaker").reads_script

    def test_the_screenplay_identity_tiers_are_flagged(self):
        assert Arm(source="vlm", identity="speakers").reads_script
        assert Arm(source="vlm", identity="dialogue").reads_script

    def test_the_video_only_ladder_is_not_flagged(self):
        """`roster` and `faces` ask the film, not the screenplay, so they are fair
        arms — that is the whole reason they exist."""
        for tier in ("none", "free", "roster", "faces"):
            assert not Arm(source="vlm", identity=tier).reads_script

    def test_the_screenplay_source_is_flagged(self):
        """`script` reads the whole screenplay — the strongest upper bound there
        is, and the one most tempting to report as a baseline because it needs no
        GPU and lands in the same table as `srt`."""
        arm = Arm(source="script")
        assert arm.reads_script
        assert not arm.needs_vlm          # no captioner, no mode, no identity
        assert arm.transcript_id == "script"
        # The id names the reader and nothing else: no captioner or identity tier
        # to spell, because neither is in the path.
        assert Arm(source="script", answerer="qwen3.6-35b-a3b").id == "script.qwen3.6-35b-a3b"

    def test_the_scene_summary_source_is_flagged(self):
        """A summary OF the screenplay is still the screenplay: a model watching
        the film has neither."""
        arm = Arm(source="script-summary")
        assert arm.reads_script
        assert not arm.needs_vlm
        assert arm.transcript_id == "script-summary"
        # Distinct from the full-text arm, or the two would share a directory and
        # the compression ablation would compare a run to itself.
        assert arm.id != Arm(source="script").id

    def test_the_subtitle_floor_is_not_flagged(self):
        """Subtitles ship with the film; only the speaker labels are ours."""
        assert not Arm(source="srt").reads_script


class TestMatrixSlices:
    def test_the_ladder_covers_every_tier(self):
        got = {a.identity for a in arms_mod.identity_slice(TIERS)}
        assert got == set(TIERS)

    def test_the_captioner_slice_follows_each_models_modality(self):
        """vLLM DROPS a modality the model has no encoder for, so an image-only
        checkpoint sent video produces captions of nothing at all — and the run
        completes, which is the problem."""
        from lfvqa.baselines import models
        for arm in arms_mod.captioner_slice(list(models.REGISTRY)):
            assert arm.mode == ("video" if models.resolve(arm.captioner).video
                                else "keyframes")

    def test_the_self_answerer_reads_its_own_transcript(self):
        arms = arms_mod.captioner_slice(["qwen3.5-4b"])
        assert arms[0].answerer == "qwen3.5-4b" == arms[0].captioner

    def test_slices_overlap_at_their_pivots_rather_than_duplicating(self):
        """Overlap is what makes four slices one comparable table; duplication is
        what makes them four runs of the same arm."""
        matrix = arms_mod.dedupe(
            arms_mod.source_slice() + arms_mod.identity_slice(TIERS)
            + arms_mod.captioner_slice([arms_mod.PRIMARY_CAPTIONER]))
        assert len({a.id for a in matrix}) == len(matrix)


class TestAModelHasOneCacheNamespace:
    """A registry key and its HF id are the same model and must address one cache.

    Found by auditing the cache on disk: `cache_tag` slugged whatever string it was
    handed while `transcript_id` slugged the resolved checkpoint. The two agree for
    Qwen and disagree for InternVL and Keye, so `--answer-model internvl3.5-8b` and
    `--answer-model OpenGVLab/InternVL3_5-8B` produced ONE arm directory and TWO
    namespaces — the second spelling silently recomputed every answer and overwrote
    the first's file.
    """

    ALIASES = [("internvl3.5-8b", "OpenGVLab/InternVL3_5-8B"),
               ("keye-vl-1.5-8b", "Kwai-Keye/Keye-VL-1_5-8B"),
               ("qwen3.6-27b", "Qwen/Qwen3.6-27B")]

    def test_alias_and_hf_id_share_one_answer_namespace(self):
        for key, hf in self.ALIASES:
            a = Arm(source="vlm", captioner="c", answerer=key)
            b = Arm(source="vlm", captioner="c", answerer=hf)
            assert a.cache_tag() == b.cache_tag(), f"{key} and {hf} disagree"

    def test_alias_and_hf_id_share_one_arm_directory(self):
        for key, hf in self.ALIASES:
            assert (Arm(source="vlm", captioner=key, answerer="x").id
                    == Arm(source="vlm", captioner=hf, answerer="x").id)

    def test_the_directory_and_the_namespace_agree_on_the_model(self):
        """If the id says one spelling and the key says another, a human reading the
        cache cannot tell which arm wrote an entry."""
        for key, _hf in self.ALIASES:
            arm = Arm(source="vlm", captioner=key, answerer=key)
            assert arm.cache_tag().split(":")[0] in arm.id

    def test_distinct_models_still_get_distinct_namespaces(self):
        tags = {Arm(source="vlm", captioner="c", answerer=m).cache_tag()
                for m, _ in self.ALIASES}
        assert len(tags) == len(self.ALIASES)
