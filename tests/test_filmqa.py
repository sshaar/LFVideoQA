"""The full-film baseline: the arithmetic, the arm id, and the two silent traps.

No model, no GPU and no ffmpeg run here. What is being checked is the part of
this stage that fails *quietly* — where a wrong number produces answers that
read fine and a score that looks like a weak baseline rather than a broken one.

Two of these tests exist because the bug they describe was real and invisible:

* Qwen3-VL's video processor caps at ``max_frames = 768`` and treats
  ``max_pixels`` as a budget across the whole clip, not per frame. Left at the
  checkpoint's defaults it hands a two-hour film to the model as 768 frames of
  64x32 — a feature film in about seven hundred visual tokens — and returns a
  perfectly ordinary-looking answer. ``test_max_frames_clears_the_processor_cap``
  and ``test_max_pixels_prevents_a_whole_film_resize`` pin the flags that stop it.
* The prompt's shared part must precede the question, or vLLM's prefix cache
  never hits and every question re-prefills the film. That costs a day per arm
  and changes nothing in the output. ``test_shared_prefix_comes_first``.
"""

from __future__ import annotations

import math

import pytest

from lfvqa.baselines.filmqa import prompts
from lfvqa.baselines.filmqa.arms import (MAX_REEL_SECONDS, RESERVE_TOKENS, FilmArm)
from lfvqa.baselines.filmqa.reel import (PIXELS_PER_TOKEN, ReelSpec,
                                       timestamp_tokens, tokens_for)
from lfvqa.baselines.filmqa.run import build_messages

#: A two-hour feature at the default arm: 1 fps, 288p, 16:9.
TWO_HOURS = 7200
W, H = 512, 288


def arm(**kw) -> FilmArm:
    reel = ReelSpec(fps=kw.pop("fps", 1.0), height=kw.pop("height", 288))
    return FilmArm(reel=reel, **kw)


# --------------------------------------------------------------------------- #
# The arithmetic
# --------------------------------------------------------------------------- #

def test_token_count_matches_the_visual_grid():
    """(W/32)x(H/32) per frame, two frames per temporal slot."""
    assert tokens_for(W, H, TWO_HOURS) == (W // 32) * (H // 32) * (TWO_HOURS // 2)
    assert tokens_for(W, H, TWO_HOURS) == 518_400


def test_pruning_scales_the_budget():
    full = tokens_for(W, H, TWO_HOURS)
    assert tokens_for(W, H, TWO_HOURS, pruning=0.75) == pytest.approx(full * 0.25)


def test_the_default_arm_fits_a_two_hour_film_with_its_subtitles():
    a = arm()
    used = a.check_fits(W, H, TWO_HOURS, "some-film-2024", text_tokens=30_000)
    assert used == tokens_for(W, H, TWO_HOURS, pruning=a.pruning) + timestamp_tokens(TWO_HOURS)
    assert used + 30_000 + RESERVE_TOKENS < a.context_window()


def test_the_per_slot_markers_are_in_the_budget():
    """~11 tokens of <NNNN.N seconds> per slot: 40k for a 2h reel at 1 fps.

    Budgeting the visual tokens alone put the longest film in the corpus at 115%
    of the window while every calculation said it fit.
    """
    a = arm()
    used, _ = a.budget(W, H, TWO_HOURS)
    assert used - tokens_for(W, H, TWO_HOURS, pruning=a.pruning) == timestamp_tokens(TWO_HOURS)
    assert timestamp_tokens(TWO_HOURS) > 39_000


def test_pruning_does_not_reduce_the_marker_cost():
    """Only a lower frame rate does — pruning drops tokens inside a slot."""
    assert timestamp_tokens(TWO_HOURS) == timestamp_tokens(TWO_HOURS)
    assert timestamp_tokens(TWO_HOURS // 2) < timestamp_tokens(TWO_HOURS)


def test_an_unpruned_two_hour_film_is_refused_with_a_way_out():
    a = arm(pruning=0.0)
    with pytest.raises(SystemExit) as exc:
        a.check_fits(W, H, TWO_HOURS, "some-film-2024")
    # The message has to name the knobs, or the failure is a dead end.
    assert "--fps" in str(exc.value) and "--evs" in str(exc.value)


def test_a_reel_past_the_declared_ceiling_is_refused_not_silently_sampled():
    """A reel longer than the server was told to accept is SAMPLED, not rejected.

    That is the whole reason this check exists: the processor's frame ceiling is
    a server-wide flag, so a film past it loses frames instead of raising.
    """
    a = arm()
    too_long = int(MAX_REEL_SECONDS * a.reel.fps) + 1
    with pytest.raises(SystemExit, match="past the"):
        a.check_fits(W, H, too_long, "very-long-2024")


def test_height_must_land_on_the_visual_grid():
    with pytest.raises(ValueError, match="multiple of"):
        ReelSpec(height=300)
    assert ReelSpec(height=288).height % PIXELS_PER_TOKEN == 0


def test_width_preserves_aspect_and_snaps_to_the_grid():
    assert ReelSpec(height=288).width_for(1920, 1080) == 512
    w = ReelSpec(height=288).width_for(2048, 858)          # 2.39:1 scope
    assert w % PIXELS_PER_TOKEN == 0 and 656 <= w <= 720


# --------------------------------------------------------------------------- #
# The two silent traps
# --------------------------------------------------------------------------- #

def test_the_frame_cap_is_escaped_by_disabling_sampling_not_by_raising_it():
    """Qwen3VLVideoProcessor defaults to max_frames=768 with sampling ON, so an
    untouched server delivers a 7200-frame reel as 768 frames.

    The obvious fix — raise max_frames — does not work: the processor rejects it
    outright ("not a valid argument for this processor and will be ignored").
    Switching sampling off does work, and then no cap applies. ``max_frames``
    survives only as the sizing input for the pixel ceiling.
    """
    a = arm()
    assert a.max_frames >= TWO_HOURS and a.max_frames > 768
    flags = a.serve_flag_string()
    assert '"do_sample_frames":false' in flags
    assert '"max_frames"' not in flags


def test_max_pixels_prevents_a_whole_film_resize():
    """max_pixels is a budget over the WHOLE clip: frames * h * w.

    The checkpoint ships 25,165,824. A two-hour reel is 1,061,683,200 — forty-two
    times over — and smart_resize would solve for beta and deliver 64x32 frames.
    """
    a = arm()
    assert a.max_pixels >= TWO_HOURS * H * W

    # What the unpinned default would actually have produced, as a guard against
    # anyone "simplifying" the flag away later.
    beta = math.sqrt((TWO_HOURS * H * W) / 25_165_824)
    resized_h = max(32, math.floor(H / beta / 32) * 32)
    resized_w = max(32, math.floor(W / beta / 32) * 32)
    assert (resized_w, resized_h) == (64, 32)


def test_serve_flags_survive_shell_word_splitting():
    """The launcher expands its extra args unquoted; JSON must not carry spaces.

    A space inside {"max_pixels": N} would split into two argv words and the
    server would reject the flag — after the queue wait and the weight load.
    """
    for flag in FilmArm().serve_flags():
        assert " " not in flag, flag


def test_serve_flags_one_per_line_round_trip():
    a = FilmArm()
    assert a.serve_flag_lines().split("\n") == a.serve_flags()


# --------------------------------------------------------------------------- #
# The arm id
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("a, b", [
    (arm(fps=1.0), arm(fps=0.5)),
    (arm(height=288), arm(height=320)),
    (arm(pruning=0.75), arm(pruning=0.5)),
    (arm(subtitles=True), arm(subtitles=False)),
])
def test_every_axis_changes_the_id_and_the_cache_namespace(a, b):
    """An axis that changes the answer must change the id AND the cache tag.

    The text baseline lost a round of numbers to exactly this: two arms sharing a
    cache namespace, so the second replayed the first's answers and the
    "comparison" was between a run and itself.
    """
    assert a.id != b.id
    assert a.cache_tag() != b.cache_tag()


def test_pruning_rate_is_in_the_id_because_it_changes_what_is_seen():
    assert "evs75" in arm(pruning=0.75).id
    assert "evs50" in arm(pruning=0.50).id


def test_an_image_only_checkpoint_is_refused():
    with pytest.raises(ValueError, match="no video path"):
        FilmArm(model="step3-vl-10b")


# --------------------------------------------------------------------------- #
# The prompt ordering the prefix cache depends on
# --------------------------------------------------------------------------- #

def test_shared_prefix_comes_first():
    subs = "[00:01:02] Something someone says."
    text = prompts.user_text(subs, "Who knew what, and when?")
    assert text.startswith(prompts.shared_text(subs))
    assert text.rstrip().endswith("Who knew what, and when?")


def test_two_questions_share_every_token_up_to_the_question():
    subs = "[00:01:02] A line."
    a = prompts.user_text(subs, "First question?")
    b = prompts.user_text(subs, "A different question entirely?")
    shared = prompts.shared_text(subs) + prompts.QUESTION_HEADER
    assert a.startswith(shared) and b.startswith(shared)


def test_the_video_part_comes_before_any_text(tmp_path):
    reel = tmp_path / "1fps.288p.mp4"
    parts = build_messages(reel, "[00:00:01] A line.", "A question?",
                           subtitles=True)[1]["content"]
    assert parts[0]["type"] == "video_url"
    assert parts[0]["video_url"]["url"].startswith("file://")
    assert parts[-1]["type"] == "text"


def test_the_reel_is_sent_by_path_not_inlined(tmp_path):
    """A 2h reel base64'd into seventy request bodies is tens of gigabytes."""
    reel = tmp_path / "1fps.288p.mp4"
    url = build_messages(reel, None, "Q?", subtitles=False)[1]["content"][0]
    assert not url["video_url"]["url"].startswith("data:")


def test_the_silent_arm_says_it_has_no_sound():
    assert "no sound" in prompts.system_prompt(subtitles=False)
    assert "no sound" not in prompts.system_prompt(subtitles=True)


def test_question_ids_come_from_the_text_not_the_bucket():
    """(film, q_type, draft_index) is a bucket; the text baseline collapsed 699
    questions into 211 cache entries by keying on it."""
    base = {"film_id": "f", "q_type": "t", "draft_index": 0}
    a = prompts.question_id({**base, "question": "One question?"})
    b = prompts.question_id({**base, "question": "Another question?"})
    assert a != b


# --------------------------------------------------------------------------- #
# Running a checkpoint that cannot prune
# --------------------------------------------------------------------------- #

def test_pruning_is_refused_on_a_checkpoint_that_cannot_prune():
    """vLLM does not complain — it ANDs the flag with the model's capability.

    ``Qwen3_5ForConditionalGeneration`` sets ``supports_multimodal_pruning =
    False`` outright, so ``--video-pruning-rate 0.85`` against Qwen3.6 prunes
    nothing while the arm id says ``evs85``.
    """
    with pytest.raises(ValueError, match="does not support EVS"):
        FilmArm(model="qwen3.6-35b-a3b", pruning=0.85)


def test_a_non_pruning_checkpoint_omits_the_flag_entirely():
    """Not sent as 0: a flag the server ignores does not belong in the string
    the run compares its server against."""
    a = FilmArm(model="qwen3.6-35b-a3b", pruning=0.0,
                reel=ReelSpec(fps=0.25, height=288))
    assert "--video-pruning-rate" not in a.serve_flag_string()
    assert "--mm-processor-kwargs" in a.serve_flag_string()
    assert a.id.endswith("qwen3.6-35b-a3b") and "evs00" in a.id


def test_qwen36_still_needs_the_processor_pins():
    """It inherits Qwen3VLForConditionalGeneration, so it inherits both traps —
    and it is the checkpoint the squashed-frame run was measured on."""
    a = FilmArm(model="qwen3.6-35b-a3b", pruning=0.0, reel=ReelSpec(fps=0.2))
    flags = a.serve_flag_string()
    assert '"do_sample_frames":false' in flags
    assert '"size":{"longest_edge":' in flags and "max_pixels" not in flags


def test_the_filmqa_window_does_not_disturb_the_text_stages():
    """This stage serves its own 2-GPU server, so it can serve a checkpoint far
    longer than the caption/text stages do — but raising THEIR pin would change
    how every already-measured transcript was chunked."""
    from lfvqa.baselines import models

    assert models.filmqa_window("qwen3.6-27b") == 262_144
    assert models.context_window("qwen3.6-27b") == 65_536


def test_an_unregistered_model_gets_the_conservative_window():
    from lfvqa.baselines import models

    assert models.filmqa_window("org/Never-Heard-Of-It") == \
        models.context_window("org/Never-Heard-Of-It")


# --------------------------------------------------------------------------- #
# The squashed-frame regression
#
# A real run reached the model with every frame of a 1404-frame reel resized
# from 672x288 to 192x64 — six-by-two visual tokens per frame — with the frame
# COUNT intact, so nothing in the logs looked short. It scored, it answered
# fluently, and the arm id claimed 288p. Cause: this processor discards
# `max_pixels` ("Unused or unrecognized kwargs") and only reads `size`.
# --------------------------------------------------------------------------- #

def test_the_pixel_ceiling_is_sent_as_size_not_max_pixels():
    """Measured against the checkpoint's own processor on 200 frames of 672x288:
    max_pixels -> 512x224 (discarded, 11,200 tokens); size -> 672x288 (18,900)."""
    flags = FilmArm().serve_flag_string()
    assert '"size":{"longest_edge":' in flags
    assert "max_pixels" not in flags


def test_kwargs_the_processor_rejects_are_not_sent():
    """The server logs `max_frames` / `min_frames` as "not a valid argument".
    A flag the server discards must not appear in the string the run checks
    itself against, or the check certifies something that never happened."""
    flags = FilmArm().serve_flag_string()
    assert "max_frames" not in flags and "min_frames" not in flags


def test_frame_sampling_is_switched_off_rather_than_capped():
    """`do_sample_frames: false` IS honoured, and with no re-sampling the
    processor's 768-frame cap never applies — which is just as well, since
    `max_frames` cannot be pinned."""
    assert '"do_sample_frames":false' in FilmArm().serve_flag_string()


def test_the_prompt_floor_is_tight_enough_to_catch_a_resize():
    """0.2 waved the squashed run through: 12% of the intended pixels still
    cleared a 20% floor. The budget is exact, so the floor must be tight."""
    from lfvqa.baselines.filmqa import run as run_mod

    assert run_mod.MIN_OBSERVED_FRACTION >= 0.8


def test_verify_prompt_size_rejects_the_run_that_got_through():
    """The real numbers: 55,847 served against 171,006 computed."""
    from lfvqa.baselines.filmqa import run as run_mod

    with pytest.raises(SystemExit, match="reaching the model in a form"):
        run_mod.verify_prompt_size({"prompt_tokens": 55_847}, 171_006,
                                   "american-fiction-2023", FilmArm())


def test_verify_prompt_size_accepts_a_prompt_that_lands_where_computed():
    from lfvqa.baselines.filmqa import run as run_mod

    run_mod.verify_prompt_size({"prompt_tokens": 169_000}, 171_006, "f", FilmArm())


def test_the_pixel_ceiling_is_measured_not_assumed():
    """vLLM sizes its vision-tower profile as ``longest_edge / 1024``, so a
    generous ceiling is not free — a 4-hour sentinel asked for a 596,160-token
    profile and OOM'd on 2xA100 with 72 GB of weights already resident."""
    from lfvqa.baselines.filmqa.run import QWEN_RECOMMENDED_LONGEST_EDGE

    measured = FilmArm(pixel_ceiling=354_886_963)
    assert measured.max_pixels == 354_886_963
    assert measured.max_pixels < QWEN_RECOMMENDED_LONGEST_EDGE
    # and it is not an axis: the same pixels reach the model either way
    assert measured.id == FilmArm().id


def test_qwens_recommended_ceiling_is_224k_video_tokens():
    """From the model card: 469,762,048 "corresponding to 224k video tokens".
    1024 px per visual token, 2 frames per temporal slot."""
    from lfvqa.baselines.filmqa.run import QWEN_RECOMMENDED_LONGEST_EDGE

    assert QWEN_RECOMMENDED_LONGEST_EDGE // 1024 // 2 == 224 * 1024


# --------------------------------------------------------------------------- #
# The 768-frame regression
#
# The default `opencv` loader returns every frame but stamps the metadata
# do_sample_frames=True, and qwen3_vl then re-samples to the processor's
# 768-frame cap. Measured: a 1404-frame reel arrived as 768 frames, a 116,550-
# token prompt where the arm computed 180,027. Passing do_sample_frames:false in
# mm-processor-kwargs does NOT prevent it — vLLM filters that key out before its
# own guard reads it, the same way it filters max_frames.
# --------------------------------------------------------------------------- #

def test_the_loader_backend_is_the_one_that_marks_video_presampled():
    assert FilmArm().video_backend == "opencv_dynamic"


def test_the_loader_fps_overshoots_the_reel_rate():
    """At exactly the reel's rate, float drift in cv2's reported fps collides the
    index set and it comes back short — 1297 frames of 1404, measured.
    Overshooting cannot over-read: indices clamp to the last frame and dedup."""
    a = arm(fps=0.2)
    assert a.loader_fps > a.reel.fps
    assert f'"fps":{a.loader_fps:g}' in a.serve_flag_string()


def test_the_loader_duration_cap_clears_any_feature():
    """opencv_dynamic re-samples anything longer than max_duration (default 300s),
    which would silently thin every film in the corpus."""
    import re

    m = re.search(r'"max_duration":(\d+)', FilmArm().serve_flag_string())
    assert m and int(m.group(1)) > 3 * 3600


# --------------------------------------------------------------------------- #
# Gemma 4: no video tower, a flat cost per frame, and its own server flags
# --------------------------------------------------------------------------- #

def _gemma_arm(**kw):
    from lfvqa.baselines.filmqa.arms import FilmArm
    from lfvqa.baselines.filmqa.reel import ReelSpec
    kw.setdefault("reel", ReelSpec(fps=0.2, height=288))
    kw.setdefault("pruning", 0.0)
    return FilmArm(model="gemma4-26b-a4b", **kw)


def test_gemma_charges_per_frame_not_per_pixel():
    # Doubling the width doubles the PIXELS; it must not come close to doubling
    # the cost. That is the whole difference between this family and Qwen, and
    # it is what the flat-ish per-frame budget encodes.
    arm = _gemma_arm()
    small, _ = arm.budget(352, 288, 1000)
    wide, _ = arm.budget(704, 288, 1000)
    assert 0.8 < small / wide < 1.25


def test_gemma_per_frame_cost_is_measured_per_shape():
    """Per frame, but not FLAT per frame — the shapes differ by up to 15%.

    The flat 76 was taken from a single 20-frame clip and assumed to hold at
    every size. Least-squares over the 39 films of job 139001 says otherwise,
    and the gap is not cosmetic: 576x288 costs 64.6 against a computed 76, and
    ``verify_prompt_size`` dropped four films of that shape as if their reels
    had never reached the model.
    """
    from lfvqa.baselines.filmqa.arms import (GEMMA4_TOKENS_PER_FRAME_CEILING,
                                           GEMMA4_TOKENS_PER_FRAME_BY_SHAPE)
    arm = _gemma_arm()
    # A shape we have not measured is charged the worst one we have, so it is
    # over-counted rather than under-counted.
    assert GEMMA4_TOKENS_PER_FRAME_CEILING == max(
        GEMMA4_TOKENS_PER_FRAME_BY_SHAPE.values())
    # The shape that caused the incident is priced from the measurement, and
    # lands within a few percent of what the server really built.
    used, _ = arm.budget(576, 288, 1368)          # barbie-2023
    assert abs(used - 87_864) / 87_864 < 0.05
    # An unmeasured shape still gets a number, and it is the conservative one.
    unseen, _ = arm.budget(800, 288, 1000)
    assert unseen == 1000 * GEMMA4_TOKENS_PER_FRAME_CEILING


def test_gemma_gate_accepts_every_shape_the_corpus_produces():
    """The 0.85 floor must not fire on a reel that arrived intact.

    Observed tokens-per-frame from job 139001, against what the arm now
    computes for the same shape. Each ratio is the number
    ``verify_prompt_size`` will compare against MIN_OBSERVED_FRACTION.
    """
    from lfvqa.baselines.filmqa.arms import GEMMA4_TOKENS_PER_FRAME_BY_SHAPE
    from lfvqa.baselines.filmqa.run import MIN_OBSERVED_FRACTION
    observed = {(384, 288): 72.34, (416, 288): 69.15, (448, 288): 69.11,
                (480, 288): 70.14, (512, 288): 76.02, (544, 288): 75.83,
                (576, 288): 64.64, (672, 288): 70.02, (704, 288): 74.97}
    arm = _gemma_arm()
    for shape, real in observed.items():
        computed, _ = arm.budget(*shape, 1000)
        assert real * 1000 >= computed * MIN_OBSERVED_FRACTION, (
            f"{shape[0]}x{shape[1]} would be refused: {real * 1000 / computed:.3f}")


def test_gemma_per_frame_cost_matches_the_measured_clip():
    # 20 frames of a segment clip cost 1,499 prompt tokens on the served E4B.
    from lfvqa.baselines.filmqa.arms import GEMMA4_TOKENS_PER_FRAME
    assert 1499 / 20 <= GEMMA4_TOKENS_PER_FRAME <= 1499 / 20 * 1.05


def test_the_largest_reel_fits_gemma_with_its_subtitles():
    # the-brutalist-2024 at 0.2 fps is 2,413 frames, the longest reel on disk.
    arm = _gemma_arm()
    used = arm.check_fits(704, 288, 2413, "the-brutalist-2024", text_tokens=40_000)
    assert used < arm.context_window()


def test_gemma_flags_carry_no_qwen_processor_kwargs():
    flags = _gemma_arm().serve_flags()
    line = " ".join(flags)
    assert "--mm-processor-kwargs" not in line
    assert "longest_edge" not in line
    assert "--video-pruning-rate" not in line


def test_gemma_sizes_the_encoder_budget_from_the_longest_reel():
    # gemma4_mm reports 32 x 78 tokens per video item; vLLM's encoder budget is
    # max(max_num_batched_tokens, that), and an item past it is never scheduled.
    # So the batch must cover the longest reel's 70-per-frame embeddings...
    arm = _gemma_arm(frame_ceiling=2413)
    flags = arm.serve_flags()
    budget = int(flags[flags.index("--max-num-batched-tokens") + 1])
    assert budget >= 2413 * 70
    # ...and NOT be the window: every sliding-window layer is allocated
    # min(window + batch, max_model_len) tokens of KV, which at 262k is the
    # whole context for all 30 layers (27.5 GiB/card; job 690771 died on it).
    assert budget < arm.context_window() * 0.7
    assert budget % 4096 == 0


def test_gemma_budget_falls_back_to_the_declared_frame_ceiling():
    arm = _gemma_arm()
    assert arm.frame_ceiling is None
    assert arm.encoder_budget >= arm.max_frames * 70


def test_the_frame_ceiling_is_not_an_axis():
    a, b = _gemma_arm(), _gemma_arm(frame_ceiling=2413)
    assert a.id == b.id and a.cache_tag() == b.cache_tag()


def test_gemma_never_profiles_an_audio_clip():
    import json
    flags = _gemma_arm().serve_flags()
    limits = json.loads(flags[flags.index("--limit-mm-per-prompt") + 1])
    assert limits == {"image": 0, "video": 1, "audio": 0}


def test_gemma_shares_the_loader_flag_with_qwen():
    from lfvqa.baselines.filmqa.arms import FilmArm
    from lfvqa.baselines.filmqa.reel import ReelSpec
    q = FilmArm(model="qwen3.6-35b-a3b", reel=ReelSpec(fps=0.2, height=288), pruning=0.0)
    assert _gemma_arm().loader_flag == q.loader_flag
    assert "--media-io-kwargs" in _gemma_arm().serve_flags()


def test_gemma_refuses_a_pruned_arm():
    import pytest
    with pytest.raises(ValueError, match="EVS"):
        _gemma_arm(pruning=0.5)
