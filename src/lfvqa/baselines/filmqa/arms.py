"""What an arm of the full-film baseline is — and the vLLM flags that serve it.

One dataclass owns both, and that is the whole point of this module.

Half of what this baseline shows the model is decided by *server* flags, not by
the request: vLLM does not support per-request ``mm_processor_kwargs`` (see
``vllm/entrypoints/chat_utils.py``, "TODO: Support per-request
mm_processor_kwargs"), so the pixel budget and the EVS pruning rate are set once
when the server starts and apply to every question it answers. A run that names
its arm ``evs75`` while talking to a server started at ``evs50`` produces
plausible answers under the wrong label, and nothing on disk records the
discrepancy.

That is the same class of failure as the two cache-key collisions that once
voided a round of numbers — an axis that changes the result but not the id. So
``FilmArm`` computes the arm id and ``serve_flags()`` from the same fields, the
Slurm job asks this module for the flags rather than spelling them, and
``run`` refuses to answer against a server whose flags it did not choose.

The axes
--------
**model** — the VLM. It both watches and answers; there is no captioner/answerer
split to make, which is exactly what this baseline is testing.

**reel** (fps, height) — what the model is shown. See ``reel``.

**pruning** — the EVS rate. Not a performance knob: pruning drops visual tokens,
so it changes what the model can see, and two pruning rates are two arms.

**subtitles** — whether the film's own subtitles are appended as text. Every
open-weights model that can hold a two-hour context is vision-only, so without
this the arm is watching a silent film. Both settings are worth running: the
silent arm is the honest "what does vision alone get you", and the subtitled one
is the fair comparison against the text baseline's ``vlm+srt``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

from lfvqa.common.logging import get_logger

from .. import models
from .reel import PIXELS_PER_TOKEN, ReelSpec, timestamp_tokens, tokens_for

log = get_logger(__name__)

#: MoE only, by request and for a good reason: at a 130k-token prefill the
#: prefill is compute-bound, and a 30B MoE with 3B active does that prefill at
#: roughly a tenth of a 32B dense model's FLOPs while holding a comparable
#: quality. The KV is what has to fit, and MoE does not make the KV bigger.
#:
#: ``Qwen3-VL-30B-A3B`` is the only checkpoint that satisfies every constraint at
#: once on 2x A100-80GB:
#:   * ``Qwen3VLMoeForConditionalGeneration``, which is one of the five
#:     architectures whose vLLM module implements EVS. The Qwen3.5/3.6 line
#:     (``qwen3_5.py``) does NOT, so the repo's default captioner cannot serve
#:     this baseline at 1 fps whatever its other merits.
#:   * 262,144 native positions, so a two-hour reel needs no RoPE extension.
#:   * 48 layers x 4 KV heads x 128 head dim = 96 KB of KV per token, so the whole
#:     262k window costs 25 GB — a quarter of what the dense 32B would cost.
DEFAULT_MODEL = "qwen3-vl-30b-a3b"

#: EVS keeps the patches that changed since the previous frame, dropping the rest.
#:
#: 0.75 is the rate the EVS paper reports as near-lossless, and it is the rate to
#: reach for first — but it does not fit this corpus. Measured against all eleven
#: films at 1 fps / 288p, ``anora-2024`` (139 minutes, 40k tokens of subtitles)
#: comes to 300,846 tokens at 0.75, which is 115% of the window. 0.85 brings the
#: worst film to 83% and leaves real margin.
#:
#: The alternative was to keep 0.75 and cut the frame height to 224. Pruning was
#: chosen over resolution deliberately: EVS drops patches that did not change,
#: which is information the next frame already carries, while a smaller frame
#: drops detail everywhere including where the film is moving. This project is
#: about who is on screen and what they know — a face across a room survives 288p
#: and does not survive 224p, and no pruning rate takes that face away.
DEFAULT_PRUNING = 0.85

#: Held back from the context window for the system prompt, the question and the
#: answer. The subtitle block is NOT in here — it is 20-30k tokens for a feature
#: and is counted for real by ``check_fits``. Generous on purpose: being wrong low
#: costs a little unused window, being wrong high costs a 400 after the film is
#: already prefilled.
RESERVE_TOKENS = 8_000

#: Declared ceiling on a reel's runtime, in seconds. The processor's frame and
#: pixel ceilings are server-wide, so they are sized from this rather than from
#: whichever film is in hand — and ``check_fits`` refuses any reel that would
#: exceed it, since a reel past the ceiling is silently resampled, not rejected.
#: Four hours clears every feature; raise it (and re-serve) for anything longer.
MAX_REEL_SECONDS = 4 * 3600

#: Widest aspect ratio the corpus produces. 2.39:1 scope with room to spare, so
#: ``max_pixels`` stays a ceiling rather than a trap for an anamorphic film.
WIDEST_ASPECT = 2.5

#: The processor's own lower pixel bound, carried through unchanged so that
#: raising the ceiling does not drop the floor.
SHORTEST_EDGE = 4096

#: Prompt tokens one reel frame costs a ``gemma4``-family checkpoint, all in.
#:
#: Gemma 4 has no video tower. vLLM's ``gemma4_mm`` runs every decoded frame
#: through the image tower at 70 soft tokens, wraps it in ``<boi>``/``<eoi>``,
#: and writes an ``mm:ss`` stamp in front — the same whatever the frame's size,
#: so a reel's resolution is not a knob here and its frame count is the whole
#: budget. Measured on one of our 10 s / 2 fps segment clips: 20 frames cost
#: 1,499 prompt tokens, 74.95 each. 76 covers the three-digit minute a feature
#: reaches after the first hour. There is no per-slot marker and no EVS.
GEMMA4_TOKENS_PER_FRAME = 76

#: Of those, the encoder embeddings: the 70 soft tokens the image tower emits
#: per frame. This is what vLLM's encoder budget is counted in (``is_embed``
#: marks only the ``<|video|>`` slots, not the stamps or the delimiters).
GEMMA4_SOFT_TOKENS_PER_FRAME = 70

#: What a frame of a given ``(width, height)`` ACTUALLY costs this family, from
#: the server's own ``prompt_tokens``.
#:
#: The flat 76 above is a ceiling, not a measurement: it was taken from one
#: 20-frame clip and assumed size-independent because Gemma 4 has no video
#: tower. That assumption is wrong. Least-squares over the 39 films of the
#: 2026-09-14 silent whole-film run (job 139001, 9 distinct reel shapes, all of
#: them 288p) puts the real cost between 64.6 and 76.0 tokens per frame, and it
#: does not vary monotonically with width — the image tower's grid is chosen by
#: a resize whose rounding is not a function of aspect alone:
#:
#:     384x288  72.34     512x288  76.02     672x288  70.02
#:     416x288  69.15     544x288  75.83     704x288  74.97
#:     448x288  69.11     576x288  64.64
#:     480x288  70.14
#:
#: Rounded UP to the next whole token so the value stays a ceiling for
#: ``check_fits`` — over-counting costs unused window, under-counting costs a
#: 400 after the film is prefilled. The 2.00-aspect 576x288 row is why this
#: table exists at all: at 64.6 against a flat 76 it lands at 0.85 of the
#: computed prompt, and ``verify_prompt_size`` dropped four films of that shape
#: as if the reel had not arrived.
GEMMA4_TOKENS_PER_FRAME_BY_SHAPE = {
    (384, 288): 73, (416, 288): 70, (448, 288): 70, (480, 288): 71,
    (512, 288): 77, (544, 288): 76, (576, 288): 65, (672, 288): 71,
    (704, 288): 75,
}

#: What an UNMEASURED shape is charged: the largest measured cost, not the
#: single-clip 76. 512x288 really costs 76.02, so the old flat figure was a
#: hair under the true worst case rather than over it — and on a two-hour reel
#: a hair is 30 tokens of window that check_fits believed it had.
GEMMA4_TOKENS_PER_FRAME_CEILING = max(GEMMA4_TOKENS_PER_FRAME_BY_SHAPE.values())

#: Above this share of the window, a reel is reported as tight even though it
#: fits. The budget is exact, so this is not a safety factor — it is a warning
#: that the arm has no room for a longer film than the ones measured.
TIGHT_FRACTION = 0.92


@dataclass(frozen=True)
class FilmArm:
    """One fully specified full-film run: a reel, a pruning rate and a model."""

    model: str = DEFAULT_MODEL
    reel: ReelSpec = field(default_factory=ReelSpec)
    pruning: float = DEFAULT_PRUNING
    subtitles: bool = True
    #: Pixel ceiling measured from the reels that actually exist, or None to fall
    #: back to the worst case this arm could theoretically produce.
    #:
    #: NOT an experimental axis, and deliberately absent from ``id``: any value at
    #: or above every reel's size shows the model exactly the same pixels. It is
    #: in ``serve_flags`` because vLLM sizes its ENCODER CACHE from it — the
    #: budget is ``longest_edge / 1024`` visual tokens, and it profiles the vision
    #: tower with one item that big. A generous sentinel is not free: 4 hours of
    #: headroom asked for a 596,160-token profile and died with a 10.23 GiB CUDA
    #: OOM before the server ever came up.
    pixel_ceiling: Optional[int] = None
    #: Frame count of the longest reel on disk, or None for the theoretical
    #: worst case (``max_frames``). The ``gemma4`` counterpart of
    #: ``pixel_ceiling`` — that family charges per frame, so the encoder budget
    #: is sized from frames rather than pixels. Also absent from ``id``.
    frame_ceiling: Optional[int] = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.pruning < 1.0:
            raise ValueError(f"pruning must be in [0, 1), got {self.pruning}")
        spec = models.resolve(self.model)
        if not spec.video:
            raise ValueError(
                f"{self.model} has no video path under this vLLM — the full-film "
                f"baseline cannot be run with an image-only checkpoint.")
        if self.pruning and not spec.evs:
            raise ValueError(
                f"{self.model} does not support EVS under this vLLM, and vLLM does "
                f"not complain: --video-pruning-rate is ANDed with the model's own "
                f"capability, so the server would prune nothing while this arm's id "
                f"claimed evs{round(self.pruning * 100):02d}.\n"
                f"Run it unpruned (--evs 0) and buy the budget back with --fps or "
                f"--height, or use a Qwen3-VL checkpoint, which does prune.")

    # -- names --------------------------------------------------------------- #

    @property
    def id(self) -> str:
        """Directory name. Spells every axis, so two arms cannot collide."""
        srt = "srt" if self.subtitles else "silent"
        return (f"film.{self.reel.id}.evs{round(self.pruning * 100):02d}"
                f".{srt}.{models.artifact_slug(self.model)}")

    def __str__(self) -> str:
        return self.id

    def cache_tag(self) -> str:
        """The arm's identity inside an answer cache key.

        Every axis again, and for the reason the text baseline learned the hard
        way: an arm that shares a cache namespace with another arm replays the
        other one's answers, and the "comparison" is between a run and itself.
        """
        return f"filmqa:{self.id}"

    # -- what the server has to be doing ------------------------------------- #

    @property
    def loader_fps(self) -> float:
        """Frame rate asked of vLLM's video loader. Twice the reel's, see below."""
        return self.reel.fps * 2

    @property
    def video_backend(self) -> str:
        """vLLM video loader backend. Selected by env var, not by a flag."""
        return "opencv_dynamic"

    @property
    def family(self) -> str:
        """``models.ModelSpec.video_family``: how the reel becomes tokens."""
        return models.resolve(self.model).video_family

    @property
    def max_frames(self) -> int:
        """Frame ceiling handed to the processor.

        **This flag is not optional.** ``Qwen3VLVideoProcessor`` defaults to
        ``max_frames = 768`` with ``do_sample_frames = True``, so an unpinned
        server samples 768 frames out of a two-hour reel — one every nine
        seconds — no matter how many frames the reel holds. It does not fail; it
        answers, from a twelfth of the film, under this arm's name.

        Sized from ``MAX_REEL_SECONDS`` rather than from the film in hand,
        because the flag is set once for the server and every film it will answer
        must clear it. ``check_fits`` refuses a reel that would exceed it.
        """
        return int(math.ceil(MAX_REEL_SECONDS * self.reel.fps))

    @property
    def max_width(self) -> int:
        """Widest frame this arm's reels can produce, snapped to the token grid."""
        return int(math.ceil(self.reel.height * WIDEST_ASPECT / PIXELS_PER_TOKEN)
                   ) * PIXELS_PER_TOKEN

    @property
    def max_pixels(self) -> int:
        """Whole-clip pixel ceiling. **Must be passed as ``size``, not ``max_pixels``.**

        Prefers ``pixel_ceiling`` — measured from the built reels — over the
        theoretical worst case, because vLLM profiles its vision tower at this
        size and an over-generous value OOMs the server at startup.

        ``max_pixels`` is what every Qwen-VL guide names, and this processor
        silently discards it: ``Qwen3VLVideoProcessor`` reports "Unused or
        unrecognized kwargs: max_pixels" at debug level and falls back to the
        checkpoint's own ``size.longest_edge`` of 25,165,824. Measured on 200
        frames of 672x288, that is 512x224 per frame instead of 672x288 — and on
        a real 1404-frame reel it is **192x64**, a six-by-two-token thumbnail of
        every frame, with the full frame count intact so nothing looks missing.

        ``size={"longest_edge": N, "shortest_edge": M}`` is the form it reads,
        and with it the grid comes back exactly as computed. The value is a
        budget across the WHOLE clip (``num_frames * h * w``), not per frame:
        ``smart_resize`` downscales when ``t_bar * h_bar * w_bar > longest_edge``
        (transformers ``video_processing_qwen3_vl.py``). It is deliberately a
        *never resize* sentinel — the reel is the downsampling, and the processor
        must not do it again.
        """
        if self.pixel_ceiling:
            return self.pixel_ceiling
        return self.max_frames * self.reel.height * self.max_width

    def serve_flags(self) -> List[str]:
        """The vLLM flags this arm requires. The Slurm job uses these verbatim.

        Only two processor kwargs survive the trip, and which ones is not
        guessable from the docs — it was measured against the checkpoint's own
        processor:

        * ``size`` — honoured. This is the pixel ceiling; see ``max_pixels``.
        * ``do_sample_frames: false`` — honoured, and it is what keeps all of a
          reel's frames. With it there is no re-sampling, so the processor's
          ``max_frames`` cap of 768 never applies.
        * ``max_frames`` / ``min_frames`` — **rejected**: the server logs
          "Keyword argument `max_frames` is not a valid argument for this
          processor and will be ignored". They are not sent, because a flag the
          server discards has no business in the string the run checks itself
          against.

        JSON is emitted compact, with no spaces: the launcher reads these one per
        line, and a space would split one flag into two argv words.
        """
        if self.family == "gemma4":
            return self._gemma4_serve_flags()
        mm = (f'{{"size":{{"longest_edge":{self.max_pixels},'
              f'"shortest_edge":{SHORTEST_EDGE}}},'
              f'"do_sample_frames":false}}')
        flags: List[str] = []
        if models.resolve(self.model).evs:
            # Omitted rather than sent as 0 for a model that cannot prune: the
            # flag would be accepted and ignored, and a flag the server ignores
            # does not belong in the string the run compares against.
            flags += ["--video-pruning-rate", f"{self.pruning}"]
        return flags + [
            # The arm sends ONE video and never an image, and this is the flag
            # that says so. Without it vLLM leaves `image` at its default of
            # **999** — the launcher's own preset is `{"video":1}`, which names
            # video and says nothing about images, so the default stands.
            #
            # An unmentioned image modality is not free, because `size` above is
            # read by the IMAGE processor too. A video spends its pixel budget
            # over `t_bar` frames that then merge two-to-one, so the ceiling is
            # worth `longest_edge / 2048` tokens; a single image has no temporal
            # merge and is worth `longest_edge / 1024` — exactly twice as much.
            # vLLM profiles the vision tower against the largest item any prompt
            # could contain, so it sized the encoder cache for a phantom image:
            #
            #   without this flag   408,996 tokens, "profiled with 1 image items"
            #   with it             204,498 tokens, "profiled with 1 video items"
            #
            # 408,996 is 1.56x the 262,144 window — a prompt that cannot exist.
            # The cost is the KV cache, which gets what the profile leaves: 3.85
            # GiB (100,320 tokens) in jobs 233988/233989, against the 22.7 GiB
            # the Gemma arm gets for passing this same flag. Worse, the phantom
            # scales with the ceiling: adding Killers of the Flower Moon raised
            # it to 519,333 and the server died at startup with a CUDA OOM
            # (jobs 138998/138999) — profiling an image for an arm that sends
            # video, on a film it would have refused to answer anyway.
            "--limit-mm-per-prompt", '{"image":0,"video":1}',
            "--mm-processor-kwargs", mm,
            # vLLM's own loader, one level above the processor.
            #
            # This has to be the `opencv_dynamic` backend, and the reason is not
            # about frames at all — it is about the METADATA it writes. The
            # default `opencv` backend returns every frame but stamps
            # `do_sample_frames=True`, and qwen3_vl then re-samples to the
            # processor's 768-frame cap. Passing `do_sample_frames: false` in
            # mm-processor-kwargs does not save you: vLLM filters that key out
            # before its own guard reads it, exactly as it filters `max_frames`.
            # `opencv_dynamic` stamps False, and nothing re-samples.
            #
            # The fps asked for is deliberately ABOVE the reel's own rate. At
            # exactly the reel's rate, float drift in cv2's reported fps makes
            # `ceil(i * original / target)` collide and the de-duplicated index
            # set comes back short — 1297 frames of 1404, measured. Overshooting
            # cannot over-read: the indices are clamped to the last frame and
            # de-duplicated, so the count saturates at the reel's own length.
            *self.loader_flag,
        ]

    @property
    def loader_flag(self) -> List[str]:
        """``--media-io-kwargs`` for vLLM's own video loader, one level above
        the processor. Shared by both families — see the Qwen branch of
        ``serve_flags`` for why the fps is doubled and the backend is
        ``opencv_dynamic``."""
        return [
            "--media-io-kwargs",
            f'{{"video":{{"fps":{self.loader_fps:g},"max_duration":{MAX_REEL_SECONDS * 4}}}}}',
        ]

    @property
    def encoder_budget(self) -> int:
        """``--max-num-batched-tokens`` for a ``gemma4`` server: the smallest
        batch that can still schedule the longest reel as ONE encoder item.

        Sized from ``frame_ceiling`` (measured) or ``max_frames`` (declared),
        times 70 soft tokens, plus a block of slack, rounded to 4096. Not the
        window, and the difference is 25 GiB — see ``_gemma4_serve_flags``.
        """
        frames = self.frame_ceiling or self.max_frames
        need = frames * GEMMA4_SOFT_TOKENS_PER_FRAME + 1024
        return int(math.ceil(need / 4096)) * 4096

    def _gemma4_serve_flags(self) -> List[str]:
        """The flags a ``gemma4``-family server needs, and none of the Qwen ones.

        Nothing about pixels: the frames go through the image tower at a fixed
        70 soft tokens each, so ``size`` would be a Qwen kwarg sent to a
        processor that does not read it — and a flag the server discards has no
        business in the string the run checks itself against.

        What it does need, and why each one is load-bearing:

        * ``--max-num-batched-tokens`` = ``encoder_budget``. vLLM sizes its
          per-item encoder budget from ``get_mm_max_tokens_per_item``, and
          ``gemma4_mm`` reports a constant ``32 frames x 78`` = 2,496 for video —
          the dummy it profiles with, not a ceiling it enforces. The real budget
          is ``max(max_num_batched_tokens, 2496)``, and a request whose single
          video item exceeds it is never scheduled
          (``EncoderCacheManager.can_allocate`` returns False forever; the
          request sits in the queue). A 2,400-frame reel is ~169k embeddings, so
          the batch has to be raised to at least that.

          **But not to the window.** Gemma 4 is 25 sliding-window layers to 5
          full ones, and vLLM's hybrid allocator gives each sliding layer
          ``min(window - 1 + max_num_batched_tokens, max_model_len)`` tokens of
          cache (``SlidingWindowSpec.max_memory_usage_bytes``). At 262,144 that
          is the whole context for all 30 layers — 27.5 GiB per card, with 10
          left after a 262k-token activation profile — and the server refused to
          start (job 690771). Measured from the reels, the same term is ~17 GiB
          and the profile ~14 GiB smaller.
        * ``--limit-mm-per-prompt`` with ``audio: 0``. Every Gemma 4 checkpoint
          declares an audio_config, so vLLM's default of one audio item profiles
          memory against a clip this arm never sends.
        * The model's ``serve_extra`` (``--reasoning-parser gemma4``), which the
          Qwen path gets from the serve script's own preset table and this
          family does not.
        """
        spec = models.resolve(self.model)
        return [
            "--limit-mm-per-prompt", '{"image":0,"video":1,"audio":0}',
            "--max-num-batched-tokens", str(self.encoder_budget),
            *self.loader_flag,
            *spec.serve_extra,
        ]

    def serve_flag_string(self) -> str:
        """The flags as one line, for logging and for the env-var comparison.

        Raw, not ``shlex``-quoted. This string is only ever *compared*, never
        evaluated, and quoting it would make it differ from the one the Slurm job
        exports for no gain.
        """
        return " ".join(self.serve_flags())

    def serve_flag_lines(self) -> str:
        """The flags one per line, for ``EXTRA_ARGS_FILE``.

        A file rather than a shell variable because these values contain JSON,
        and ``vllm_2gpu.sh`` expands ``$EXTRA_ARGS`` unquoted: bash would
        brace-expand ``{"max_pixels":...,"max_frames":...}`` on its commas into
        two separate words. One flag per line survives any content.
        """
        return "\n".join(self.serve_flags())

    # -- does it fit? -------------------------------------------------------- #

    def context_window(self) -> int:
        """The window the model is *served* with, not the one it advertises.

        ``models.filmqa_window`` is *this stage's* served window, not the one the
        caption and text stages use: this stage brings up its own server on two
        GPUs and can serve the same checkpoint far longer. It still resolves to a
        served window rather than an advertised one — the text baseline labelled
        a 92k-token transcript "full" and sent it to a server running at 65536 by
        reading the advertised number instead.
        """
        return models.filmqa_window(self.model)

    def budget(self, width: int, height: int, n_frames: int) -> tuple[int, int]:
        """``(prompt tokens the reel costs, window)`` for a reel of this shape.

        Visual tokens **plus** the per-slot timestamp markers, which are ~11
        tokens per slot and which EVS does not reduce — 40k of them for a
        two-hour reel at 1 fps. Budgeting the visual tokens alone overflows the
        window on the longest films by more than the subtitles cost.
        """
        if self.family == "gemma4":
            # Per frame, markers included. Measured for this reel's shape where
            # we have measured it, and the flat ceiling where we have not — an
            # unmeasured shape over-counts, which only costs window.
            per_frame = GEMMA4_TOKENS_PER_FRAME_BY_SHAPE.get(
                (width, height), GEMMA4_TOKENS_PER_FRAME_CEILING)
            return n_frames * per_frame, self.context_window()
        return (tokens_for(width, height, n_frames, pruning=self.pruning)
                + timestamp_tokens(n_frames),
                self.context_window())

    def fits(self, width: int, height: int, n_frames: int,
             *, text_tokens: int = 0) -> bool:
        """Whether this reel can be answered at all, as a silent predicate.

        The same test ``check_fits`` raises on, without the message or the
        tight-fit warning, so a caller that is only *surveying* reels can ask
        without logging a complaint about each one. ``measure_ceiling`` is that
        caller, and the distinction matters more than it looks: a film the arm
        will refuse must not size the server the arm runs on.
        """
        if n_frames > self.max_frames:
            return False
        used, window = self.budget(width, height, n_frames)
        return used + text_tokens + RESERVE_TOKENS <= window

    def check_fits(self, width: int, height: int, n_frames: int, film: str,
                   *, text_tokens: int = 0) -> int:
        """Raise unless the reel fits, naming the knob that would make it fit.

        Called before a question is asked rather than after: the alternative is
        discovering it at the first request, having already paid the queue wait,
        the weight load and the two-hour decode.

        ``text_tokens`` is the subtitle block, which for a two-hour film is
        20-30k tokens — far too large to leave inside a fixed reserve and hope.
        It is counted here so the silent and subtitled arms get honestly
        different budgets.
        """
        if n_frames > self.max_frames:
            raise SystemExit(
                f"{film}: this reel is {n_frames:,} frames, past the {self.max_frames:,} "
                f"the server was told to accept (MAX_REEL_SECONDS = {MAX_REEL_SECONDS}s "
                f"at {self.reel.fps:g} fps). The processor would SAMPLE it down to the "
                f"ceiling rather than refuse it, so this stops here instead. Raise "
                f"MAX_REEL_SECONDS and restart the server.")
        used, window = self.budget(width, height, n_frames)
        total = used + text_tokens + RESERVE_TOKENS
        if total <= window:
            if total > window * TIGHT_FRACTION:
                # Fits, but with nothing to spare. Said out loud because the next
                # film, or a slightly longer cut, will not — and the failure then
                # arrives as a 400 after the reel has already been prefilled.
                log.warning(
                    "%s: %s of %s tokens (%.0f%% of the window). This arm fits, "
                    "but barely — a longer film would not. --evs %.2f or --fps %g "
                    "would restore some margin.", film, f"{total:,}", f"{window:,}",
                    100 * total / window, min(self.pruning + 0.05, 0.95),
                    self.reel.fps / 2)
            return used
        over = used + text_tokens + RESERVE_TOKENS - window
        if self.family == "gemma4":
            raise SystemExit(
                f"{film}: this reel is {n_frames:,} frames at "
                f"{used / max(n_frames, 1):.0f} tokens each (~{used:,}); with "
                f"{text_tokens:,} of subtitles and "
                f"{RESERVE_TOKENS:,} reserved that is {over:,} over {self.model}'s "
                f"{window:,}-token window. Gemma 4 charges per frame, not per pixel, "
                f"so only a lower frame rate helps:\n"
                f"  --fps {self.reel.fps / 2:g}")
        raise SystemExit(
            f"{film}: this reel needs ~{used:,} visual tokens; with "
            f"{text_tokens:,} of subtitles and {RESERVE_TOKENS:,} reserved that "
            f"is {over:,} over {self.model}'s {window:,}-token window.\n"
            f"  lower the frame rate:  --fps {self.reel.fps / 2:g}\n"
            f"  or the frame size:     --height {self.reel.height - 32}\n"
            f"  or prune harder:       --evs {min(self.pruning + 0.1, 0.9):.2f}\n"
            f"Of that, {timestamp_tokens(n_frames):,} is the per-slot "
            f"<seconds> markers, which pruning does not touch — only a lower "
            f"--fps reduces them.")

