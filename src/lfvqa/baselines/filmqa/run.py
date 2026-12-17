"""Stage B5f — answer the belief questions with the whole film in the context.

    lfvqa filmqa.reel                              # once per film: build the reels
    lfvqa filmqa.run --film sinners-2025           # against a served vLLM
    lfvqa qa.claims --grade data/runs/baseline-filmqa/<arm>/answers.jsonl

Writes ``data/runs/baseline-filmqa/<arm>/answers.jsonl`` in the same shape the
text baseline writes, so the same grader produces directly comparable numbers.

Why this stage is written the way it is
---------------------------------------
The film is ~130k tokens and each question is ~40. Every film in the corpus has
around seventy questions. Answered naively that is seventy two-hour prefills, and
the stage is a week of A100 time for eleven films.

Answered with vLLM's prefix cache it is *one* prefill per film. Three things have
to be true at once for that, and all three are easy to break by accident:

1. **The film must be the prefix.** Constant parts first, question last. See
   ``prompts``; this module asserts it rather than trusting it.
2. **The multimodal input must hash identically every time.** One reel file per
   film, sent by path, never re-encoded per request — see ``reel``.
3. **The first request must finish alone.** This is the one that is invisible
   until you look at a profile. Fire seventy questions concurrently at a cold
   server and all seventy miss the cache, so all seventy prefill the whole film
   simultaneously: seventy times the compute, seventy times the vision-tower
   work, and an out-of-memory once the scheduler tries to hold them. So the run
   sends **one** question, waits for it, and only then fans out. See the
   warm step in ``run_film``.

The stage logs the server's own ``cached_tokens`` for the warm request and the
first fanned-out one, because that number is the only direct evidence the cache
is working, and a silent cache miss looks exactly like a slow GPU.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path
from functools import lru_cache
from typing import Dict, List, Optional

from lfvqa import paths
from lfvqa.common.cache import get_cached_response, save_to_cache
from lfvqa.common.concurrency import parallel_map
from lfvqa.common.logging import get_logger, setup_logging

from .. import models
from ..schemas import BaselineAnswer, read_jsonl, write_jsonl
from ..textqa.run import load_questions
from . import prompts, reel as reel_mod
from .arms import DEFAULT_MODEL, DEFAULT_PRUNING, FilmArm

log = get_logger(__name__)

RUN_NAME = "baseline-filmqa"

#: Set by the Slurm job to the flags it actually started the server with. The
#: pixel budget and the pruning rate are server-side (vLLM has no per-request
#: ``mm_processor_kwargs``), so this is the only way a run can tell that the
#: server in front of it is serving the arm it thinks it is.
SERVE_FLAGS_ENV = "LFVQA_FILMQA_SERVE_FLAGS"


def out_path(arm: FilmArm, run_name: str = RUN_NAME) -> Path:
    return paths.run_dir(run_name) / arm.id / "answers.jsonl"


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #

def subtitle_block(film: str) -> str:
    """The film's dialogue as timecoded text, for the subtitled arms.

    Deliberately not ``textqa.transcript.render_srt``: that function's header
    tells the model "there is no visual description of any kind", which is true
    for the subtitle-only baseline and false here — this model is watching the
    film. Same cues, same timecodes, honest header (see ``prompts``).
    """
    from lfvqa.baselines.captions import identity as ident
    from lfvqa.baselines.textqa.transcript import timecode

    cues, _scenes = ident._load(film)
    if not cues:
        raise SystemExit(
            f"No alignment index for {film} at {paths.index_dir(film)} — the "
            f"subtitled arm reads its cues.json. Run `lfvqa align.build --film {film}`, "
            f"or run the silent arm with --no-subtitles.")
    lines = []
    for cue in cues:
        text = (cue.get("text") or "").strip()
        if text:
            lines.append(f"[{timecode(float(cue.get('t', 0.0)))}] {text}")
    log.info("%s: %d subtitle cue(s) in the shared prefix", film, len(lines))
    return "\n".join(lines)


@lru_cache(maxsize=4)
def _tokenizer(hf_id: str):
    """The checkpoint's own tokenizer, or None if it cannot be loaded."""
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(hf_id)
    except Exception as exc:                      # offline, gated, no weights yet
        log.warning("no tokenizer for %s (%s); subtitle budget falls back to a "
                    "GPT estimate, which under-counts Qwen by ~30%%", hf_id, exc)
        return None


def _text_tokens(text: Optional[str], model: Optional[str] = None) -> int:
    """Token count for the subtitle block, for the context budget.

    Counted with the **model's own** tokenizer. The GPT tokenizer this used to
    borrow under-counts Qwen by about 30% on subtitle text — measured, on
    american-fiction-2023: 30,606 estimated against 39,627 actual, a 9,000-token
    hole in a budget whose whole job is to be exact.
    """
    if not text:
        return 0
    if model:
        tok = _tokenizer(models.resolve(model).hf_id)
        if tok is not None:
            return len(tok.encode(text, add_special_tokens=False))
    from lfvqa.common.openai.batch import count_tokens

    return count_tokens(text)


def check_server_matches(arm: FilmArm) -> None:
    """Refuse to answer against a server started with different flags.

    Half of what the model sees is decided at serve time, so a mismatch here
    writes answers from one arm into another arm's directory — the exact failure
    the arm id exists to make impossible, arriving through the one door the arm
    id cannot watch.
    """
    declared = os.environ.get(SERVE_FLAGS_ENV, "").strip()
    wanted = arm.serve_flag_string()
    if not declared:
        log.warning(
            "%s is unset: this run cannot verify that the server was started "
            "with %s. If you brought the server up by hand, check it.",
            SERVE_FLAGS_ENV, wanted)
        return
    if declared != wanted:
        raise SystemExit(
            f"The server was started with:\n    {declared}\n"
            f"but this arm ({arm.id}) requires:\n    {wanted}\n"
            f"Answering anyway would file one arm's answers under another's name. "
            f"Restart the server for this arm, or run the arm the server is serving.")
    log.info("server flags match the arm: %s", wanted)


# --------------------------------------------------------------------------- #
# One question
# --------------------------------------------------------------------------- #

def build_messages(reel_file: Path, subs: Optional[str], question: str,
                   *, subtitles: bool) -> List[dict]:
    """The chat messages for one question. Film first, question last.

    The reel goes by ``file://`` rather than as a base64 data URL. The captioner
    inlines its ten-second clips and that is fine; a two-hour reel inlined into
    seventy requests is tens of gigabytes pushed through localhost to be hashed
    to the same value every time. The server needs ``--allowed-local-media-path``
    to accept it, which the Slurm job sets.
    """
    text = prompts.user_text(subs, question)
    shared = prompts.shared_text(subs)
    # The invariant the whole stage's cost depends on. Cheap to check, and the
    # failure it catches is silent: wrong order still answers, just 70x slower.
    assert not shared or text.startswith(shared), \
        "per-question text leaked in front of the shared prefix"
    return [
        {"role": "system", "content": prompts.system_prompt(subtitles)},
        {"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": f"file://{reel_file}"}},
            {"type": "text", "text": text},
        ]},
    ]


def _cache_hit_ratio(usage: Optional[dict],
                     base_url: Optional[str] = None) -> Optional[float]:
    """Fraction of the prompt vLLM served from its prefix cache.

    Two sources, because the obvious one is not always there. The OpenAI usage
    block carries ``prompt_tokens_details.cached_tokens`` — but this vLLM does
    not populate it, so asking only there produces a "prefix reuse is
    unverified" warning on every film while the server is in fact reusing 98% of
    every prompt. That warning is worse than useless: it invites someone to go
    fixing a cache that works.

    So fall back to the engine's own counters, which are authoritative and which
    the server logs anyway: ``vllm:prefix_cache_hits`` over
    ``vllm:prefix_cache_queries``, in tokens, from ``/metrics``.
    """
    details = (usage or {}).get("prompt_tokens_details") or {}
    cached, total = details.get("cached_tokens"), (usage or {}).get("prompt_tokens")
    if cached and total:
        return cached / total
    return _metrics_hit_ratio(base_url)


def _metrics_hit_ratio(base_url: Optional[str]) -> Optional[float]:
    """Cumulative prefix-cache hit rate from the server's Prometheus endpoint."""
    if not base_url:
        return None
    root = base_url.rstrip("/")
    root = root[: -len("/v1")] if root.endswith("/v1") else root
    try:
        import urllib.request

        with urllib.request.urlopen(f"{root}/metrics", timeout=10) as r:
            body = r.read().decode("utf-8", "replace")
    except Exception:
        return None
    got = {}
    for line in body.splitlines():
        for key in ("vllm:prefix_cache_hits", "vllm:prefix_cache_queries"):
            if line.startswith(key) and " " in line:
                try:
                    got[key] = got.get(key, 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
    hits, queries = got.get("vllm:prefix_cache_hits"), got.get("vllm:prefix_cache_queries")
    return hits / queries if hits and queries else None


def answer_question(client, reel_file: Path, subs: Optional[str], rec: dict,
                    arm: FilmArm, *, max_tokens: int = 1024
                    ) -> tuple[str, Optional[dict]]:
    """Answer one question, replaying from the local cache when we have it.

    Returns the answer and the server's usage block; a replayed answer has no
    usage, which is how the caller knows the request never reached the server.
    """
    from lfvqa.common.qwen.client import GenerationParams
    from lfvqa.dataset.script_parsing.qwen_parsers import strip_thinking

    key = prompts.answer_key(prompts.question_id(rec), arm.cache_tag())
    cached = get_cached_response(key)
    if cached is not None:
        return cached["text"], None

    messages = build_messages(reel_file, subs, rec["question"],
                              subtitles=arm.subtitles)
    text, usage = client.chat(
        messages, params=GenerationParams.instruct(temperature=0.3,
                                                   max_tokens=max_tokens))
    text = strip_thinking(text).strip()
    save_to_cache(key, {"text": text})
    return text, usage


#: How far below the computed prompt the server is allowed to land.
#:
#: 0.85, not the 0.2 this started at. The budget is EXACT — every term in it is
#: computed, not estimated — so a real prompt should land within a few percent,
#: and a loose floor buys nothing but a blind spot. The original 0.2 was chosen
#: to catch "the film did not arrive at all"; it then waved through a run whose
#: frames had been squashed from 672x288 to 192x64, because 12% of the intended
#: pixels still cleared a 20% floor. A tolerance wide enough to miss that is not
#: a tolerance, it is a decoration.
MIN_OBSERVED_FRACTION = 0.85


def verify_prompt_size(usage: Optional[dict], expected: int, film: str,
                       arm: FilmArm) -> None:
    """Abort unless the server's prompt is the size the arm computed.

    ``expected`` is the WHOLE prompt — visual, markers and subtitles — not just
    the visual part. Comparing against the visual part alone leaves the subtitle
    block as free headroom that a shortfall can hide inside.
    """
    if not usage or not usage.get("prompt_tokens"):
        log.warning("%s: the server reported no usage — the prompt size could "
                    "not be verified.", film)
        return
    got = int(usage["prompt_tokens"])
    log.info("%s: server prompt %s tokens (computed %s, %.0f%%)",
             film, f"{got:,}", f"{expected:,}", 100 * got / max(expected, 1))
    if got >= expected * MIN_OBSERVED_FRACTION:
        return
    raise SystemExit(
        f"{film}: the server built a {got:,}-token prompt where this arm computes "
        f"{expected:,} — {100 * got / max(expected, 1):.0f}% of it. The film is "
        f"reaching the model in a form the arm does not describe.\n"
        f"The cause is almost always a processor kwarg the server DISCARDED "
        f"rather than rejected. Check its log for lines like\n"
        f"    Unused or unrecognized kwargs: ...\n"
        f"    Keyword argument `...` is not a valid argument for this processor\n"
        f"and confirm it was started with:\n"
        f"    {arm.serve_flag_string()}\n"
        f"Note that `max_pixels` is discarded by this processor — the pixel "
        f"ceiling only takes effect as `size.longest_edge`. Passed the wrong way "
        f"it leaves every frame of a two-hour reel at 192x64 with the frame "
        f"count intact, so nothing looks missing.")


# --------------------------------------------------------------------------- #
# One film
# --------------------------------------------------------------------------- #

def _uncached(questions: List[dict], arm: FilmArm) -> List[dict]:
    """Questions with no answer in the local cache, in order."""
    return [q for q in questions
            if get_cached_response(
                prompts.answer_key(prompts.question_id(q), arm.cache_tag())) is None]


def run_film(client, film: str, questions: List[dict], arm: FilmArm, *,
             concurrency: int, force_reel: bool = False,
             base_url: Optional[str] = None) -> List[BaselineAnswer]:
    """Answer every question for one film, warming the prefix before fanning out."""
    reel_file = reel_mod.build(film, arm.reel, force=force_reel)
    got = reel_mod.probe(reel_file)
    subs = subtitle_block(film) if arm.subtitles else None
    # The subtitles share the prefix with the film, so they compete for the same
    # window and are counted before the first request rather than discovered by
    # a 400 after the film has already been prefilled.
    visual = arm.check_fits(got.width, got.height, got.n_frames, film,
                            text_tokens=_text_tokens(subs, arm.model))
    log.info("%s [%s]: %d frames, %dx%d, ~%s visual + %s subtitle tokens of %s, "
             "%d question(s)", film, arm.id, got.n_frames, got.width, got.height,
             f"{visual:,}", f"{_text_tokens(subs, arm.model):,}",
             f"{arm.context_window():,}", len(questions))

    todo = _uncached(questions, arm)
    if len(todo) < len(questions):
        log.info("%s: %d of %d already cached, replaying those for free",
                 film, len(questions) - len(todo), len(questions))

    # The warm request. It must be a question that is NOT in the local cache —
    # a cached one never reaches the server, so it would warm nothing and the
    # fan-out would stampede a cold cache. That is why this picks from `todo`.
    if todo:
        log.info("%s: warming the prefix with 1 question (this one pays for the "
                 "whole film's prefill; the rest should not)", film)
        try:
            _, usage = answer_question(client, reel_file, subs, todo[0], arm)
        except Exception as exc:
            # The fan-out below already treats one bad question as one bad
            # question. The warm request had no such guard, and it is the
            # request most likely to fail: it is the only one that pays the
            # whole film's prefill, so it is the one that hits the client
            # timeout. An APITimeoutError here used to propagate out of
            # run_arm — which catches only SystemExit — and end the job. It
            # cost the gemma subtitled arm eight hours and every film after
            # Sinners. One film, not the arm.
            raise SystemExit(
                f"{film}: the warm request failed ({type(exc).__name__}: {exc}). "
                f"Skipping this film; the rest of the arm continues.") from exc
        # Before spending the other sixty-nine questions on it, confirm the
        # server actually looked at the film — at the size the arm claims.
        verify_prompt_size(usage, visual + _text_tokens(subs, arm.model), film, arm)

    rest = todo[1:]
    if rest:
        # Only the first fanned-out question reports: it is the one that proves
        # the prefix cache is being reused, and the rest would just repeat it.
        first = [True] + [False] * (len(rest) - 1)

        def one(item) -> None:
            rec, report = item
            try:
                _, usage = answer_question(client, reel_file, subs, rec, arm)
            except Exception as exc:      # one bad question must not kill the film
                log.error("%s: %s failed: %s", film, rec.get("question", "")[:60], exc)
                return
            if report:
                ratio = _cache_hit_ratio(usage, base_url)
                if ratio is None:
                    log.info("%s: neither the usage block nor /metrics reported a "
                             "prefix-cache rate; the server's own log line is the "
                             "place to check it.", film)
                elif ratio < 0.5:
                    log.warning(
                        "%s: only %.1f%% of this prompt came from the prefix cache. "
                        "Every question is re-prefilling the film. Check that the "
                        "server has --enable-prefix-caching and that its KV cache "
                        "is large enough to hold %s tokens.",
                        film, ratio * 100, f"{visual:,}")
                else:
                    log.info("%s: prefix cache serving %.1f%% of each prompt — the "
                             "film is prefilled once, not per question.",
                             film, ratio * 100)

        parallel_map(one, list(zip(rest, first)), concurrency=concurrency,
                     desc=f"answer {film}")

    # Collect from the cache, so a question that failed above is simply absent
    # rather than recorded with an empty answer.
    records: List[BaselineAnswer] = []
    for rec in questions:
        hit = get_cached_response(
            prompts.answer_key(prompts.question_id(rec), arm.cache_tag()))
        if hit is None:
            continue
        records.append(BaselineAnswer(
            film_id=film, q_type=rec.get("q_type"),
            draft_index=rec.get("draft_index"), question=rec["question"],
            answer=hit["text"],
            source="film", identity="none", strategy="uniform", mode="video",
            caption_model=models.artifact_slug(arm.model),
            answer_model=models.artifact_slug(arm.model),
            context_strategy="full", transcript_chars=len(subs or ""),
            reel=f"{arm.reel.id}.evs{round(arm.pruning * 100):02d}",
            visual_tokens=visual))
    return records


def run_arm(films: List[str], questions: Dict[str, List[dict]], arm: FilmArm, *,
            run_name: str = RUN_NAME, concurrency: int,
            base_url: Optional[str] = None, force_reel: bool = False) -> int:
    """Answer every question for one arm, one film at a time.

    **One film at a time, deliberately.** Interleaving films would evict each
    film's prefix from the KV cache before its questions are done, which is the
    difference between one prefill per film and one per question.
    """
    from lfvqa.common.qwen.client import DEFAULT_BASE_URL, VLLMClient

    check_server_matches(arm)
    # Resolved once and threaded through, rather than read back off the client:
    # VLLMClient hands base_url to the OpenAI SDK and keeps no attribute of its
    # own, so groping for one returns None and the /metrics fallback never fires.
    endpoint = base_url or DEFAULT_BASE_URL
    client = VLLMClient(model=models.resolve(arm.model).hf_id, base_url=endpoint)

    records: List[BaselineAnswer] = []
    for film in films:
        film_questions = questions.get(film, [])
        if not film_questions:
            continue
        try:
            records += run_film(client, film, film_questions, arm,
                                concurrency=concurrency, force_reel=force_reel,
                                base_url=endpoint)
        except SystemExit as exc:
            log.warning("%s: %s", film, exc)
            continue
        except Exception:
            # Anything the film-level code did not turn into a SystemExit: a
            # dropped connection, a reel that will not probe, a decode error.
            # Whatever it is, it belongs to this film. An arm that has answered
            # eighty films does not throw them away over the eighty-first.
            log.exception("%s: unhandled failure, skipping this film", film)
            continue

    out = out_path(arm, run_name)
    # Same carry-forward contract as the text baseline: an arm file holds every
    # film, and a --film run must not truncate the ones it did not touch.
    covered, answered = set(films), {r.film_id for r in records}
    existing = list(read_jsonl(out, BaselineAnswer))
    kept = [r for r in existing if r.film_id not in (covered & answered)]
    for film in sorted({r.film_id for r in existing} & covered - answered):
        log.warning("%s: this run produced no answers — kept the existing ones", film)
    n = write_jsonl(out, kept + records)
    log.info("%d answer(s) this run, %d in the arm -> %s", len(records), n, out)
    return len(records)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def add_arm_args(p: argparse.ArgumentParser) -> None:
    """The arm axes. Shared with the Slurm generator so the two cannot disagree."""
    reel_mod.add_reel_args(p)
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="The VLM that watches and answers. MoE checkpoints are "
                        "the point here: at a 130k-token prefill the cost is "
                        "compute, and 3B active parameters do it ~10x cheaper "
                        "than a dense 32B.")
    p.add_argument("--evs", type=float, default=DEFAULT_PRUNING, metavar="RATE",
                   help="Efficient Video Sampling rate, 0 to <1. Drops the visual "
                        "tokens most similar to the previous frame. Server-side, "
                        "and part of the arm id because it changes what is seen.")
    p.add_argument("--no-subtitles", dest="subtitles", action="store_false",
                   help="Silent arm: images only. These models have no audio, so "
                        "without this flag the film's dialogue reaches the model "
                        "as subtitle text in the shared prefix.")


#: Qwen's own recommendation for hour-scale video, from the Qwen3-VL model card:
#: "set the longest_edge parameter ... to 469,762,048 (corresponding to 224k
#: video tokens) to enable higher frame-rate sampling for hour-scale videos".
#: 469,762,048 / 1024 px-per-token / 2 frames-per-slot = 229,376 tokens = 224k.
#:
#: Used as a sanity bound, not as the value: vLLM sizes its encoder cache and its
#: vision-tower profile from this number (budget = longest_edge / 1024), so on
#: two A100s already holding 72 GB of weights the vendor default still asks for a
#: 458,752-token profile. The measured ceiling below is smaller and shows the
#: model exactly the same pixels.
QWEN_RECOMMENDED_LONGEST_EDGE = 469_762_048

#: Headroom over the largest reel actually on disk. Small on purpose — every
#: pixel of slack is encoder-profile memory that has to be found at startup.
CEILING_MARGIN = 1.05


def measure_ceiling(films: List[str], arm: FilmArm
                    ) -> tuple[Optional[int], Optional[int]]:
    """``(pixel ceiling, frame ceiling)`` from the reels that exist.

    Pixels: ``max(frames * w * h)`` + margin, what a Qwen server profiles its
    vision tower against. Frames: ``max(frames)``, what a Gemma server sizes its
    encoder budget from. Both are measured rather than assumed because a
    ceiling only has to be at least as large as every reel — above that it
    changes nothing the model sees, and it costs startup memory. ``(None,
    None)`` when no reel has been built yet, in which case the arm falls back to
    its theoretical worst case.

    **Only over the reels this arm could answer.** A film too long for the
    window is skipped by ``check_fits`` at run time and produces no answer, but
    it used to size the server anyway — and the server is where the cost lands.
    Adding Killers of the Flower Moon (206 min, 2,498 frames) to the corpus
    raised this from 418,811,904 to 531,798,220, and with it the vision-tower
    profile from 409k tokens to 519k; the Qwen3.6 whole-film arms then died at
    startup with a 4.46 GiB CUDA OOM, on a film neither of them would ever have
    answered.

    The test here is the reel ALONE, with no subtitle block — deliberately
    weaker than ``check_fits``, which counts the subtitles too. This runs three
    times per job (serve plan, serve flags, the run itself) and parsing 91
    subtitle files to tokenize them costs minutes each time, for a distinction
    that does not change the answer: a film excluded only once its subtitles are
    counted is still within a few percent of the reels that stay, so it moves
    the ceiling by nothing. A film past the window on its pixels alone is the
    one that matters, and that is free to detect.
    """
    worst, frames, refused = 0, 0, []
    for film in films:
        path = reel_mod.reel_path(film, arm.reel)
        if not path.exists():
            continue
        got = reel_mod.probe(path)
        if not arm.fits(got.width, got.height, got.n_frames):
            refused.append(film)
            continue
        worst = max(worst, got.n_frames * got.width * got.height)
        frames = max(frames, got.n_frames)
    if refused:
        log.warning(
            "%d film(s) do not fit this arm's window even silent, and are left "
            "out of the ceiling as well as the run: %s. They cost nothing here, "
            "but the answers file will be short by them — say so wherever it is "
            "reported.", len(refused), ", ".join(sorted(refused)))
    if not worst:
        return None, None
    ceiling = int(worst * CEILING_MARGIN)
    log.info("pixel ceiling measured from %d reel(s): %s (Qwen's general "
             "recommendation is %s; vLLM profiles its vision tower at "
             "ceiling/1024 = %s tokens)", len(films), f"{ceiling:,}",
             f"{QWEN_RECOMMENDED_LONGEST_EDGE:,}", f"{ceiling // 1024:,}")
    return ceiling, frames


def serve_plan(arm: FilmArm) -> str:
    """Shell assignments for the server this arm needs.

    The Slurm job ``eval``s this instead of spelling a checkpoint and a window of
    its own. That is the whole reason it exists: the pruning rate and the pixel
    ceilings are server-side, so a job that names the model itself can serve one
    arm while filing its answers under another.
    """
    import shlex

    return "\n".join(f"{k}={shlex.quote(v)}" for k, v in (
        ("LFVQA_FILMQA_ARM", arm.id),
        ("LFVQA_FILMQA_MODEL", models.resolve(arm.model).hf_id),
        ("LFVQA_FILMQA_MAX_LEN", str(arm.context_window())),
        ("LFVQA_FILMQA_GPUS", str(models.filmqa_gpus(arm.model))),
        # Selected by env var rather than a CLI flag, so it cannot ride in
        # serve_flags — but it decides how many frames reach the model, so it
        # travels with the plan and the job exports it.
        ("LFVQA_FILMQA_VIDEO_BACKEND", arm.video_backend),
        (SERVE_FLAGS_ENV, arm.serve_flag_string()),
    ))


def arm_from_args(args) -> FilmArm:
    """One FilmArm from the flags. The only place the CLI becomes an arm."""
    return FilmArm(model=args.model, reel=reel_mod.spec_from_args(args),
                   pruning=args.evs, subtitles=args.subtitles)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Answer the belief questions with the whole film in context.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--film", nargs="+", help="Film slug(s). Default: every film with questions.")
    add_arm_args(p)
    p.add_argument("--limit", type=int, default=0, help="Cap questions per film (0 = all).")
    p.add_argument("--questions", type=Path, default=None, metavar="JSONL",
                   help="Answer THESE questions instead of the corpus answers.jsonl.")
    p.add_argument("--run-name", default=RUN_NAME, metavar="NAME",
                   help="Output goes to data/runs/<NAME>/<arm>/.")
    p.add_argument("--concurrency", type=int, default=8,
                   help="Questions in flight AFTER the prefix is warm. The warm "
                        "request always runs alone.")
    p.add_argument("--base-url", default=None, help="vLLM endpoint (env VLLM_BASE_URL).")
    p.add_argument("--force-reel", action="store_true", help="Rebuild the reels.")
    p.add_argument("--print-serve-plan", action="store_true",
                   help="Print shell assignments describing the server this arm "
                        "needs, then exit. The Slurm job evals this, so the "
                        "checkpoint, the window and the flags come from the same "
                        "object that names the arm — they cannot drift apart.")
    p.add_argument("--print-serve-flags", action="store_true",
                   help="Print the vLLM flags this arm needs, one per line, and "
                        "exit. Redirect to a file and pass it as EXTRA_ARGS_FILE.")
    p.add_argument("--print-arm-id", action="store_true",
                   help="Print the arm id and exit — the output directory's name.")
    p.add_argument("--prebuild-reels", action="store_true",
                   help="Build every selected film's reel, then exit without "
                        "answering. The Slurm job runs this while vLLM is still "
                        "loading weights, so the transcodes are free.")
    args = p.parse_args()

    arm = arm_from_args(args)
    films_for_ceiling = args.film or reel_mod.films_with_video()
    pixels, frames = measure_ceiling(films_for_ceiling, arm)
    if pixels:
        arm = replace(arm, pixel_ceiling=pixels, frame_ceiling=frames)
    if args.print_serve_flags:
        print(arm.serve_flag_lines())
        return
    if args.print_arm_id:
        print(arm.id)
        return
    if args.print_serve_plan:
        print(serve_plan(arm))
        return

    setup_logging("filmqa.run")
    films = args.film or reel_mod.films_with_video()
    if args.prebuild_reels:
        for film in films:
            try:
                reel_mod.build(film, arm.reel, force=args.force_reel)
            except SystemExit as exc:
                log.warning("%s: %s", film, exc)
        return
    questions = load_questions(films, args.limit, src=args.questions)
    films = [f for f in films if questions.get(f)]
    if not films:
        raise SystemExit(
            "No film has both video and questions. `lfvqa filmqa.reel` lists what "
            "has video; the corpus questions live in data/qa/answers/.")

    n = run_arm(films, questions, arm, run_name=args.run_name,
                concurrency=args.concurrency, base_url=args.base_url,
                force_reel=args.force_reel)
    sys.exit(0 if n else 1)


if __name__ == "__main__":
    main()
