"""Stage B3 — describe every segment with a vision-language model.

    # against a vLLM server already up (VLLM_BASE_URL):
    lfvqa caption --film sinners-2025                        # video mode, Qwen3.6-27B
    lfvqa caption --film sinners-2025 --mode keyframes --model qwen3.5-27b
    lfvqa caption --film sinners-2025 --with-dialogue        # show it the subtitles
    lfvqa caption --list-models

Writes ``data/captions/<film>/captions.<strategy>.<mode>.<model>.jsonl``.

Every axis of the arm is in the filename and in each record, because the whole
point of this stage is to be run several ways over the same film and compared.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Optional

from lfvqa import paths
from lfvqa.common.cache import get_cached_response, save_to_cache
from lfvqa.common.concurrency import parallel_map
from lfvqa.common.logging import get_logger, setup_logging
from lfvqa.common.qwen.client import DEFAULT_BASE_URL, GenerationParams, VLLMClient
from lfvqa.dataset.script_parsing.qwen_parsers import strip_thinking

from .. import models
from . import identity
from ..schemas import Caption, Segment, read_jsonl, write_jsonl
from ..segments.detect import STRATEGIES
from ..segments.media import MODES, clip_path, still_path

log = get_logger(__name__)

#: Bumped when the prompt below changes. It is part of every cache key, because
#: the cache is keyed by content and would otherwise happily replay captions
#: written under the old wording — see docs/adding-a-component.md.
#: v2 (2026-07-29): the dialogue tiers get SYSTEM_PROMPT_AV, which asks for the
#: conversation as well as the picture. v1 captions written with dialogue in the
#: prompt discarded it, so they must not replay under the new contract.
PROMPT_VERSION = "v2"

#: Deliberately plain. The baseline's job is to describe what is on screen, not
#: to interpret it: the moment the captioner is asked "what does X believe", the
#: belief reasoning has moved into the perception step and the comparison against
#: the agent stops measuring what it claims to.
#:
#: Used by the ``none`` tier, which is the ANONYMOUS floor — it forbids naming so
#: that "what does a description with no identity in it get you" has an answer.
#: It is NOT the baseline anyone else would build; see SYSTEM_PROMPT_FREE.
SYSTEM_PROMPT = (
    "You describe short segments of a film. Report only what is visible and "
    "audible in what you are shown: who is present, what they do, where they "
    "are, and any text on screen. Refer to people by appearance, not by guessed "
    "character names. Do not speculate about motives, feelings, or what anyone "
    "knows or believes. Two or three sentences, no preamble."
)

#: The ``free`` tier: caption the film the way anyone would if they just pointed a
#: VLM at it. No roster, no identification pass, no anti-naming clause — the model
#: names whoever it recognises, out of its own pretraining.
#:
#: This tier exists because leaving it out was a real methodological error. Every
#: other rung either FORBIDS naming (``none``) or SUPPLIES identity from outside
#: (``roster`` upward), so without this one the whole ladder was measured against a
#: floor the experiment itself had depressed — and these are well-known films whose
#: casts a strong VLM has plausibly seen. An identity apparatus that beats a
#: gagged captioner has demonstrated very little; beating an ungagged one is the
#: claim worth making.
#:
#: The anti-speculation clause stays, and it is the only thing that does. That
#: guard is not about identity at all — it stops the captioner performing the
#: belief reasoning the benchmark exists to measure, which would make every arm
#: incomparable rather than merely handicapped.
SYSTEM_PROMPT_FREE = (
    "You describe short segments of a film. Report what is visible and audible in "
    "what you are shown: who is present, what they do, where they are, and any "
    "text on screen. If you recognise a character or the actor playing them, use "
    "the character's name; otherwise describe them by appearance. Do not "
    "speculate about motives, feelings, or what anyone knows or believes. Two or "
    "three sentences, no preamble."
)

#: Used instead of SYSTEM_PROMPT whenever the segment's dialogue is supplied.
#:
#: The plain prompt forbids two things that are only right when identity and
#: speech are unknown: naming people, and reporting anything but what is on
#: screen. Left in place for the dialogue tiers it silently discarded the
#: evidence — measured on blink-twice, captions written WITH the aligned
#: dialogue in the prompt still said "two women in matching vests are talking to
#: each other", naming nobody and reporting nothing that was said.
#:
#: A segment is audio-visual, so its description has to be too: what happens AND
#: what is said. The one guard that stays is the anti-speculation clause — the
#: captioner may report that a line was spoken, never what it means about
#: anyone's beliefs, because that is the reasoning step the benchmark measures.
SYSTEM_PROMPT_AV = (
    "You describe short segments of a film, covering BOTH what is seen and what "
    "is said. Report: who is present, what they do, where they are, any text on "
    "screen, and a summary of the conversation — who says what to whom, and what "
    "it is about. Use a character's name when the dialogue is labelled with it "
    "or you are told they are present; otherwise describe them by appearance. "
    "Quote or paraphrase the substance of what is said; do not omit it. Do not "
    "speculate about motives, feelings, or what anyone knows or believes — "
    "report what was said and done, not what it implies. Three or four "
    "sentences, no preamble."
)

#: The ``drawn`` tier, whose clip has been annotated: every recognised face is
#: boxed, with the character's name in a coloured strip beside it.
#:
#: Two clauses here are load-bearing and neither is optional. **"Do not describe
#: the boxes or labels"** — the plain prompt asks for "any text on screen", and a
#: captioner shown burned-in labels obeys it: the first draft of this tier
#: produced "a green box labelled Tashi Donaldson appears over a woman's face",
#: which is a caption about the annotation and answers nothing. **"They are not
#: part of the film"** — without it the model reports the labels as diegetic
#: on-screen text, which is worse, because a downstream reader cannot tell that
#: from a genuine caption card or subtitle burned into the print.
#:
#: The anti-speculation clause stays, unchanged and for the usual reason: it stops
#: the captioner performing the belief reasoning the benchmark exists to measure.
SYSTEM_PROMPT_DRAWN = (
    "You describe short segments of a film. The video has been annotated for "
    "you: each face that could be identified is outlined with a coloured box and "
    "labelled with that character's name, and faces that could not be identified "
    "are labelled 'Unknown' with a number. These boxes and labels were added by a "
    "tool and are NOT part of the film — never describe them, never call them "
    "text on screen, and never mention boxes, labels or colours. Use them only to "
    "know who is who. Report what is visible and audible in the film itself: who "
    "is present, what they do, where they are, and any text that is genuinely "
    "part of the scene. Refer to a person by the name labelling them; refer to an "
    "'Unknown' person by appearance instead of by their placeholder. Do not "
    "speculate about motives, feelings, or what anyone knows or believes. Two or "
    "three sentences, no preamble."
)

#: The ``coref`` tier: the same annotated clip, with the captioner asked to
#: identify the people the tool could not.
#:
#: The anti-annotation clauses carry over unchanged — the clip is the same, so
#: the failure it guards against is the same. What is new is a licence to infer,
#: and it is deliberately narrow: the evidence must be **inside this segment**.
#: "Work out who the unlabelled man is" and "name him from the cast of the film"
#: are different instructions, and only the first is coreference; the second is
#: the guessing every other rung is built to prevent, and it would make this arm
#: a measurement of how well the model knows the film.
#:
#: The instruction to mark an inferred name once, in prose, is what makes the arm
#: auditable. If this tier scores worse than ``drawn``, the transcripts say
#: which attributions it invented and on what basis.
SYSTEM_PROMPT_COREF = (
    "You describe short segments of a film. The video has been annotated for "
    "you: some faces are outlined with a coloured box and labelled with that "
    "character's name, and faces the tool could not identify are labelled "
    "'Unknown' with a number. These boxes and labels were added by a tool and "
    "are NOT part of the film — never describe them, never call them text on "
    "screen, and never mention boxes, labels or colours.\n\n"
    "The labelling is incomplete, and completing it is part of your job. Work "
    "out who the unlabelled and 'Unknown' people are from what THIS SEGMENT "
    "gives you: what a labelled person calls the person they are speaking to, "
    "the same person appearing labelled in one shot and unlabelled in the next, "
    "clothing and hair carrying across a cut, and who is plainly still present "
    "after the camera moves. When the segment identifies someone that way, use "
    "their name, and say once in passing what it rested on — 'the woman Monk "
    "greets as Coraline'. When it does not, describe them by appearance. Never "
    "reach for a name from the film's cast that this segment does not support: "
    "an invented attribution is worse than an unnamed person.\n\n"
    "Report what is visible and audible in the film itself: who is present, "
    "what they do, where they are, and any text genuinely part of the scene. Do "
    "not speculate about motives, feelings, or what anyone knows or believes. "
    "Three or four sentences, no preamble."
)

USER_PROMPT = "Describe this segment."
USER_PROMPT_WITH_DIALOGUE = (
    "Describe this segment. The dialogue spoken during it is:\n{dialogue}\n\n"
    "Use it to say who speaks and what is discussed, but still describe only "
    "what is shown."
)

#: Generation cap. Two or three sentences is ~100 tokens; the headroom absorbs a
#: model that ignores the length instruction. Captioning runs in NON-thinking
#: mode (GenerationParams.instruct): describing what is on screen is perception,
#: not reasoning, and a <think> block here would multiply the cost of the single
#: most-repeated call in the pipeline for nothing. strip_thinking still runs, for
#: models that emit one regardless.
MAX_TOKENS = 512


def names_digest(present: Optional[List[str]]) -> str:
    """A short digest of the names the captioner was told were on screen.

    Part of the cache key for the identify tiers, because those names ARE the input
    being varied. Without it the chain silently breaks at its last link: improving
    identification, re-running it, and re-captioning replays the captions written
    from the *old* names — the fix lands, the captions do not change, and the run
    reads as evidence that better identification does not help.

    That is not theoretical. Round 2's reference set was corrected today (it was
    under-covering the cast relative to round 1, so the delta mixed reference kind
    with reference coverage). Re-running round 2 alone would have produced a new
    identity file that no caption ever read.

    ``None`` — the non-identify tiers — contributes nothing, so every caption
    already on disk for those tiers keeps its key and replays for free.
    """
    if present is None:
        return ""
    joined = "|".join(sorted(present))
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:10]


def cache_key(film: str, segment: Segment, mode: str, with_dialogue: bool,
              model: str, tier: str = "none",
              present: Optional[List[str]] = None) -> str:
    """Content-keyed, so a re-run is free and a prompt change is a deliberate bump.

    Everything that changes the answer is here: the prompt version, the model,
    the input mode, the dialogue flag, which segment of which film, the identity
    tier, and — for the identify tiers — *which names the captioner was given*. A
    caption written with dialogue in view, or with a different cast list in view, is
    a **different artifact**, not a cheaper path to the same one.
    """
    dlg = "dlg" if with_dialogue else "nodlg"
    # `tier` is appended rather than folded in, so every caption produced before
    # the identity axis existed keeps its key and replays for free.
    suffix = "" if tier == "none" else f":[id={tier}]"
    nd = names_digest(present)
    suffix += f":[names={nd}]" if nd else ""
    if tier in identity.ANNOTATED_TIERS:
        # The annotated tiers read PIXELS this repo drew, and the drawing is a
        # version of this codebase, not a constant. v1 drew a label that arrived
        # at the vision encoder 12px tall — under four tenths of a visual token —
        # and a caption written from that clip is not a cheaper path to the
        # answer a legible clip gives. Without this the re-render would replay
        # every caption written from the unreadable one.
        from ..annotated import render as render_mod
        suffix += f":[draw={render_mod.VERSION}]"
        # The names digest above says WHICH names; this says what the prompt TOLD
        # the model about them. v2 lists them, v1 gave only a count, and the two
        # are different artifacts from identical pixels.
        suffix += f":[dtxt={identity.DRAWN_PROMPT_VERSION}]"
    return (f"[caption-{PROMPT_VERSION}]:[{models.slug(model)}]:[{mode}]:[{dlg}]:"
            f"[{film}]:[{segment.strategy}]:[{segment.segment_id}]{suffix}")


def _data_url(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def build_content(film: str, segment: Segment, mode: str,
                  dialogue: Optional[str], tier: str = "none",
                  present: Optional[List[str]] = None) -> List[dict]:
    """The user message's content parts: the media, then the instruction.

    Media first, instruction last. Qwen3-VL attends to the trailing text as the
    task, and putting the instruction before an image reads as a caption *of* the
    instruction.
    """
    parts: List[dict] = []
    if mode == "video":
        # The `drawn` tier reads a DIFFERENT clip of the same ten seconds: the one
        # `lfvqa annotate` wrote with the names in the picture. Falling back to the
        # plain clip when it is missing would silently produce the `none` tier
        # under this tier's name, so the absence raises.
        if tier in identity.ANNOTATED_TIERS:
            clip = paths.annotated_clip(film, segment.strategy, segment.segment_id)
            if not clip.exists():
                raise FileNotFoundError(
                    f"no annotated clip for {segment.segment_id} at {clip} — run "
                    f"`lfvqa annotate --film {film} --strategy {segment.strategy}` first")
        else:
            clip = clip_path(film, segment.strategy, segment.segment_id)
            if not clip.exists():
                raise FileNotFoundError(
                    f"no clip for {segment.segment_id} at {clip} — run "
                    f"`lfvqa segments.media --film {film} --mode video` first")
        parts.append({"type": "video_url",
                      "video_url": {"url": _data_url(clip, "video/mp4")}})
    else:
        stills = [still_path(film, segment.strategy, segment.segment_id, i)
                  for i in range(len(segment.keyframes))]
        stills = [s for s in stills if s.exists()]
        if not stills:
            raise FileNotFoundError(
                f"no stills for {segment.segment_id} — run "
                f"`lfvqa segments.media --film {film} --mode keyframes` first")
        # ONE message holding every still, not one call per still: the frames are
        # views of a single continuous segment, and captioning them separately
        # produces near-duplicate sentences the transcript then repeats.
        for s in stills:
            parts.append({"type": "image_url",
                          "image_url": {"url": _data_url(s, "image/jpeg")}})

    if tier in ("dialogue", "speakers"):
        # identity.user_suffix carries the aligned lines (with speakers, in the
        # `speakers` tier) and asks for both halves.
        text = "Describe this segment." + identity.user_suffix(
            film, tier, segment.t_start, segment.t_end)
    elif tier == "coref":
        text = USER_PROMPT + identity.coref_suffix(present or [])
    elif tier in identity.ANNOTATED_TIERS:
        # The names are in the picture AND in the text (user decision 2026-09-08):
        # the suffix lists them and says they are labelled beside the people they
        # belong to. See drawn_suffix for what that costs the faces/drawn split.
        text = USER_PROMPT + identity.drawn_suffix(present or [])
    elif tier in identity.IDENTIFY_TIERS and present is not None:
        text = USER_PROMPT + identity.present_suffix(present)
    else:
        text = (USER_PROMPT_WITH_DIALOGUE.format(dialogue=dialogue.strip())
                if dialogue else USER_PROMPT)
    parts.append({"type": "text", "text": text})
    return parts


def caption_segment(client: VLLMClient, film: str, segment: Segment, mode: str,
                    dialogue: Optional[str], tier: str = "none",
                    present: Optional[List[str]] = None) -> str:
    """One model call describing one segment."""
    messages = [
        {"role": "system",
         "content": (SYSTEM_PROMPT_AV if tier in ("dialogue", "speakers")
                     else SYSTEM_PROMPT_FREE if tier == "free"
                     else SYSTEM_PROMPT_COREF if tier == "coref"
                     else SYSTEM_PROMPT_DRAWN if tier in identity.ANNOTATED_TIERS
                     else SYSTEM_PROMPT)
                    + identity.system_suffix(film, tier)},
        {"role": "user",
         "content": build_content(film, segment, mode, dialogue, tier, present)},
    ]
    text, _usage = client.chat(messages, params=GenerationParams.instruct(
        temperature=0.2, max_tokens=MAX_TOKENS))
    return strip_thinking(text).strip()


def dialogue_by_segment(film: str, segments: List[Segment]) -> Dict[str, str]:
    """Subtitle text overlapping each segment, keyed by segment_id.

    Reads the same parsed SRT the agent's Tier-0 tools read, so the two see
    identical cues rather than two spellings of "the dialogue".
    """
    from lfvqa.dataset.align.srt import parse_srt

    srt = paths.subtitle_srt(film)
    if not srt.exists():
        log.warning("%s: no subtitles at %s — captioning without dialogue", film, srt)
        return {}
    cues = parse_srt(srt)
    out: Dict[str, str] = {}
    for segment in segments:
        overlapping = [c.text for c in cues
                       if c.t < segment.t_end and c.t_end > segment.t_start]
        if overlapping:
            out[segment.segment_id] = " ".join(overlapping)
    return out


def run_film(film: str, strategy: str, client: VLLMClient, model: str, *,
             mode: str, with_dialogue: bool, concurrency: int, force: bool,
             limit: int = 0, tier: str = "none") -> int:
    """Caption one (film, strategy). Returns captions written."""
    src = paths.segments_file(film, strategy)
    segments = list(read_jsonl(src, Segment))
    if not segments:
        log.warning("%s/%s: no segments — run `lfvqa segments.detect` first", film, strategy)
        return 0
    if limit:
        segments = segments[:limit]

    dialogue = dialogue_by_segment(film, segments) if with_dialogue else {}

    identified: dict = {}
    if tier in identity.ANNOTATED_TIERS:
        if mode != "video":
            # There are no annotated stills. Captioning keyframes under this tier
            # would read the plain stills and report the `none` floor as `drawn`.
            raise SystemExit(
                f"--identity {tier} is a video-mode tier: the names are drawn on "
                f"the clip, and `--mode {mode}` reads stills that carry none.")

        from ..annotated import run as annotate_stage

        identified = annotate_stage.names_by_segment(film, strategy)
        if not identified:
            log.error("%s/%s: no annotated clips at %s. Run `lfvqa annotate --film "
                      "%s --strategy %s` first — this tier has NO fallback to the "
                      "plain clip, because captioning that would silently produce "
                      "the `none` tier under this tier's name.", film, strategy,
                      paths.annotated_manifest(film, strategy).parent, film, strategy)
            raise SystemExit(2)
        named = sum(1 for v in identified.values() if v)
        log.info("%s/%s: %d/%d annotated clip(s) carry a drawn name (%d%%)",
                 film, strategy, named, len(identified),
                 round(100 * named / max(1, len(identified))))
    elif tier in identity.IDENTIFY_TIERS:
        from lfvqa.identity import project as identity_stage

        # No inline fallback, and that is deliberate. The fallback this replaced
        # was a VLM call, and the whole claim of this tier is that no VLM
        # recognises anything — falling back to one for the segments the face
        # spine missed would silently make it a hybrid and confound the
        # comparison it exists to make. A segment with no face has nobody in it
        # as far as this tier is concerned.
        identified = identity_stage.load(film, strategy, mode)
        if identified:
            named = sum(1 for v in identified.values() if v)
            log.info("%s/%s: reusing the face spine — %d/%d segment(s) carry a "
                     "name (%d%%)", film, strategy, named, len(identified),
                     round(100 * named / max(1, len(identified))))
        else:
            log.error("%s/%s: no identity table at %s. Run `lfvqa identity --film %s "
                      "--strategy %s` first — this tier has NO inline fallback, "
                      "because captioning without it would silently produce the "
                      "`none` tier under a different name.", film, strategy,
                      paths.identity_file(film, strategy, mode,
                                          identity_stage.TIER).name, film, strategy)
            raise SystemExit(2)

    if tier not in ("none",) + identity.ANNOTATED_TIERS:
        # Say up front how much the tier can possibly reach. On a film where 43%
        # of windows carry a resolved speaker, no prompt makes the other 57% less
        # anonymous, and a result read without that number looks like a weak model.
        cov = identity.coverage(film, segments)
        log.info("%s: identity=%s — %d%% of segments have dialogue, %d%% have a "
                 "resolved speaker (%d/%d)", film, tier, cov["pct_dialogue"],
                 cov["pct_speaker"], cov["with_speaker"], cov["segments"])
    failures = 0
    nonlocal_named = [0]   # segments where pass 1 identified at least one character

    def one(segment: Segment) -> Optional[Caption]:
        nonlocal failures
        # Resolve WHO this segment was said to contain before addressing the cache:
        # the names are part of the key (see `names_digest`), so they have to be
        # known first. Reading them from the identity file is free; the inline
        # fallback is its own cached call, so this costs nothing on a re-run.
        present: Optional[List[str]] = None
        if tier in identity.ANNOTATED_TIERS:
            # Absence means the clip was never drawn — a hole in the run, not an
            # empty segment. `names_by_segment` returns only completed rows, so a
            # missing key is a segment whose clip does not exist and cannot be
            # captioned; captioning it from the plain clip is exactly the silent
            # tier collapse this whole path guards against.
            if segment.segment_id not in identified:
                failures += 1
                log.warning("%s: %s has no annotated clip — skipped", film,
                            segment.segment_id)
                return None
            present = identified[segment.segment_id]
            if present:
                nonlocal_named[0] += 1
        elif tier in identity.IDENTIFY_TIERS:
            # A segment absent from the table is a segment with nobody in it, not
            # a segment to go and identify: the spine writes a row per segment,
            # including the empty ones, precisely so those two cases stay apart.
            present = identified.get(segment.segment_id, [])
            if present:
                nonlocal_named[0] += 1

        key = cache_key(film, segment, mode, with_dialogue, model, tier, present)
        cached = None if force else get_cached_response(key)
        if cached is not None:
            text = cached["text"]
        else:
            try:
                text = caption_segment(client, film, segment, mode,
                                       dialogue.get(segment.segment_id), tier, present)
            except Exception as exc:   # one bad segment must not kill the film
                log.error("%s/%s: %s failed: %s", film, strategy, segment.segment_id, exc)
                failures += 1
                return None
            save_to_cache(key, {"text": text})
        return Caption(segment_id=segment.segment_id, t_start=segment.t_start,
                       t_end=segment.t_end, text=text, model=model,
                       strategy=segment.strategy, mode=mode,
                       dialogue=dialogue.get(segment.segment_id))

    captions = [c for c in parallel_map(one, segments, concurrency=concurrency,
                                        desc=f"caption {film}/{strategy}") if c]
    out = paths.captions_file(film, strategy, mode, models.artifact_slug(model), tier)
    n = write_jsonl(out, captions)
    if tier in identity.IDENTIFY_TIERS:
        log.info("%s/%s: identification named someone in %d/%d segment(s) (%d%%)",
                 film, strategy, nonlocal_named[0], len(segments),
                 round(100 * nonlocal_named[0] / max(1, len(segments))))
    if n < len(segments):
        # A caption count without its denominator is unreadable, and a short
        # transcript is not a smaller transcript — it is a film with minutes
        # missing from the middle, which no downstream stage can detect. The
        # answering model is explicitly told the document is "the complete record
        # available to you", so a gap becomes a confident statement that nothing
        # happened there. `failures` counts only the segments that raised; this
        # catches a shortfall by any route.
        got = {c.segment_id for c in captions}
        missing = [s.segment_id for s in segments if s.segment_id not in got]
        log.warning("%s/%s: transcript is SHORT — %d of %d segment(s) have no "
                    "caption (%s%s). Re-run this command; the captions that "
                    "succeeded are cached, so only these cost anything.",
                    film, strategy, len(missing), len(segments),
                    ", ".join(missing[:8]), "…" if len(missing) > 8 else "")
    log.info("%s/%s: %d of %d segment(s) captioned%s -> %s", film, strategy, n,
             len(segments), f" ({failures} failed)" if failures else "", out)
    return n


def main() -> None:
    p = argparse.ArgumentParser(
        description="Describe every segment with a vision-language model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--film", nargs="+", help="Film slug(s). Default: every film with segments.")
    p.add_argument("--strategy", choices=STRATEGIES, action="append", default=None,
                   help="Repeatable. Default: every strategy already detected.")
    p.add_argument("--model", default=models.DEFAULT_CAPTIONER,
                   help="Registry key or HF id. `--list-models` shows the registry.")
    p.add_argument("--mode", choices=MODES, default="video",
                   help="What the model is shown. video needs a video-capable model.")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL,
                   help="vLLM OpenAI-compatible endpoint (env VLLM_BASE_URL).")
    p.add_argument("--concurrency", type=int, default=8,
                   help="Segments in flight. The server continuous-batches them; "
                        "video prompts are large, so this is lower than a text stage.")
    p.add_argument("--identity", choices=identity.TIERS, default="none",
                   help="What the captioner is told about WHO is on screen. "
                        "none: nothing (the measured floor). free: no roster and "
                        "no anti-naming clause. roster: the cast list, used only "
                        "when a person is unmistakable. faces: the face spine's "
                        "table (`lfvqa identity`) — recognition done properly, "
                        "once, off the video. drawn: the same recognition drawn "
                        "ON the clip (`lfvqa annotate`), so the model reads who is "
                        "who instead of inferring it. dialogue: the window's aligned "
                        "lines, unattributed. speakers: those lines WITH the "
                        "screenplay-resolved speaker — the direct test of the "
                        "coreference hypothesis, and an upper bound rather than "
                        "a fair arm, since it reads the screenplay.")
    p.add_argument("--with-dialogue", action="store_true",
                   help="Show the captioner the subtitle lines overlapping each "
                        "segment. Changes what the baseline measures — it is a "
                        "separate arm, and lands in a separate cache namespace.")
    p.add_argument("--limit", type=int, default=0, help="Cap segments per film (0 = all).")
    p.add_argument("--force", action="store_true", help="Ignore cached captions.")
    p.add_argument("--list-models", action="store_true", help="Print the registry and exit.")
    args = p.parse_args()

    if args.list_models:
        print(models.describe())
        return
    setup_logging("captions.caption")

    spec = models.resolve(args.model)
    # Fail here, not at call 4,000: vLLM drops a modality the model has no
    # encoder for, so a mismatch produces captions that describe nothing.
    models.check_supports(args.model, args.mode)
    served = spec.hf_id
    log.info("captioner %s (%s mode), endpoint %s", served, args.mode, args.base_url)

    films = args.film or paths.films_with("segments")
    if not films:
        raise SystemExit(f"No films have segments yet (looked in {paths.SEGMENTS_DIR}).")

    client = VLLMClient(model=served, base_url=args.base_url)
    total = 0
    for film in films:
        strategies = args.strategy or [
            s for s in STRATEGIES if paths.segments_file(film, s).exists()]
        for strategy in strategies:
            total += run_film(film, strategy, client, served, mode=args.mode,
                              with_dialogue=args.with_dialogue,
                              tier=args.identity,
                              concurrency=args.concurrency, force=args.force,
                              limit=args.limit)
    log.info("%d caption(s) across %d film(s)", total, len(films))
    sys.exit(0 if total else 1)


if __name__ == "__main__":
    main()
