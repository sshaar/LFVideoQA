"""Stage B4 — render one film as a single time-ordered text document.

    lfvqa textqa.transcript --film sinners-2025 --source srt
    lfvqa textqa.transcript --film sinners-2025 --source vlm --identity identify
    lfvqa textqa.transcript --film sinners-2025 --source vlm+srt-speaker --out auto

The document is *the* thing the baseline answers from, and what goes into it is
the headline ablation — see ``lfvqa.baselines.arms`` for the five sources. Pure text
manipulation over artifacts already on disk: no model, no video, no GPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List, Optional

from lfvqa import paths
from lfvqa.common.logging import get_logger, setup_logging

from .. import models
from ..arms import ALL_SOURCES, Arm
from ..schemas import Caption, TranscriptSegment, read_jsonl
from ..segments.detect import STRATEGIES
from ..segments.media import MODES

log = get_logger(__name__)


def timecode(seconds: float) -> str:
    """``4523.1`` -> ``01:15:23``.

    The transcript carries human timecodes, not raw floats, because the model
    reading it has to reason about *when* things happen relative to each other,
    and it does that far more reliably over ``01:15:23`` than over ``4523.1``.
    """
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def merge_adjacent(captions: Iterable[Caption], *, gap: float = 0.0
                   ) -> List[TranscriptSegment]:
    """Collapse consecutive captions with identical text into one segment.

    A dialogue scene cut back and forth between two faces yields a run of shots
    the captioner describes the same way. Left alone they become dozens of
    near-identical transcript lines, which both wastes context and makes a static
    conversation read like a long sequence of distinct events.

    ``gap`` allows a small silence between two runs to still merge; 0 means only
    literally adjacent captions merge.
    """
    out: List[TranscriptSegment] = []
    for cap in captions:
        text = cap.text.strip()
        if not text:
            continue
        if out and out[-1].text == text and cap.t_start - out[-1].t_end <= gap:
            out[-1].t_end = cap.t_end
            continue
        out.append(TranscriptSegment(t_start=cap.t_start, t_end=cap.t_end, text=text))
    return out


def render(segments: Iterable[TranscriptSegment]) -> str:
    """The transcript as the text-QA stage sees it.

    One line per segment, ``[hh:mm:ss-hh:mm:ss] description``. Flat and boring on
    purpose: any structure added here (act breaks, scene grouping, character
    names) is information the baseline did not earn from the video.
    """
    return "\n".join(f"[{timecode(s.t_start)}-{timecode(s.t_end)}] {s.text}"
                     for s in segments)


def render_verbatim(segments, film: str, *, speakers: bool = True) -> str:
    """Transcript with the aligned dialogue interleaved WORD FOR WORD.

    Measured on blink-twice: a captioner handed the line "if anyone hurts one of
    my girls, call me" wrote "mentions telling others to call her if anyone
    interferes" — and the rubric wanted "directly promises violent retaliation".
    The summary is faithful and useless: per-shot compression is exactly where
    the propositional content the questions test gets destroyed.

    So the caption keeps its job — what is on screen — and the dialogue is
    carried through unsummarised. Nothing here is generated: these are the
    subtitle cues the film ships with, placed under the segment they were spoken
    in.

    ``speakers`` attributes each line where the screenplay alignment resolved
    one. It is a separate source (``vlm+srt`` vs ``vlm+srt-speaker``) rather than
    a default, because the speaker labels come from the screenplay and a model
    watching the film does not have them — mixing the two into one arm is how an
    upper bound gets reported as a baseline.
    """
    from lfvqa.baselines.captions import identity as ident

    out = []
    for s in segments:
        out.append(f"[{timecode(s.t_start)}-{timecode(s.t_end)}] {s.text}")
        w = ident.window(film, s.t_start, s.t_end)
        for speaker, text in w.lines:
            prefix = f"{speaker}: " if (speakers and speaker) else ""
            out.append(f"    {prefix}{text}")
    return "\n".join(out)


#: Header put above a subtitle-only transcript. The answering prompt claims the
#: document is "the complete record available to you", and for these sources that
#: record contains no picture at all — a model told it is reading a description of
#: a film will otherwise report the absence of visual detail as a finding about
#: the film rather than about its own input.
SRT_HEADER = (
    "This is the film's complete subtitle track: every line of spoken dialogue, "
    "in order, with the time it is spoken. There is no visual description of any "
    "kind — nothing about who is on screen, what they do, or where they are."
)
SRT_SPEAKER_HEADER = (
    "This is the film's complete subtitle track: every line of spoken dialogue, "
    "in order, with the time it is spoken and, where it could be resolved, the "
    "name of the character who speaks it. An unlabelled line is one whose speaker "
    "is unknown. There is no visual description of any kind."
)


def render_srt(film: str, *, speakers: bool) -> str:
    """The film's subtitles as the transcript. No VLM, no video, no captions.

    The floor for anything claiming to need vision, and it costs nothing to run —
    which is exactly why it has to be in the table. A vision baseline that does
    not beat the subtitle track has not demonstrated that it saw anything.

    One line per cue with its own timecode, rather than cues bucketed into the
    segmentation's windows: the subtitles are the transcript here, and imposing
    the caption grid on them would blur two adjacent lines into one timestamp for
    no gain. ``speakers=True`` is the single-variable contrast — same lines, same
    order, same timecodes, names added.
    """
    from lfvqa.baselines.captions import identity as ident

    cues, _scenes = ident._load(film)
    if not cues:
        raise SystemExit(
            f"No alignment index for {film} at {paths.index_dir(film)} — the "
            f"subtitle sources read its cues.json. Run `lfvqa align.build --film {film}`.")
    lines = [SRT_SPEAKER_HEADER if speakers else SRT_HEADER, ""]
    n_named = 0
    for cue in cues:
        text = (cue.get("text") or "").strip()
        if not text:
            continue
        speaker = (cue.get("speaker") or "").strip() if speakers else ""
        if speaker:
            n_named += 1
        prefix = f"{speaker}: " if speaker else ""
        lines.append(f"[{timecode(float(cue.get('t', 0.0)))}] {prefix}{text}")
    log.info("%s: %d subtitle cue(s)%s", film, len(lines) - 2,
             f", {n_named} with a resolved speaker "
             f"({round(100 * n_named / max(1, len(lines) - 2))}%)" if speakers else "")
    return "\n".join(lines)


def _screenplay_scenes(film: str) -> List[dict]:
    """The parsed screenplay's scenes, in order.

    ``screenplay_resolved.json`` is the coreference-resolved parse — one
    character is one name throughout — and it carries BOTH the scene events and
    the per-scene summary, so the full-text and summary arms read the same file
    and cannot drift onto different parses of the same film.
    """
    import json

    d = paths.script_dir(film)
    src = d / "screenplay_resolved.json"
    if not src.exists():
        src = d / "screenplay.json"
    if not src.exists():
        raise SystemExit(
            f"No parsed screenplay for {film} at {d} — the script sources read "
            f"screenplay_resolved.json. Parse it first: `lfvqa parse.submit`.")
    scenes = json.loads(src.read_text(encoding="utf-8")).get("scenes") or []
    if not scenes:
        raise SystemExit(f"{src} holds no scenes; the screenplay parse is empty.")
    return scenes


def _scene_title(scene: dict) -> str:
    """``### Scene 4 — INT. CONFERENCE ROOM - DAY``.

    Shared by both script sources on purpose: it is the scaffolding, and holding
    it identical is what makes full-text-against-summary a single-axis
    comparison rather than two differently formatted documents.
    """
    heading = str(scene.get("heading") or "").strip()
    number = scene.get("scene_number")
    title = f"Scene {number}" if number is not None else "Scene"
    return f"### {title}" + (f" — {heading}" if heading else "")


SCRIPT_HEADER = (
    "This is the film's complete screenplay: every scene in order, with its slug "
    "line, the action as written, and every line of dialogue attributed to the "
    "character who speaks it. It is the shooting script rather than a record of "
    "the finished film, so it states what was written to happen."
)


def render_script(film: str) -> str:
    """The film's own screenplay as the transcript. The dataset's sanity check.

    Every question in this corpus was drafted from the screenplay, so a model
    reading the screenplay is being asked to recover an answer from the document
    the answer came out of. That makes this arm a diagnostic of the QUESTIONS
    rather than of any perception stage: nothing here can be blamed on a
    captioner, a subtitle track, a face recogniser or a video encoder, because
    none of them is in the path. A question this arm cannot answer is a question
    no arm can answer, and it is a defect in the corpus rather than a result.

    It is an upper bound and ``Arm.reads_script`` marks it as one — a model
    watching the film has no screenplay. Ranking it beside the fair arms is
    exactly the error that flag exists to prevent.

    Two things are deliberately left out, and both would quietly change what is
    being measured:

    * **Timecodes.** The screenplay carries none of its own, and the
      subtitle-to-screenplay alignment that would supply them anchors only about
      half the scenes across this corpus. Importing it would put a
      half-populated axis into the one arm whose job is to be clean. Scene order
      is the film's order, which is all this document needs.
    * **The per-scene ``summary`` field.** It is written by a model in
      ``parse.summarize``, not by the screenwriter. Answering from a summary of
      the scene instead of the scene is a different experiment, and a much
      easier one.

    Reads ``screenplay_resolved.json`` — the coreference-resolved cast, so one
    character is one name throughout — and falls back to the raw parse.
    """
    scenes = _screenplay_scenes(film)
    lines: List[str] = [SCRIPT_HEADER, ""]
    n_dialogue = n_direction = 0
    for scene in scenes:
        lines.append(_scene_title(scene))
        for event in scene.get("events") or []:
            text = str(event.get("text") or "").strip()
            if not text:
                continue
            if event.get("type") == "dialogue":
                who = str(event.get("character") or "").strip()
                paren = str(event.get("parenthetical") or "").strip().strip("()")
                lines.append(f"{who} ({paren}): {text}" if who and paren
                             else f"{who}: {text}" if who else text)
                n_dialogue += 1
            else:
                lines.append(text)
                n_direction += 1
        lines.append("")
    log.info("%s: screenplay — %d scene(s), %d line(s) of dialogue, %d of action",
             film, len(scenes), n_dialogue, n_direction)
    return "\n".join(lines)


SUMMARY_HEADER = (
    "This is a scene-by-scene summary of the film: every scene in order, with "
    "its slug line and a short prose account of what happens in it. It is a "
    "summary rather than a record — no dialogue is quoted, and what a character "
    "says is reported only insofar as the summary chose to report it."
)


def render_script_summary(film: str) -> str:
    """One paragraph per scene: the screenplay compressed, in scene order.

    The compression twin of :func:`render_script`. Same films, same scenes, same
    scaffolding — the scene number and slug line are rendered by the same helper
    — so the only thing that differs between the two arms is whether a scene
    arrives as its full text or as its summary. That makes the pair a real
    single-axis ablation, and it asks on the screenplay side the question the
    caption ladder asks on the video side: **how much of what these questions
    test survives summarisation?**

    The prediction worth writing down before the number exists: these questions
    are about who believed what and when, and the measured failure of the caption
    arms is that per-shot compression destroys exactly that. "Promises violent
    retaliation" became "mentions telling others to call her". A scene summary is
    a far gentler compression than a per-shot caption, but it is compression of
    the same kind, and this arm prices it against an uncompressed control that
    the caption ladder has never had.

    The summaries are written by a model in ``lfvqa parse.summarize``, so this arm
    reads generated text where ``script`` reads the screenwriter's. It is still
    an upper bound — the summary is of the screenplay, which a model watching the
    film does not have.
    """
    scenes = _screenplay_scenes(film)
    lines: List[str] = [SUMMARY_HEADER, ""]
    written = missing = 0
    for scene in scenes:
        summary = str(scene.get("summary") or "").strip()
        lines.append(_scene_title(scene))
        if summary:
            lines.append(summary)
            written += 1
        else:
            # Named, not dropped. A scene that vanishes silently reads as "nothing
            # happened here", which the answering prompt then states with
            # confidence — the same failure `check_coverage` exists to prevent on
            # the caption side.
            lines.append("(no summary available for this scene)")
            missing += 1
        lines.append("")
    if missing:
        log.warning("%s: %d of %d scene(s) have no summary — the document says so "
                    "per scene rather than dropping them", film, missing, len(scenes))
    log.info("%s: scene summaries — %d scene(s), %d summarised",
             film, len(scenes), written)
    return "\n".join(lines)


#: A transcript missing more than this fraction of the film is not a smaller
#: sample of it — it is a different document, and the answering prompt calls it
#: "the complete record available to you". 2% absorbs the handful of segments a
#: transient server error can cost; past that the gaps are structural.
MAX_MISSING_FRACTION = 0.02


def check_coverage(film: str, arm: Arm, n_captions: int) -> None:
    """Refuse to silently build a transcript with the middle of the film missing.

    The answering prompt states the document is the complete record, so a gap does
    not read as a gap — it reads as "nothing happened between 00:50 and 01:42",
    and the model says so confidently. The score then blames the captioner.

    This is the last gate before a truncated artifact becomes a published number,
    and it has to be here rather than in the callers: transcripts are built by the
    sync path, the batch path and the sweep's discovery loop, and a check in one of
    them is a check in none. A ``--limit`` smoke test left a 300-of-616 caption file
    on disk today; the cross-answerer sweep globs caption files, so it would have
    turned that into an arm and ranked it beside the complete ones.
    """
    total = 0
    segs = paths.segments_file(film, arm.strategy)
    if segs.exists():
        with open(segs, encoding="utf-8") as f:
            total = sum(1 for line in f if line.strip())
    if not total or n_captions >= total:
        return
    missing = total - n_captions
    detail = (f"{film} [{arm.transcript_id}]: {n_captions} of {total} segment(s) "
              f"captioned — {missing} missing ({100 * missing / total:.0f}% of the film)")
    if missing / total > MAX_MISSING_FRACTION:
        raise SystemExit(
            detail + ".\nRefusing to build a transcript with that much of the film "
            "absent: the answering prompt calls the document the complete record, "
            "so the gaps become confident claims that nothing happened.\n"
            f"Finish the pass first — the captions that succeeded are cached, so "
            f"only the missing segments cost anything:\n"
            f"  lfvqa caption --film {film} --strategy {arm.strategy} "
            f"--mode {arm.mode} --model {arm.captioner} --identity {arm.identity}")
    log.warning("%s — small enough to proceed, but the timeline has holes.", detail)


def build(film: str, arm: Arm, *, merge_gap: float = 0.0) -> str:
    """Render one arm's transcript for one film.

    The single place a source becomes text. Every answering path goes through it,
    so the batch path and the sync path cannot disagree about what an arm's
    transcript is — which they did while each assembled its own.
    """
    if arm.source == "srt":
        return render_srt(film, speakers=False)
    if arm.source == "srt-speaker":
        return render_srt(film, speakers=True)
    if arm.source == "script":
        return render_script(film)
    if arm.source == "script-summary":
        return render_script_summary(film)
    if arm.closed_book:
        # title: the title line. title-summary: the model's own summary, read
        # from cache/disk only — writing one needs a served model (textqa.run).
        from . import closedbook
        return closedbook.document(film, arm)

    src = paths.captions_file(film, arm.strategy, arm.mode,
                              models.artifact_slug(arm.captioner), arm.identity)
    captions = list(read_jsonl(src, Caption))
    if not captions:
        raise SystemExit(
            f"No captions for {film} at {src}. Run `lfvqa caption --film {film} "
            f"--strategy {arm.strategy} --mode {arm.mode} "
            f"--model {arm.captioner} --identity {arm.identity}` first.")
    check_coverage(film, arm, len(captions))
    captions.sort(key=lambda c: c.t_start)
    segments = merge_adjacent(captions, gap=merge_gap)
    log.info("%s [%s]: %d caption(s) -> %d segment(s)", film, arm.transcript_id,
             len(captions), len(segments))
    if arm.source == "vlm":
        return render(segments)
    return render_verbatim(segments, film,
                           speakers=arm.source == "vlm+srt-speaker")


def transcript_path(film: str, arm: Arm) -> Path:
    """Where ``--out auto`` writes.

    Named by the ARM, not just the film. Every source, captioner and identity tier
    produces a different document, and a single ``transcript.txt`` per film meant
    each run silently replaced the last — the file on disk belonged to whichever
    arm happened to run most recently, with nothing in it to say which.
    """
    return paths.CAPTIONS_DIR / film / f"transcript.{arm.transcript_id}.txt"


def main() -> None:
    p = argparse.ArgumentParser(
        description="Render one film as a single time-ordered transcript.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--film", required=True, nargs="+")
    p.add_argument("--source", choices=ALL_SOURCES, default="vlm",
                   help="What the transcript is made of. srt/srt-speaker/script/"
                        "script-summary need no captions at all; script is the "
                        "screenplay itself, an upper bound and the dataset's own "
                        "sanity check, and script-summary is that same screenplay "
                        "at one paragraph per scene; vlm+srt "
                        "interleaves the subtitle lines verbatim beneath each "
                        "caption, because summarising a line is where the "
                        "propositional content the questions test is lost.")
    p.add_argument("--strategy", choices=STRATEGIES, default="uniform")
    p.add_argument("--mode", choices=MODES, default="video")
    p.add_argument("--identity", default="none",
                   help="Which identity tier's captions to read (see `lfvqa caption "
                        "--identity`). Each tier is a separate artifact.")
    p.add_argument("--caption-model", default=models.DEFAULT_CAPTIONER,
                   help="Which captioner's output to read.")
    p.add_argument("--merge-gap", type=float, default=0.0,
                   help="Seconds of gap still allowed when merging repeated captions.")
    p.add_argument("--out", default="-",
                   help="Output file, 'auto' for "
                        "data/captions/<film>/transcript.<arm>.txt, or '-' for stdout.")
    args = p.parse_args()
    setup_logging("textqa.transcript")

    arm = Arm(source=args.source, strategy=args.strategy, mode=args.mode,
              captioner=args.caption_model, identity=args.identity)
    for film in args.film:
        text = build(film, arm, merge_gap=args.merge_gap)
        if args.out == "-":
            sys.stdout.write(text + "\n")
            continue
        path = transcript_path(film, arm) if args.out == "auto" else Path(args.out)
        paths.ensure(path)
        path.write_text(text, encoding="utf-8")
        log.info("wrote %s (%d chars)", path, len(text))


if __name__ == "__main__":
    main()
