"""One command that plans, submits and reports the whole baseline matrix.

    lfvqa baselines status                    # what exists, per film, per stage
    lfvqa baselines plan                      # the arms, and which are missing
    lfvqa baselines submit                    # queue every captioner's ladder
    lfvqa baselines submit --dry-run          # the sbatch lines, unsent
    lfvqa baselines submit --ladder-only      # just the primary captioner's tiers

Why this exists
---------------
The baseline is five stages, six identity tiers, five transcript sources, a dozen
captioners and a dozen answerers, over five films. Run by hand that is a hundred
shell lines whose order matters and whose failures are silent — the previous state
of this tree was exactly that, and it produced a corpus of answers in which 70% of
questions had been answered from a *different* question's cached reply, plus five
scored arms nobody could reconstruct the provenance of.

So: the matrix is data (``lfvqa.baselines.arms``), the per-model work is one Slurm
job, and this module is the only thing that decides what to run. Nothing here
knows a model name or a film name.

The GPU shape
-------------
One served model per job, sized from the registry's ``min_gpus``. Slurm then packs
as many jobs onto the node as its GPUs allow, so co-scheduling is the scheduler's
problem rather than a hand-written GPU-splitting script — and a job that needs two
cards never lands in a one-card allocation, which is how the last sweep died after
its queue wait and an 85-minute download.
"""

from __future__ import annotations

import os

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from lfvqa import paths
from lfvqa.common.logging import get_logger, setup_logging

from . import arms as arms_mod
from . import models
from .arms import Arm
from .captions.identity import TIERS
from .textqa.run import RUN_NAME as RUN_NAME_

log = get_logger(__name__)

#: The films the baseline runs on: every film that has both a video and questions.
#: Computed, not listed, so adding a film to the corpus needs no edit here.
def default_films() -> List[str]:
    src = paths.ANSWERS_DIR / "answers.jsonl"
    with_questions = set()
    if src.exists():
        with open(src, encoding="utf-8") as f:
            for line in f:
                try:
                    film = json.loads(line).get("film_id")
                except json.JSONDecodeError:
                    continue
                if film:
                    with_questions.add(film)
    return sorted(f for f in with_questions if paths.video_file(f) is not None)


#: Captioners the sweep serves. Every video-capable registry model that fits the
#: stated budget of two 80GB A100s, plus the image-only ones on the keyframes
#: axis — which is what that axis is for.
def sweep_captioners(max_gpus: int = 2, video_only: bool = False) -> List[str]:
    return [k for k, s in models.REGISTRY.items()
            if s.min_gpus <= max_gpus and (s.video or not video_only)]


#: The identity ladder, in order. Run in full on the primary captioner only: six
#: tiers over five films is six captioning passes, and paying that for every
#: captioner buys a cross-product nobody asked for.
LADDER = TIERS

#: What every OTHER captioner runs: the floor and the strongest video-only tier.
#: Two points is enough to rank captioners and to say whether identity helps that
#: model, at a third of the ladder's cost.
CAPTIONER_TIERS = ("none", "faces")

#: Hosted answerers for the cross-answerer slice. The strongest readers available,
#: so the "how much of the gap is the reader" question is answered against the
#: best available reader rather than against a mid-tier one.
BEST_HOSTED = ("gpt-5.6-sol", "gpt-5.4", "gpt-5.6-luna")


# --------------------------------------------------------------------------- #
# status
# --------------------------------------------------------------------------- #

def _lines(path: Path) -> int:
    """Records in a JSONL file, or 0. Cheap enough to call per cell."""
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def film_status(film: str, captioner: str, strategy: str = "uniform",
                mode: str = "video") -> Dict[str, object]:
    """Which prerequisites and artifacts exist for one (film, captioner).

    Artifact cells are **counts against the segment count**, not ticks. A
    captioning pass that lost segments writes a real file with a plausible name
    and a short transcript inside, and a tick cannot tell that apart from a
    complete one — while the answering prompt tells the model the transcript is
    "the complete record available to you", so a gap becomes a confident statement
    that nothing happened there. Observed: 690 of 692 identifications on
    fair-play, reported as "690 segment(s)" with nothing flagging the shortfall.
    """
    segs = paths.segments_file(film, strategy)
    n_seg = _lines(segs)
    media = paths.media_dir(film, strategy)
    n_media = len(list(media.glob("*.mp4"))) if media.is_dir() else 0
    return {
        "film": film,
        "video": paths.video_file(film) is not None,
        "srt": paths.subtitle_srt(film).exists(),
        "index": (paths.index_dir(film) / "cues.json").exists(),
        "cast": paths.character_bank(film).exists(),
        "segments": n_seg,
        "clips": n_media,
        # The face spine is captioner-independent — recognition is not re-paid
        # once per captioning model — so these two columns are per film, not per
        # (film, captioner) like everything around them.
        "identity": _lines(paths.identity_file(film, strategy, mode, "faces")),
        "appearances": _lines(
            paths.IDENTITY_DIR / film / f"appearances.{strategy}.{mode}.jsonl"),
        # Counted as CLIPS ON DISK rather than manifest rows: the manifest is
        # small and survives a scratch purge that takes the clips with it, and a
        # manifest without its clips is exactly the state in which `--identity
        # drawn` looks runnable and is not.
        "annotated": (len(list((paths.annotated_dir(film, strategy) / "clips")
                               .glob("*.mp4")))
                      if (paths.annotated_dir(film, strategy) / "clips").is_dir()
                      else 0),
        "captions": {t: _lines(paths.captions_file(
            film, strategy, mode, models.artifact_slug(captioner), t))
            for t in LADDER},
    }


def print_status(films: Sequence[str], captioner: str) -> None:
    rows = [film_status(f, captioner) for f in films]
    print(f"\nprerequisites and artifacts, captioner {captioner}")
    print("artifact columns are records / segments — a SHORT count is a hole in "
          "the timeline,\nnot a smaller sample, and nothing downstream can detect "
          "one.\n")
    print(f"{'film':<42} {'vid':>3} {'srt':>3} {'idx':>3} {'cast':>4} "
          f"{'segs':>5} {'clips':>10} {'identity':>10} {'appear':>8} {'drawn':>10}")
    for r in rows:
        print(f"{r['film']:<42} {_y(r['video']):>3} {_y(r['srt']):>3} "
              f"{_y(r['index']):>3} {_y(r['cast']):>4} {r['segments']:>5} "
              f"{_frac(r['clips'], r['segments']):>10} "
              f"{_frac(r['identity'], r['segments']):>10} "
              f"{r['appearances'] or '-':>8} "
              f"{_frac(r['annotated'], r['segments']):>10}")

    print("\ncaptions per identity tier (records / segments)\n")
    print(f"{'film':<42} " + " ".join(f"{t[:10]:>10}" for t in LADDER))
    for r in rows:
        print(f"{r['film']:<42} "
              + " ".join(f"{_frac(r['captions'][t], r['segments']):>10}"
                         for t in LADDER))

    no_cast = [r["film"] for r in rows if not r["cast"]]
    if no_cast:
        print(f"\nno TMDB cast bank: {', '.join(no_cast)} — there are no reference "
              f"photographs to bind a face cluster to, so every recurring person on "
              f"those films stays anonymous and the `faces` tier names nobody. "
              f"`lfvqa characters.fetch --slug <film>`.")
    undrawn = [r["film"] for r in rows
               if r["segments"] and not r["annotated"] and r["captions"].get("drawn")]
    if undrawn:
        print(f"\ncaptions under `drawn` but no annotated clips: "
              f"{', '.join(undrawn)} — the clips were purged from scratch after "
              f"the captions were written. The captions stay valid; re-running "
              f"the tier needs `lfvqa annotate --film <film>` again.")
    stale = [r["film"] for r in rows if r["segments"] and r["clips"] < r["segments"]]
    if stale:
        print(f"\nfewer clips than segments: {', '.join(stale)} — captioning will "
              f"raise FileNotFoundError per missing segment. "
              f"`lfvqa segments.media --film <film> --mode video`.")

    # The one thing worth interrupting a run for: an artifact that exists but is
    # incomplete. Re-running the stage is nearly free (the successful units are
    # cached), and leaving it is a transcript with minutes missing from the middle.
    short = []
    for r in rows:
        n = r["segments"]
        if not n:
            continue
        for label, got in [("identity", r["identity"]),
                           ("annotated clips", r["annotated"]),
                           *[(f"captions/{t}", r["captions"][t]) for t in LADDER]]:
            if 0 < got < n:
                short.append(f"{r['film']} {label}: {got}/{n}")
    if short:
        print(f"\nINCOMPLETE — re-run the stage; cached units cost nothing:")
        for s in short:
            print(f"  {s}")


def _y(v) -> str:
    return "y" if v else "-"


def _frac(got: int, total: int) -> str:
    """``616/616`` when whole, ``690/692 !`` when short, ``-`` when absent."""
    if not got:
        return "-"
    return f"{got}/{total}" + ("" if got >= total else " !")


# --------------------------------------------------------------------------- #
# plan
# --------------------------------------------------------------------------- #

def build_matrix(captioners: Sequence[str], *, hosted: Sequence[str] = BEST_HOSTED,
                 primary: str = arms_mod.PRIMARY_CAPTIONER) -> List[Arm]:
    """Every arm the sweep intends to produce, as slices rather than a product.

    Four slices, each varying one axis:

    1. **sources** — the headline ablation, on the primary captioner.
    2. **identity** — the full ladder, on the primary captioner.
    3. **captioners** — every servable VLM, at one tier, answered by itself.
    4. **answerers** — the primary transcript read by every local captioner and
       by the strongest hosted models.

    They overlap at their pivots on purpose: the primary captioner at the primary
    tier answered by itself appears in three of them, which is what makes the
    slices comparable to each other instead of four unrelated tables.
    """
    out: List[Arm] = []
    out += arms_mod.source_slice(captioner=primary)
    out += arms_mod.identity_slice(LADDER, captioner=primary)
    out += arms_mod.captioner_slice(captioners, identity=arms_mod.PRIMARY_IDENTITY)
    out += arms_mod.captioner_slice(captioners, identity="none")

    readers = list(dict.fromkeys(list(captioners) + list(hosted)))
    # The reader axis is swept over the primary VLM transcript AND over the two
    # subtitle sources. Leaving the subtitle floor out would report it at one
    # reader while every VLM arm got twelve — and "vision beat the subtitles"
    # would then be a claim about which reader each happened to get.
    for base in (Arm(source="vlm", captioner=primary,
                     identity=arms_mod.PRIMARY_IDENTITY),
                 Arm(source="srt"), Arm(source="srt-speaker"),
                 Arm(source="script"), Arm(source="script-summary")):
        out += arms_mod.answerer_slice(readers, base=base)
    return arms_mod.dedupe(out)


def answers_exist(arm: Arm) -> bool:
    from .textqa.run import out_path

    return out_path(arm).exists()


def print_plan(matrix: Sequence[Arm], films: Sequence[str]) -> None:
    todo = [a for a in matrix if not answers_exist(a)]
    print(f"\n{len(matrix)} arm(s) over {len(films)} film(s); "
          f"{len(matrix) - len(todo)} already have answers\n")
    print(arms_mod.describe(matrix))
    upper = [a for a in matrix if a.reads_script]
    if upper:
        print(f"\n{len(upper)} arm(s) read the screenplay (speaker labels) and are "
              f"UPPER BOUNDS, not fair baselines — report them separately:")
        for a in upper:
            print(f"  {a.id}")


# --------------------------------------------------------------------------- #
# submit
# --------------------------------------------------------------------------- #

LADDER_JOB = "slurm/baselines/ladder.sbatch"
ANSWER_JOB = "slurm/baselines/answer-sweep.sbatch"


def sbatch(script: str, *args: str, gpus: int, name: str, dry_run: bool,
           partition: str = os.environ.get("LFVQA_PARTITION", "gpu"), extra: Sequence[str] = ()) -> Optional[str]:
    cmd = ["sbatch", "--parsable", f"--partition={partition}",
           f"--gres=gpu:{gpus}", f"--job-name={name}", *extra, script, *args]
    if dry_run:
        print("  " + " ".join(cmd))
        return None
    if not shutil.which("sbatch"):
        raise SystemExit("sbatch is not on PATH; run this from a submit host.")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        log.error("submit failed for %s: %s", name, (res.stderr or "").strip())
        return None
    job = (res.stdout or "").strip()
    print(f"  submitted {name:<34} gpus={gpus} job={job}")
    return job


def submit(captioners: Sequence[str], films: Sequence[str], *,
           primary: str = arms_mod.PRIMARY_CAPTIONER, dry_run: bool = False,
           ladder_only: bool = False, answer_only: bool = False,
           partition: str = os.environ.get("LFVQA_PARTITION", "gpu")) -> List[str]:
    """Queue the sweep. Returns the job ids.

    Order matters only for the answer sweep, which reads transcripts the ladder
    jobs write — so it is submitted with a dependency on them rather than at a
    guessed later time.
    """
    jobs: List[str] = []
    film_args = list(films)

    if not answer_only:
        # The primary captioner runs the FULL ladder; it is the model every other
        # slice is measured against, so its tiers are the ones that have to exist.
        jid = sbatch(LADDER_JOB, primary, "--tiers", *LADDER, "--rounds", "2",
                     "--films", *film_args,
                     gpus=models.resolve(primary).min_gpus,
                     name=f"lfvqa-ladder-{primary}", dry_run=dry_run,
                     partition=partition)
        if jid:
            jobs.append(jid)

        if not ladder_only:
            for key in captioners:
                if key == primary:
                    continue
                spec = models.REGISTRY.get(key)
                if spec is None:
                    log.warning("%s is not in REGISTRY, so its GPU requirement is "
                                "unknown — skipping rather than guessing 1", key)
                    continue
                jid = sbatch(LADDER_JOB, key, "--tiers", *CAPTIONER_TIERS,
                             "--rounds", "1", "--films", *film_args,
                             gpus=spec.min_gpus, name=f"lfvqa-cap-{key}",
                             dry_run=dry_run, partition=partition)
                if jid:
                    jobs.append(jid)

    if not ladder_only:
        # The answer sweep reads every transcript on disk, so it must not start
        # before the captioning jobs finish. `afterany` rather than `afterok`:
        # one captioner failing should not cancel the reading of the eleven that
        # succeeded.
        dep = (["--dependency=afterany:" + ":".join(jobs)] if jobs and not dry_run
               else [])
        jid = sbatch(ANSWER_JOB, "--films", *film_args,
                     gpus=1, name="lfvqa-answer-sweep", dry_run=dry_run,
                     partition=partition, extra=dep)
        if jid:
            jobs.append(jid)
    return jobs


def print_results(films: Sequence[str]) -> None:
    """Every arm that has answers, and how complete each one is. No judging.

    The inventory you want before deciding what to score, and it is deliberately
    separate from scoring: judging is a spend and a shared-state operation, while
    "what did the overnight run actually produce" should cost nothing to ask.

    Films-covered is reported per arm because a partial arm is the normal outcome of
    an interrupted lane, and a mean over three films is not comparable to a mean
    over five. Upper bounds are marked, because an arm reading screenplay speaker
    labels is not a baseline and must not be ranked beside the fair ones.
    """
    from .arms import SOURCES
    from .schemas import BaselineAnswer, read_jsonl

    root = paths.run_dir(RUN_NAME_)
    if not root.is_dir():
        print(f"No runs yet under {root}.")
        return
    rows = []
    for d in sorted(root.iterdir()):
        ans = d / "answers.jsonl"
        if not (d.is_dir() and ans.exists()):
            continue
        if not any(d.name == s or d.name.startswith(s + ".") for s in SOURCES):
            continue                       # retired pre-fix arm; see retire-legacy-arms
        recs = list(read_jsonl(ans, BaselineAnswer))
        if not recs:
            continue
        by_film: Dict[str, int] = {}
        for r in recs:
            by_film[r.film_id] = by_film.get(r.film_id, 0) + 1
        source = recs[0].source
        upper = (source in arms_mod.SCRIPT_SOURCES
                 or recs[0].identity in ("dialogue", "speakers"))
        rows.append({"arm": d.name, "n": len(recs), "films": len(by_film),
                     "ctx": recs[0].context_strategy, "upper": upper,
                     "graded": (d / "grades.jsonl").exists()})

    if not rows:
        print("No current-scheme arms have answers yet.")
        return
    want = len(films)
    print(f"\n{len(rows)} arm(s) with answers. 'films' is out of {want}; a mean over "
          f"fewer\nis not comparable to a mean over all of them.\n")
    print(f"{'arm':<58} {'answers':>7} {'films':>6} {'graded':>6}  context")
    for r in sorted(rows, key=lambda r: (r["upper"], r["arm"])):
        mark = " *" if r["upper"] else ""
        print(f"{r['arm'] + mark:<58} {r['n']:>7} {r['films']:>4}/{want} "
              f"{_y(r['graded']):>6}  {r['ctx']}")
    if any(r["upper"] for r in rows):
        print("\n  * reads screenplay-resolved speaker labels — an UPPER BOUND, not a")
        print("    baseline. A model watching the film does not have those.")
    partial = [r for r in rows if r["films"] < want]
    if partial:
        print(f"\n{len(partial)} arm(s) cover fewer than {want} films — an "
              f"interrupted lane, or a film whose transcript was refused as "
              f"incomplete. Re-run the lane; cached work costs nothing.")


#: Where arms written before the question_id fix are moved. Not deleted: they are
#: evidence of what the defect looked like, and someone will want to check the
#: claim. Moved out of the glob, because `--all-arms` cannot tell them apart from
#: results and they have grades.jsonl sitting beside them.
RETIRED_DIR = "_retired-pre-question-id-fix"

RETIRED_README = """\
# Retired: answers written before the question_id fix

Every arm in this directory was produced while `lfvqa.baselines.textqa.prompts.
question_id` was `film_id|q_type|draft_index`. That tuple is a *bucket*, not an
identifier: the 699 corpus questions collapse into 211 of them.

Because the id was the answer cache key, 488 questions (70%) were never asked. Each
one replayed the cached answer to a *different* question in its bucket, and was then
graded against its own rubric. The result scores near zero without raising anything,
so it reads as a weak baseline rather than a broken join.

Sampled by hand: in `uniform.video.qwen3.5-27b.qwen3.5-27b`, the answer to "how did
Charlie determine what Cliff had done with Jerry's gun" is about a matching corner
suite and where Saaed Caine sits — a different question entirely.

**These numbers do not measure the baseline.** They are kept as evidence and moved
out of `discover_arms`'s reach. Nothing here should appear in a results table.

The current-scheme arm directories are named `<source>.…` — see
`lfvqa.baselines.arms`.
"""


def retire_legacy_arms(dry_run: bool = False) -> int:
    """Move pre-fix arm directories out of the scorer's glob. Returns how many."""
    import shutil

    root = paths.run_dir(RUN_NAME_)
    if not root.is_dir():
        return 0
    dest = root / RETIRED_DIR
    moved = 0
    for d in sorted(root.iterdir()):
        if not (d.is_dir() and (d / "answers.jsonl").exists()):
            continue
        if any(d.name == s or d.name.startswith(s + ".") for s in arms_mod.SOURCES):
            continue
        if dry_run:
            print(f"  would retire {d.name}")
            moved += 1
            continue
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "README.md").write_text(RETIRED_README, encoding="utf-8")
        target = dest / d.name
        if target.exists():
            shutil.rmtree(target)
        d.rename(target)
        print(f"  retired {d.name}")
        moved += 1
    if moved and not dry_run:
        print(f"\n{moved} arm(s) moved to {dest}/ with a README explaining why. "
              f"They are out of `--all-arms` now.")
    return moved


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--films", nargs="+", default=None,
                        help="Default: every film with a video and questions.")
    common.add_argument("--captioner", default=arms_mod.PRIMARY_CAPTIONER,
                        help="The primary captioner: the one every non-captioner "
                             "slice holds fixed.")
    common.add_argument("--max-gpus", type=int, default=2,
                        help="Only serve models needing at most this many GPUs.")
    common.add_argument("--video-only", action="store_true",
                        help="Skip the image-only models (they run --mode keyframes).")

    st = sub.add_parser("status", parents=[common],
                        help="What exists on disk, per film and per stage.")
    st.set_defaults(fn="status")

    pl = sub.add_parser("plan", parents=[common],
                        help="The arm matrix, and which arms are still missing.")
    pl.set_defaults(fn="plan")

    rs = sub.add_parser("results", parents=[common],
                        help="Inventory of arms that have answers, and how complete "
                             "each is. Read-only: no judging, no spend.")
    rs.set_defaults(fn="results")

    su = sub.add_parser("submit", parents=[common], help="Queue the sweep on Slurm.")
    su.add_argument("--dry-run", action="store_true",
                    help="Print the sbatch lines without submitting.")
    su.add_argument("--ladder-only", action="store_true",
                    help="Only the primary captioner's full identity ladder.")
    su.add_argument("--answer-only", action="store_true",
                    help="Only the cross-answerer sweep over transcripts already "
                         "on disk. No captioning.")
    su.add_argument("--partition", default=os.environ.get("LFVQA_PARTITION", "gpu"))
    su.set_defaults(fn="submit")

    rl = sub.add_parser("retire-legacy-arms",
                        help="Move arms written before the question_id fix out of "
                             "the scorer's reach (kept, with a README).")
    rl.add_argument("--dry-run", action="store_true")
    rl.set_defaults(fn="retire")

    args = p.parse_args()
    setup_logging("baselines.sweep")

    if args.fn == "retire":
        n = retire_legacy_arms(dry_run=args.dry_run)
        if not n:
            print("No legacy arms found; every arm directory uses the current scheme.")
        return

    films = args.films or default_films()
    if not films:
        raise SystemExit("No film has both a video and questions. See docs/dataset.md.")
    captioners = sweep_captioners(args.max_gpus, args.video_only)

    if args.fn == "status":
        print_status(films, args.captioner)
        return
    if args.fn == "results":
        print_results(films)
        return
    matrix = build_matrix(captioners, primary=args.captioner)
    if args.fn == "plan":
        print_plan(matrix, films)
        return
    print(f"\n{len(films)} film(s), {len(captioners)} captioner(s), "
          f"{len(matrix)} arm(s)\n")
    jobs = submit(captioners, films, primary=args.captioner, dry_run=args.dry_run,
                  ladder_only=args.ladder_only, answer_only=args.answer_only,
                  partition=args.partition)
    if not args.dry_run:
        print(f"\n{len(jobs)} job(s) queued. Watch: squeue -u $USER | "
              f"tail -f logs/ladder.*.out")


if __name__ == "__main__":
    main()
