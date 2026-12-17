"""Zero-shot: run the untrained policy through the simulation environment.

    lfvqa zeroshot --dry-run                       # what would run, calls nothing
    lfvqa zeroshot --gran fast --limit 5           # precomputed artifacts only
    lfvqa zeroshot --gran regular --concurrency 8  # live VLM behind every tool
    lfvqa zeroshot --gran fast --gran-override vqa=regular   # the ablation idiom
    lfvqa zeroshot.score --arm <arm-id>            # grade it on the same rubrics

This is the **RL baseline**: what the policy that GRPO will start from scores on
this benchmark before a single gradient step. Without it a training curve has no
zero, and "the agent improved" is unfalsifiable.

It is also the first thing that exercises the whole environment against real film
data, which is why it is worth running before any trainer exists. A tool that
returns the first twenty seconds of a two-hour film, a name resolver that silently
matches the wrong character, a budget that is spent on error steps — none of those
show up in a unit test, and all of them would land in a training run as a flat
reward curve that reads as a learning-rate problem.

What is written, per arm, under ``data/runs/agent-zeroshot/<arm>/``:

    answers.jsonl    one row per question: the answer plus what it cost
    rollouts.jsonl   the full trail per question — every call, every observation
    provenance.json  the arm, the models, the index version, the tool inventory

``answers.jsonl`` is joined to the rubrics on ``(film_id, question)`` exactly as
the baseline's is, because **the question text is the only unique identifier in
this dataset** — `q_type` is a type, and keying on it once made 70% of baseline
answers replay a different question's result. So the scorer here reuses the
baseline's own join and the same ``grade_one``, and the two numbers are comparable
by construction rather than by intention.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from lfvqa import paths
from lfvqa.baselines import models as bmodels
from lfvqa.baselines.schemas import read_jsonl, write_jsonl
from lfvqa.baselines.textqa.score import rubric_key
from lfvqa.common.concurrency import parallel_map
from lfvqa.common.logging import get_logger, setup_logging
from lfvqa.experiments.agent.loop import VideoAgent
from lfvqa.experiments.agent.model import GenerationParams, MainModel
from lfvqa.experiments.agent.client import OpenAIToolsClient
from lfvqa.experiments.film import IndexSpec, films_available
from lfvqa.experiments.env import EnvTask, VideoQAEnv, make_router
from lfvqa.experiments.tools.spec import Granularity
from lfvqa.experiments.agent.session import DEFAULT_MAX_TOOL_CALLS
from lfvqa.experiments.schemas import ToolName

log = get_logger(__name__)

RUN_NAME = "agent-zeroshot"

#: Tools that reach a model, per granularity — what the tool endpoint actually
#: carries, which is not obvious from the arm id and decides how to serve it.
MODEL_BACKED = {
    # browse_timeline reaches the tool model at EVERY tier since 2026-09-10
    # (user decision): it summarises the script at gold, the captions at fast,
    # the frames at regular. Text-only at gold and fast, so their servers can
    # still run --language-model-only.
    "gold": ("browse_timeline", "vqa"),
    "regular": ("browse_timeline", "vqa"),  # character_presence is the face spine (2026-09-10)
    "fast": ("browse_timeline", "vqa"),     # both text calls over the captions
}


# --------------------------------------------------------------------------- #
# the arm
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Arm:
    """Everything that changes the number, in the directory name.

    The baseline learned this the expensive way: an arm that cannot say which
    captioner, which identity tier and which answerer produced it is not a result,
    and two arms sharing a directory silently overwrite each other. Same rule here,
    plus the axes an agent has that a baseline does not — the tool-call budget and
    the per-tool granularity map (which realization answered each tool).
    """

    spec: IndexSpec = field(default_factory=IndexSpec)
    policy: str = ""
    #: default granularity for every tool.
    gran: str = "fast"
    #: sorted ``tool=granularity`` overrides — the ablation axis. In the arm id
    #: because moving one tool between tiers changes what the environment IS.
    gran_overrides: tuple = ()
    #: the VLM behind regular-tier tools ("" = none in the loop).
    tool_model: str = ""
    budget: int = DEFAULT_MAX_TOOL_CALLS
    #: Tools removed from the inventory, sorted. In the arm id because dropping a
    #: tool changes what the environment IS, not how it was run — an arm without
    #: `subtitle_search` is the video-only floor, and it must not share a directory
    #: with the arm that had it.
    dropped: tuple = ()
    #: Whether the policy generated with thinking mode on. An axis, not a detail:
    #: it changes both cost and what lands in `content`.
    thinking: bool = False

    def gran_tag(self) -> str:
        tag = f"g-{self.gran}"
        for item in sorted(self.gran_overrides):
            tool, _, gran = item.partition("=")
            tag += f"+{tool.replace('_', '')}-{gran}"
        return tag

    def model_backed_tools(self) -> tuple:
        """Enabled tools that reach a model, given this arm's granularity map.

        Not a property of the granularity alone: gold is a pure index lookup for
        five tools and an LLM read of the scene text for ``vqa``. Getting this
        wrong is an arm-id collision — two gold arms whose readers were different
        models would share a directory and silently overwrite each other, which is
        the exact failure the baseline paid for once.
        """
        per_tool = {t.value: self.gran for t in ToolName if t is not ToolName.invalid}
        for item in self.gran_overrides:
            tool, _, gran = item.partition("=")
            per_tool[tool] = gran
        dropped = set(self.dropped)
        return tuple(sorted(
            t for t, g in per_tool.items()
            if t not in dropped and t in MODEL_BACKED.get(g, ())))

    def uses_tool_model(self) -> bool:
        """Whether any enabled tool reaches a model at this arm's granularities."""
        return bool(self.model_backed_tools())

    @property
    def id(self) -> str:
        parts = ["env", self.spec.tag(), self.gran_tag()]
        if self.uses_tool_model() and self.tool_model:
            parts.append(f"tm-{bmodels.artifact_slug(self.tool_model)}")
        parts += [bmodels.artifact_slug(self.policy or "unknown"),
                  f"b{self.budget}" + ("+think" if self.thinking else "")]
        if self.dropped:
            parts.append("no-" + "-".join(t.replace("_", "") for t in self.dropped))
        return ".".join(parts)

    def enabled_tools(self) -> Optional[List[str]]:
        """The inventory, or None for all of it."""
        if not self.dropped:
            return None
        return [t.value for t in ToolName if t is not ToolName.invalid
                and t.value not in self.dropped]

    def as_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "spec": asdict(self.spec), "id": self.id}


def arm_dir(arm: Arm) -> Path:
    return paths.run_dir(RUN_NAME) / arm.id


# --------------------------------------------------------------------------- #
# records
# --------------------------------------------------------------------------- #

class AgentAnswer(BaseModel):
    """One question answered by the agent, with what the episode cost.

    Deliberately the same *joinable* shape as the baseline's answer row —
    ``film_id`` + ``question`` + ``answer`` — so one scorer grades both. The extra
    fields are the ones only an agent has, and they are what tells a bad answer
    from a bad episode: an answer written after zero tool calls and one written
    after fourteen are different failures.
    """

    example_id: str = ""
    film_id: str
    q_type: Optional[str] = None
    question: str
    answer: str
    arm: str = ""
    policy_model: str = ""
    n_tool_calls: int = 0
    n_steps: int = 0
    n_errors: int = 0
    stop_reason: str = ""
    tools_used: List[str] = Field(default_factory=list)
    granularities: List[str] = Field(default_factory=list)
    elapsed_s: float = 0.0


# --------------------------------------------------------------------------- #
# questions
# --------------------------------------------------------------------------- #

def default_questions() -> Path:
    """The dataset the agent is measured on: ``data/qa/claims/dataset.jsonl``.

    Until 2026-09-09 this pointed at the v1 corpus (``qa/answers/answers.jsonl``,
    retired 2026-08-20), which is what both granularity-era sweeps ran on. The
    claims dataset is the one every baseline is graded against (94 films / 6,327
    questions, all gold-gated), so an agent number that is not on it cannot be
    compared to anything. Same fields (``example_id``, ``film_id``, ``q_type``,
    ``question``); the ``answer`` and ``claims`` on each record are never read.
    """
    return paths.CLAIMS_DIR / "dataset.jsonl"


def load_questions(films: Optional[Sequence[str]] = None, limit: int = 0,
                   q_types: Optional[Sequence[str]] = None,
                   src: Optional[Path] = None) -> List[dict]:
    """The benchmark's questions, in file order.

    Only the question fields are read. ``gold_answer`` is in the very same record
    and is never returned: the environment must not be able to see it, and the
    cheapest way to guarantee that is not to load it.

    ``src`` overrides the file, exactly as ``baselines.textqa.run.load_questions``
    does and for the same reason: the agent has to be answerable on a *candidate*
    question set — a v2 curated file, say — that has no v1 rubrics beside it. The
    four fields read are present on a draft record, and the tool cache is keyed on
    the observation rather than the question, so pointing this at a new set can
    never replay the old one's answers. Keep the two loaders' overrides spelled
    the same way; the baseline and the agent are compared on one join, and a set
    only one of them can be pointed at is a comparison nobody can make.
    """
    src = Path(src) if src else default_questions()
    if not src.exists():
        raise SystemExit(f"No questions at {src}. Generate the dataset first — "
                         f"see docs/dataset.md.")
    keep_films = set(films) if films else None
    keep_types = set(q_types) if q_types else None
    out: List[dict] = []
    with open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not (rec.get("film_id") and rec.get("question")):
                continue
            if keep_films and rec["film_id"] not in keep_films:
                continue
            if keep_types and rec.get("q_type") not in keep_types:
                continue
            out.append({k: rec.get(k) for k in
                        ("example_id", "film_id", "q_type", "draft_index", "question")})
    if limit:
        # Per film, not off the top: a global head would run one film and report a
        # corpus number, and film effects here are larger than most arm effects.
        by_film: Dict[str, List[dict]] = {}
        for rec in out:
            by_film.setdefault(rec["film_id"], []).append(rec)
        out = [r for film in sorted(by_film) for r in by_film[film][:limit]]
    return out


def answerable_films(spec: IndexSpec, src: Optional[Path] = None,
                     gran: str = "fast") -> List[str]:
    """Films the environment can serve AND the benchmark has questions for.

    What "can serve" means depends on the arm's default granularity: gold needs a
    built alignment index, regular needs the video itself, fast needs captions +
    the subtitle index. An override can still make one tool fail on one film —
    that surfaces as an error step, not a silently missing film.
    """
    if gran == Granularity.gold.value:
        from lfvqa.dataset.align.store import available_indices
        served = set(available_indices())
    elif gran == Granularity.regular.value:
        from lfvqa import paths
        served = ({p.stem for p in paths.VIDEO_DIR.glob("*")
                   if p.suffix in (".mp4", ".mkv", ".webm", ".mov")}
                  if paths.VIDEO_DIR.is_dir() else set())
    else:
        served = set(films_available(spec))
    asked = {rec["film_id"] for rec in load_questions(src=src)}
    return sorted(served & asked)


# --------------------------------------------------------------------------- #
# the sweep
# --------------------------------------------------------------------------- #

def run_arm(questions: List[dict], arm: Arm, *, router, client,
            concurrency: int = 4, out_dir: Optional[Path] = None,
            resume: bool = True) -> Dict[str, Any]:
    """Roll out every question once and write the arm's answers + trails."""
    out_dir = Path(out_dir) if out_dir else arm_dir(arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    answers_path, rollouts_path = out_dir / "answers.jsonl", out_dir / "rollouts.jsonl"

    done: Dict[str, AgentAnswer] = {}
    if resume:
        done = {rubric_key(a.film_id, a.question): a
                for a in read_jsonl(answers_path, AgentAnswer)}
        pending = [q for q in questions
                   if rubric_key(q["film_id"], q["question"]) not in done]
        if done:
            log.info("resuming: %d already answered, %d to go", len(done), len(pending))
    else:
        pending = list(questions)

    failures: List[str] = []
    #: Serializes the per-answer checkpoint appends below. parallel_map runs
    #: `one` on a thread pool, and two threads interleaving inside one line of
    #: JSONL would corrupt the row for both.
    write_lock = threading.Lock()

    def one(rec: dict) -> Optional[AgentAnswer]:
        task = EnvTask.from_record(rec)
        env = VideoQAEnv(router=router, max_tool_calls=arm.budget)
        agent = VideoAgent(client=client, env=env, max_steps=arm.budget)
        started = time.monotonic()
        try:
            roll = agent.run(task.film_id, task.question, example_id=task.example_id)
        except Exception as exc:
            # One bad question must not take down a 519-question sweep, and a
            # sweep that silently drops it would report a smaller n as though it
            # were a result. Recorded, counted, and visible in the summary.
            log.error("%s: rollout failed: %s", task.example_id or task.question[:60], exc)
            failures.append(f"{task.film_id}: {exc}")
            return None
        elapsed = time.monotonic() - started
        answer = AgentAnswer(
            example_id=task.example_id, film_id=task.film_id, q_type=task.q_type,
            question=task.question, answer=roll.answer, arm=arm.id,
            policy_model=str(roll.stats.get("main_model", "")),
            n_tool_calls=int(roll.stats.get("n_tool_calls", 0)),
            n_steps=int(roll.stats.get("n_steps", 0)),
            n_errors=int(roll.stats.get("n_errors", 0)),
            stop_reason=str(roll.stats.get("stop_reason", "")),
            tools_used=sorted({s.tool.value for s in roll.trail}),
            granularities=list(roll.stats.get("granularities", [])),
            elapsed_s=round(elapsed, 2))
        # Checkpoint THIS answer before returning. A sweep of 3,000+ questions
        # runs for many hours, and writing only at the end means a wall-clock
        # kill loses every rollout AND leaves resume nothing to resume from —
        # the run pays twice for work it already did. Appending per answer costs
        # one flush per question and makes the budget spent so far survivable.
        with write_lock:
            with open(answers_path, "a", encoding="utf-8") as fh:
                fh.write(answer.model_dump_json() + "\n")
            with open(rollouts_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({**roll.model_dump(mode="json"),
                                     "elapsed_s": round(elapsed, 2)},
                                    ensure_ascii=False, default=str) + "\n")
        return answer

    fresh = [a for a in parallel_map(one, pending, concurrency=concurrency,
                                     desc=f"rollout {arm.id}") if a]

    # Rewrite the file once at the end, deduped by the same key resume uses. The
    # appends above are the crash-safe record and may hold a question twice (a
    # resumed run re-answering one it had already written); this collapses them
    # so the arm on disk is one row per question, last write winning.
    merged_by_key = {rubric_key(a.film_id, a.question): a
                     for a in list(done.values()) + fresh}
    merged = list(merged_by_key.values())
    write_jsonl(answers_path, merged)

    summary = summarise(merged, arm, failures)
    (out_dir / "provenance.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("%d answer(s) this run, %d in the arm -> %s", len(fresh), len(merged),
             answers_path)
    return summary


def summarise(answers: Sequence[AgentAnswer], arm: Arm,
              failures: Sequence[str] = ()) -> Dict[str, Any]:
    """Episode-level facts about the arm — no judge, no rubric, no spend.

    Worth reading before any graded number. A sweep where most episodes stop at
    ``no_answer``, or make zero tool calls, is not measuring the benchmark; it is
    measuring whether the policy can drive the tool protocol at all, and grading it
    would attribute a protocol failure to the task.
    """
    n = len(answers)
    stops = Counter(a.stop_reason for a in answers)
    tools = Counter(t for a in answers for t in a.tools_used)
    answered = [a for a in answers if a.answer.strip()]
    return {
        "arm": arm.as_dict(),
        "n": n,
        "answered": len(answered),
        "films": dict(Counter(a.film_id for a in answers)),
        "stop_reason": dict(stops),
        "mean_tool_calls": round(sum(a.n_tool_calls for a in answers) / max(1, n), 2),
        "mean_errors": round(sum(a.n_errors for a in answers) / max(1, n), 2),
        "zero_tool_answers": sum(1 for a in answered if a.n_tool_calls == 0),
        "tool_use": dict(tools.most_common()),
        "mean_answer_words": round(
            sum(len(a.answer.split()) for a in answered) / max(1, len(answered)), 1),
        "mean_elapsed_s": round(sum(a.elapsed_s for a in answers) / max(1, n), 2),
        "failures": list(failures)[:20],
        "n_failures": len(failures),
    }


def print_summary(summary: Dict[str, Any]) -> None:
    arm = summary["arm"]
    print(f"\narm  {arm['id']}")
    print(f"     policy={arm['policy']}  budget={arm['budget']}  gran={arm['gran']}"
          + (f"  overrides={','.join(arm['gran_overrides'])}" if arm['gran_overrides'] else ""))
    print(f"\n{summary['answered']}/{summary['n']} questions answered  "
          f"({summary['mean_tool_calls']} tool calls, {summary['mean_errors']} errors, "
          f"{summary['mean_elapsed_s']}s per question)")
    if summary["zero_tool_answers"]:
        # The leak the whole environment exists to prevent: an answer with no tool
        # call was written from the model's memory of the film, not from evidence.
        print(f"\n!!  {summary['zero_tool_answers']} answer(s) used NO tool at all — "
              f"those came from the model's priors, not from the film")
    print("\nstop reason:  " + "  ".join(f"{k}={v}" for k, v in summary["stop_reason"].items()))
    print("tools used:   " + "  ".join(f"{k}={v}" for k, v in summary["tool_use"].items()))
    if summary["n_failures"]:
        print(f"\n{summary['n_failures']} rollout(s) raised; first: {summary['failures'][0]}")
    print(f"\nmean answer length {summary['mean_answer_words']} words")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def add_arm_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--film", nargs="+", help="Film slug(s). Default: every film the "
                                             "environment can serve that has questions.")
    p.add_argument("--limit", type=int, default=0, help="Cap questions PER FILM (0 = all).")
    p.add_argument("--q-type", nargs="+", help="Restrict to these question types (Q1..N3).")
    p.add_argument("--questions", type=Path, default=None, metavar="JSONL",
                   help="Read questions from this file instead of the claims "
                        "dataset (data/qa/claims/dataset.jsonl). Any record with "
                        "film_id and question works.")
    p.add_argument("--caption-model", default=bmodels.DEFAULT_CAPTIONER,
                   help="Which captioner's transcript the timeline and find_clips read.")
    p.add_argument("--caption-identity", default="none",
                   help="Identity tier the captions were WRITTEN with. Leave at 'none': "
                        "naming inside captions measured worse than naming through the "
                        "identity tools (see the module docstring of backends/index/film.py).")
    p.add_argument("--identity-tier", default="faces",
                   help="Where character_presence gets names (fast tier).")
    p.add_argument("--budget", type=int, default=DEFAULT_MAX_TOOL_CALLS,
                   help="Tool calls allowed per question.")
    p.add_argument("--drop-tool", nargs="+", default=[], metavar="TOOL",
                   choices=[t.value for t in ToolName if t is not ToolName.invalid],
                   help="Remove tools from the inventory. E.g. `--drop-tool "
                        "subtitle_search transcribe` is the video-only floor.")
    p.add_argument("--gran", default="fast", choices=("gold", "regular", "fast"),
                   help="Default granularity for every tool: gold = the "
                        "time-stamped screenplay (SFT-only; refused as a "
                        "measurement), regular = a live VLM over cut clips, "
                        "fast = precomputed per-film artifacts.")
    p.add_argument("--gran-override", action="append", default=[],
                   metavar="TOOL=GRAN",
                   help="Move ONE tool off the default granularity (repeatable), "
                        "e.g. --gran-override vqa=regular. The ablation axis.")
    p.add_argument("--tool-model", default="",
                   help="The VLM behind regular-tier tools ($LFVQA_TOOL_MODEL).")
    p.add_argument("--tool-base-url", default=None,
                   help="Endpoint serving the tool VLM ($LFVQA_TOOL_BASE_URL).")
    p.add_argument("--policy-model", default=None, help="The agent's model (LFVQA_MAIN_MODEL).")
    p.add_argument("--policy-base-url", default=None, help="The agent's endpoint (LFVQA_MAIN_BASE_URL).")
    p.add_argument("--max-tokens", type=int, default=2048,
                   help="Per-TURN generation cap. The transport's 32768 default is "
                        "for one-shot passes: a server reserves it out of the "
                        "context window, so on a 40k model it leaves 8k for input "
                        "and the loop 400s the moment a trail grows past that.")
    p.add_argument("--thinking", action="store_true",
                   help="Generate with thinking mode on, with Qwen's thinking "
                        "sampling profile; off sends the instruct profile. Off, "
                        "a turn is the bare tool call (~50 tokens, measured "
                        "2026-09-09) and the trail carries no reasoning at all; "
                        "on, the reasoning is recorded on each step and never "
                        "replayed. Serve WITHOUT --reasoning-parser: on a long "
                        "trail an unclosed think block makes that parser "
                        "swallow the tool call, and the loop splits the block "
                        "itself.")


def _refuse_hosted_tools(base_url: Optional[str], gran: str,
                         overrides: Sequence[str] = ()) -> None:
    """Experiments run on the local Qwen stack; only S4 trace generation is hosted.

    Enforced rather than documented because the failure is silent and expensive:
    a gold arm whose vqa reader points at api.openai.com still produces answers,
    still writes a plausible arm directory, and is not the measurement the arm id
    claims — it is a different model inside the evidence channel, billed per call.
    ``lfvqa qa.trace`` is where a hosted endpoint belongs (user convention,
    2026-09-01: S4 is OpenAI, experiments are Qwen).
    """
    if not base_url or "api.openai.com" not in base_url:
        return
    grans = {gran} | {o.partition("=")[2] for o in overrides}
    reaching = sorted({t for g in grans for t in MODEL_BACKED.get(g, ())})
    raise SystemExit(
        f"refusing to run: the tool endpoint is {base_url}, which is hosted "
        f"OpenAI.\nAt granularity {gran!r} that endpoint answers "
        f"{', '.join(reaching) or 'no tool'} — inside the arm's evidence channel.\n"
        f"Experiments run on the local Qwen stack: pass --tool-base-url "
        f"http://<node>:<port>/v1 (or export LFVQA_TOOL_BASE_URL). Hosted models "
        f"belong to `lfvqa qa.trace`, not here.")


def spec_from_args(args) -> IndexSpec:
    return IndexSpec(caption_model=args.caption_model,
                     caption_identity=args.caption_identity,
                     identity_tier=args.identity_tier)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Zero-shot: the untrained policy through the simulation environment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_arm_args(p)
    p.add_argument("--concurrency", type=int, default=4, help="Questions in flight.")
    p.add_argument("--no-resume", action="store_true",
                   help="Re-answer questions this arm already has answers for.")
    p.add_argument("--no-cache", action="store_true", help="Bypass the tool cache.")
    p.add_argument("--out", type=Path, default=None, help="Override the arm directory.")
    p.add_argument("--dry-run", action="store_true",
                   help="Report what would run — films, questions, arm — and stop.")
    args = p.parse_args()
    setup_logging("zeroshot")

    spec = spec_from_args(args)
    films = (list(args.film) if args.film
             else answerable_films(spec, args.questions, gran=args.gran))
    if not films:
        raise SystemExit(
            "No film has both questions and a built index. Needs captions "
            "(`lfvqa caption`) and a subtitle index (`lfvqa align.build`).")
    questions = load_questions(films, args.limit, args.q_type, src=args.questions)
    if not questions:
        raise SystemExit(f"No questions for {', '.join(films)}.")

    # The profile follows the mode. The first sweeps sent Qwen's THINKING
    # profile (temperature 1.0, presence penalty 1.5) with thinking switched
    # off, which is neither of Qwen's two recommendations; non-thinking turns
    # get the instruct profile (0.7 / 0.8 / 1.0), thinking turns the default.
    params = GenerationParams.for_endpoint(args.policy_base_url,
                                           instruct=not args.thinking)
    if params.max_tokens is not None:
        params.max_tokens = args.max_tokens
    if params.enable_thinking is not None:
        params.enable_thinking = args.thinking
    transport = MainModel(model=args.policy_model, base_url=args.policy_base_url,
                          params=params)
    from lfvqa.experiments.video import tool_base_url as default_tool_url
    from lfvqa.experiments.video import tool_model as default_tool_model
    tool_model = args.tool_model or default_tool_model()
    tool_base_url = args.tool_base_url or default_tool_url() or args.policy_base_url
    _refuse_hosted_tools(tool_base_url, args.gran, args.gran_override)
    arm = Arm(spec=spec, policy=transport.model, gran=args.gran,
              gran_overrides=tuple(sorted(args.gran_override)),
              tool_model=tool_model, budget=args.budget,
              dropped=tuple(sorted(args.drop_tool)), thinking=args.thinking)

    if args.dry_run:
        counts = Counter(q["film_id"] for q in questions)
        print(f"\narm       {arm.id}")
        print(f"policy    {transport.model} @ {transport.base_url}")
        print(f"gran      {args.gran}"
              + (f" ({', '.join(sorted(args.gran_override))})"
                 if args.gran_override else ""))
        print(f"tool VLM  {tool_model} @ {tool_base_url}"
              if arm.uses_tool_model() else "tool VLM  none")
        print(f"budget    {args.budget} tool calls/question")
        print(f"out       {args.out or arm_dir(arm)}")
        print(f"questions {args.questions or default_questions()}")
        print(f"\n{len(questions)} question(s) over {len(films)} film(s):")
        for film in films:
            print(f"    {film:<48} {counts.get(film, 0)}")
        print("\nNothing was called. Drop --dry-run to run it.")
        return

    router = make_router(args.gran, args.gran_override, spec=spec,
                         tools=arm.enabled_tools(), use_cache=not args.no_cache,
                         tool_model=tool_model, tool_base_url=tool_base_url)
    # The client keeps its OWN sampling params and passes them to the transport, so
    # setting them only on the transport silently does nothing — which is how three
    # rollouts still 400'd on a 32k output request after the cap was "fixed".
    client = OpenAIToolsClient(transport=transport, params=params)

    summary = run_arm(questions, arm, router=router, client=client,
                      concurrency=args.concurrency, out_dir=args.out,
                      resume=not args.no_resume)
    print_summary(summary)
    print(f"\ntrails beside the answers in {args.out or arm_dir(arm)}")
    print(f"grade it:  lfvqa zeroshot.score --arm {arm.id}")
    sys.exit(0 if summary["answered"] else 1)


if __name__ == "__main__":
    main()
