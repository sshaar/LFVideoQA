"""S4 — privileged-teacher rollout (QA_DATAGEN_DESIGN §4, prompt P3).

Rewritten 2026-08-31 with the granularity redesign: the teacher drives the same
in-process environment every experiment uses, with every tool at **gold**
granularity — answered from the time-stamped screenplay
(:class:`lfvqa.experiments.tools.host.ToolHost`, all-gold map).

**Model routing (user convention, 2026-09-01): S4 is OpenAI, experiments are
Qwen.** The teacher runs against ``$LFVQA_TEACHER_BASE_URL`` (api.openai.com by
default, key from the repo-root ``.env``), and gold vqa's scene reader defaults
onto the SAME endpoint — so an all-gold S4 run needs no GPU and no served model
anywhere. The Qwen stack (``LFVQA_MAIN_*`` policy, ``LFVQA_TOOL_*`` tool VLM)
belongs to `lfvqa zeroshot` / training, never here. Override the reader with
``--tool-model`` / ``--tool-base-url`` (e.g. a cheaper OpenAI model, or a local
Qwen when comparing).

    python -m lfvqa.dataset.qa.trace --sample 6                 # 6 questions, 2 rollouts each
    python -m lfvqa.dataset.qa.trace --all --rollouts 3

Reads ``output/answers/answers.jsonl`` (S2), writes ``output/traces/traces.jsonl``.

The teacher is the same ``VideoAgent`` a student runs: same system prompt, same
tool schemas, same router, session, and budget. The only differences are the
gold granularity map (which the student never sees — the tool *contracts* are
identical across granularities) and a hidden appendix (P3) telling it *where*
the evidence lives. That asymmetry is the whole design — an unprivileged model
wanders and produces trails full of noise, while a model handed the answer
produces trails that skip the search. P3 sits in between: privilege steers where
it looks, never what it may claim.

Every observation in a trace carries ``meta.granularity = "gold"``, and eval/RL
refuse such trails as measurements (``assert_measurable``): a gold trace is SFT
supervision, never a number.

Two consequences worth stating, because they look like bugs and are not:

*Dead ends are kept.* Gold retrieval genuinely misses — a search returns the
wrong scene, the script has no answer to a visual question. The trail keeps the
miss and the recovery, because a student trained only on clean trails never
learns to notice it is lost. §4 is explicit: never simulate failures, and if
>80% of a film's trails come out miss-free, suspect retrieval k rather than the
teacher.

*The appendix carries no annotation vocabulary.* Not even hidden. §4's sketch
passes scene ids; this passes the anchor's time window and the outline prose
instead. The teacher cannot leak an id it was never given, and it cannot call a
tool with one — the tools take seconds, not scene ids, so an id in the appendix
would be useless to it and dangerous in a thought.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

from lfvqa import paths
from lfvqa.dataset.qa.answer import ANSWER_DIR, _ensure_client

DEFAULT_MODEL = "gpt-5.5"
DEFAULT_ROLLOUTS = 2
DEFAULT_K_MAX = 16
DEFAULT_MAX_QUESTIONS = 40
TRACE_DIR = paths.QA_DIR / "traces"

#: Entry tools to vary rollouts by. §4 says vary entry tool *or* temperature; for a
#: hosted reasoning teacher temperature is not ours to set, so entry tool it is. Each
#: is a genuinely different way into the same question — dialogue-first vs map-first vs
#: who-was-there-first — so the sampled trails differ in structure, not just wording.
ENTRY_HINTS = [
    "Start by searching the dialogue for the moment in question.",
    "Start by browsing the timeline to orient yourself, then narrow in.",
    "Start by checking who is present around the moment in question.",
]

#: Vocabulary that must never appear in a thought or answer: it would mean the trail
#: is reasoning from annotations rather than from what the tools returned.
ANNOTATION_VOCAB = re.compile(
    r"\bs_\d{3}\b|\be_\d{3}_\d+\b|basis\[|\bpass\s?[123][ab]?\b|false_beliefs_held|"
    r"believed_by_c|new_or_changed|answer_outline|privileged|appendix", re.I)


def build_p3(ans: dict, k_max: int, entry_hint: str) -> str:
    """The privileged appendix. Everything here is hidden from the student."""
    anchor = ans["anchor"]
    claims = "\n".join(f"  - {c['claim']}" for c in ans.get("answer_outline", []) or [])
    budget = ans.get("name_budget", []) or []
    later = ans.get("named_later", []) or []
    forbidden = ans.get("forbidden_names", []) or []

    bindings = []
    if budget:
        bindings.append(f"Named on screen by this point: {', '.join(budget)}.")
    if later:
        bindings.append("Not named until later (an observation must establish them "
                        "before you use the name): "
                        + ", ".join(f"{d['name']} (~{d['named_at']:.0f}s)" for d in later))
    if forbidden:
        bindings.append(f"Never named anywhere in the film — describe them by what is "
                        f"visible, never by name: {', '.join(forbidden)}.")

    return f"""\
[PRIVILEGED — the student will never see this]
You already know where the evidence lives.
- The moment in question is at roughly {anchor['t_start']:.0f}-{anchor['t_end']:.0f}s.
- Evidence you are expected to end up supporting:
{claims}
- Name bindings: {' '.join(bindings) if bindings else 'none recorded.'}

Rules:
1. This privilege may only steer WHERE you look. Every claim in your thoughts and in
   your final answer must be supported by observations you have actually received in
   this session. If the tools do not show it, you may not assert it.
2. Behave like a skilled but naive viewer. Your visible reasoning must never reference
   this appendix, must never mention annotations or ids, and must never show certainty
   you have not earned from an observation.
3. Use a character's name only after an observation establishes it. Until then describe
   them by what is visible.
4. If a tool result is empty or off-target, say so in your reasoning and recover with a
   refined call. Do not pretend a miss was a hit, and do not fabricate around it.
5. Write your reasoning as ordinary message content on EVERY turn: one or two sentences
   saying what you are looking for and why, alongside the tool call. Never emit a tool
   call with no sentence attached. The trail you are producing IS the artifact being
   collected, and a step whose reason is invisible teaches nothing downstream.
6. You have {k_max} tool calls and each turn tells you how many remain. Answering is
   not free — stop searching while you still have budget and write the answer. A trail
   that spends every call and never answers is discarded whole; a shorter trail that
   answers is worth more than a thorough one that does not. {entry_hint}"""


def _leaks(roll) -> dict:
    """Mechanical leak signals. S5 does the real scrub; these rank rollouts cheaply."""
    thoughts = " ".join(s.thought or "" for s in roll.trail)
    vocab = sorted(set(ANNOTATION_VOCAB.findall(thoughts + " " + (roll.answer or ""))))
    return {"annotation_vocab": vocab}


def _forbidden_used(ans: dict, roll) -> List[str]:
    text = " ".join(s.thought or "" for s in roll.trail) + " " + (roll.answer or "")
    return [n for n in ans.get("forbidden_names", []) or []
            if re.search(r"\b" + re.escape(n) + r"\b", text, re.I)]


def score(ans: dict, roll) -> dict:
    """Rank one rollout. Not the S6 gate — a cheap proxy for picking among samples.

    Deliberately mechanical: an LLM judge here would cost as much as the rollout and
    would rank on fluency, which is exactly the bias §3.1 warns about. Real grading is
    the S3 rubric's job, against the answer, later.
    """
    stats = roll.stats or {}
    vocab = _leaks(roll)["annotation_vocab"]
    forbidden = _forbidden_used(ans, roll)
    answered = stats.get("stop_reason") == "answer" and bool((roll.answer or "").strip())
    n_calls = stats.get("n_tool_calls", 0)
    # A trail with no tool call is not a trail — the model answered from its own
    # priors, which is the failure the whole grounded pipeline exists to prevent.
    grounded = n_calls > 0
    errors = sum(1 for s in roll.trail if s.error)
    # A step whose thought is empty is a tool call with no visible reason, and the
    # thought is the half of the trail a student actually learns. Hosted reasoning
    # models emit their thinking into a channel the chat API never returns, so this
    # silently produces answer-shaped trails with nothing to distill — count it.
    thoughtless = sum(1 for s in roll.trail if not (s.thought or "").strip())
    return {
        "answered": answered, "grounded": grounded,
        "n_tool_calls": n_calls, "n_steps": len(roll.trail),
        "n_errors": errors, "n_thoughtless": thoughtless,
        "annotation_vocab": vocab, "forbidden_used": forbidden,
        "clean": (answered and grounded and not thoughtless
                  and not vocab and not forbidden),
    }


def _rank_key(scored: dict) -> tuple:
    # Prefer clean, then answered+grounded, then trails that actually worked for it
    # (more calls = more evidence), then fewer hard errors.
    return (scored["clean"], scored["answered"], scored["grounded"],
            -scored["n_thoughtless"], scored["n_tool_calls"], -scored["n_errors"])


def build_router(gran: str = "gold", gran_overrides: Optional[List[str]] = None,
                 tool_model: str = "", tool_base_url: Optional[str] = None):
    """The teacher's tool router: one shared host, all tools at gold by default.

    Built once and shared across the worker pool — the host loads each film's
    screenplay index lazily and holds no per-rollout state, so any number of
    concurrent teacher episodes can run through it. ``tool_model`` /
    ``tool_base_url`` name the model behind gold vqa's reader (and any
    regular-tier override); S4's default points them at the TEACHER endpoint,
    so an all-gold run is OpenAI end to end and needs no GPU anywhere.
    """
    from lfvqa.experiments.env import make_router

    return make_router(gran, gran_overrides or [], tool_model=tool_model,
                       tool_base_url=tool_base_url)


def _client(model: str):
    from lfvqa.experiments.agent.client import OpenAIToolsClient
    from lfvqa.experiments.agent.model import GenerationParams, MainModel

    base_url = os.environ.get("LFVQA_TEACHER_BASE_URL", "https://api.openai.com/v1")
    # for_endpoint picks the profile the endpoint will accept: the no-knobs
    # reasoning profile for api.openai.com, the Qwen thinking profile for a
    # local vLLM. Likewise the bearer: vLLM servers here expect literal EMPTY,
    # and would reject a real OpenAI key.
    params = GenerationParams.for_endpoint(base_url)
    hosted = "api.openai.com" in base_url
    if not hosted and params.max_tokens is not None:
        # The Qwen profile's 32768 was set for servers with headroom; a local
        # teacher often serves a tighter MAX_MODEL_LEN and vLLM rejects any
        # request whose cap exceeds it. A turn is a thought + one tool call
        # (+ thinking), so 4096 is generous and leaves context for the trail.
        params.max_tokens = min(params.max_tokens, 4096)
    transport = MainModel(model=model, base_url=base_url,
                          api_key=os.environ.get("OPENAI_API_KEY") if hosted else "EMPTY",
                          params=params)
    return OpenAIToolsClient(transport=transport, params=params)


def trace_for(ans: dict, rollouts: int, k_max: int, model: str, router) -> dict:
    """Sample N rollouts for one question; keep the best, summarize the rest."""
    from lfvqa.experiments.agent.loop import VideoAgent
    from lfvqa.experiments.env import VideoQAEnv

    _ensure_client()
    from lfvqa.dataset.qa.ids import example_id as _eid
    example_id = _eid(ans)

    samples = []
    for i in range(rollouts):
        hint = ENTRY_HINTS[i % len(ENTRY_HINTS)]
        env = VideoQAEnv(router=router, max_tool_calls=k_max)
        agent = VideoAgent(client=_client(model), env=env, max_steps=k_max)
        roll = agent.run(ans["film_id"], ans["question"], example_id=f"{example_id}_r{i}",
                         system_appendix=build_p3(ans, k_max, hint))
        samples.append((roll, score(ans, roll), hint))

    samples.sort(key=lambda s: _rank_key(s[1]), reverse=True)
    best, best_score, best_hint = samples[0]

    return {
        "film_id": ans["film_id"], "q_type": ans["q_type"], "holder": ans["holder"],
        "anchor": ans["anchor"], "draft_index": ans.get("draft_index", 0),
        "question": ans["question"], "gold_answer": ans["gold_answer"],
        "example_id": example_id,
        "teacher_answer": best.answer,
        "trail": [json.loads(s.model_dump_json()) for s in best.trail],
        "stats": best.stats, "score": best_score, "entry_hint": best_hint,
        # Kept so a later gate can re-rank without paying for the rollouts again, and
        # so "we sampled N and this is why we took this one" stays auditable.
        "alternates": [{"score": sc, "entry_hint": h, "stats": r.stats,
                        "answer": r.answer} for r, sc, h in samples[1:]],
        "n_rollouts": rollouts, "k_max": k_max, "model": model,
    }


def load_answers(path: Path = ANSWER_DIR / "answers.jsonl") -> List[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found — run: python -m lfvqa.dataset.qa.answer --all")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sample", type=int, default=None)
    p.add_argument("--all", action="store_true")
    p.add_argument("--film", action="append", default=None)
    p.add_argument("--q-type", action="append", default=None)
    p.add_argument("--rollouts", type=int, default=DEFAULT_ROLLOUTS)
    p.add_argument("--k-max", type=int, default=DEFAULT_K_MAX)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--gran", default="gold", choices=("gold", "regular", "fast"),
                   help="Default tool granularity for the teacher. Gold is the "
                        "point of S4 — the other tiers exist for paired-trace "
                        "experiments, and their traces are marked accordingly.")
    p.add_argument("--gran-override", action="append", default=[],
                   metavar="TOOL=GRAN", help="Per-tool override, e.g. vqa=regular.")
    p.add_argument("--tool-model", default=None,
                   help="Model behind gold vqa's scene reader (default: the "
                        "teacher model, on the teacher endpoint — all-OpenAI S4).")
    p.add_argument("--tool-base-url", default=None,
                   help="Endpoint for the scene reader (default: "
                        "$LFVQA_TEACHER_BASE_URL).")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-questions", type=int, default=DEFAULT_MAX_QUESTIONS,
                   help="hard stop; each question costs rollouts x up to k_max turns")
    p.add_argument("--out", type=Path, default=TRACE_DIR)
    args = p.parse_args(argv)

    if not args.sample and not args.all:
        p.error("pass --sample N or --all")

    # S4 is OpenAI end to end by default (user convention 2026-09-01): the
    # teacher drives the loop and the gold vqa reader runs on the same endpoint,
    # so no local model needs serving. Experiments run the Qwen stack instead
    # (LFVQA_MAIN_* for the policy, LFVQA_TOOL_* for the tool VLM).
    teacher_base = os.environ.get("LFVQA_TEACHER_BASE_URL",
                                  "https://api.openai.com/v1")
    _ensure_client()          # loads .env so OPENAI_API_KEY reaches the reader
    router = build_router(args.gran, args.gran_override,
                          tool_model=args.tool_model or args.model,
                          tool_base_url=args.tool_base_url or teacher_base)

    answers = load_answers()
    if args.film:
        answers = [a for a in answers if a["film_id"] in set(args.film)]
    if args.q_type:
        answers = [a for a in answers if a["q_type"] in set(args.q_type)]
    if args.sample:
        # Spread the sample across films and types rather than taking a prefix: a
        # teacher that works on one film's screenplay proves very little.
        by_cell: dict = {}
        for a in answers:
            by_cell.setdefault((a["film_id"], a["q_type"]), []).append(a)
        spread, cells = [], sorted(by_cell)
        while len(spread) < args.sample and cells:
            for cell in list(cells):
                if by_cell[cell]:
                    spread.append(by_cell[cell].pop(0))
                else:
                    cells.remove(cell)
                if len(spread) >= args.sample:
                    break
        answers = spread
    if len(answers) > args.max_questions:
        raise SystemExit(f"{len(answers)} questions > --max-questions "
                         f"{args.max_questions}. Each costs ~{args.rollouts * args.k_max} "
                         f"teacher turns; raise it deliberately.")
    if not answers:
        print("no answers matched")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "traces.jsonl"
    existing = path.read_text().splitlines() if path.exists() else []
    seen = {json.loads(line)["question"] for line in existing if line.strip()}
    todo = [a for a in answers if a["question"] not in seen]
    print(f"tracing {len(todo)} question(s) ({len(answers) - len(todo)} already done), "
          f"{args.rollouts} rollout(s) each, k_max={args.k_max}, model={args.model}, "
          f"gran={args.gran}{'+' + ','.join(args.gran_override) if args.gran_override else ''}, "
          f"vqa reader={args.tool_model or args.model} @ "
          f"{args.tool_base_url or teacher_base}, {args.workers} workers\n")

    written = 0
    with path.open("a") as fh, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(trace_for, a, args.rollouts, args.k_max, args.model,
                               router): a
                   for a in todo}
        done = 0
        for future in as_completed(futures):
            done += 1
            ans = futures[future]
            try:
                rec = future.result()
            except Exception as exc:
                print(f"  !! {ans['film_id']}/{ans['q_type']}: "
                      f"{type(exc).__name__}: {str(exc)[:160]}", flush=True)
                continue
            rec["granularity"] = {"default": args.gran,
                                  "overrides": sorted(args.gran_override)}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            written += 1
            sc = rec["score"]
            print(f"  [{done}/{len(futures)}] {rec['q_type']:>2} {rec['film_id'][:24]:<24} "
                  f"calls={sc['n_tool_calls']:<2} err={sc['n_errors']} "
                  f"clean={sc['clean']}", flush=True)

    print(f"\nwrote {written} trace(s) -> {path}  ({len(existing) + written} total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
