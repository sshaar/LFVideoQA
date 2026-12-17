"""Rubric grading shared by the A/B harness, the S6 gates, and the self-test.

One judge call produces binary per-item verdicts; scoring then excludes items
the S3b self-test marked mis-scoped (``gold_entailed``). Moved here verbatim
from ``tools/ab_test.py`` so ``lfvqa.dataset.qa.gate_g1`` can reuse it — the prompt text
and cache-key shape are UNCHANGED on purpose: cached verdicts from earlier
gradings must keep replaying, and a byte drift here would silently re-bill
every one of them.
"""

from __future__ import annotations

import hashlib
import json
from typing import List

from pydantic import BaseModel

POSITIVE_KINDS = {"essential", "important", "nuance"}


class ItemVerdict(BaseModel):
    id: str
    met: bool


class RubricVerdicts(BaseModel):
    verdicts: List[ItemVerdict]


def trail_obs(trace_rec: dict, cap: int = 1500) -> str:
    """The trail's observations, formatted for a G6-style entailment check."""
    parts = []
    for s in trace_rec.get("trail", []):
        obs = s.get("observation")
        if obs is None:
            continue
        text = obs if isinstance(obs, str) else json.dumps(obs)
        parts.append(f"[step {s.get('step', '?')} — {s.get('tool', '?')}] {text[:cap]}")
    return "\n".join(parts)


def grade_one(trace_rec: dict, rubric: dict, judge: str, against: str = "answer"):
    """One judge call: binary per-item verdicts. Cached per (mode, judge, answer).

    ``against="answer"`` grades what the final ANSWER asserts (S6 grading / the
    A/B quality metric). ``against="trail"`` is the G6 terminal-sufficiency shape:
    are the *essential* items entailed by the trail's tool OBSERVATIONS — did the
    evidence actually pass through the tools, wherever the answer text ended up.
    """
    from lfvqa.common.openai.llm import ensure_client, run_pass

    # Every caller of this grader needs a client, and each one forgetting to
    # build it is the same avoidable crash — the A/B harness, the S6 gates, the
    # baseline scorer and the GRPO reward all arrive here. Doing it once, here,
    # means a judge served locally (OPENAI_BASE_URL pointed at a vLLM endpoint)
    # works everywhere without a per-caller change.
    ensure_client()

    if against == "trail":
        items = [it for it in rubric["items"] if it["kind"] == "essential"]
        graded_text = trail_obs(trace_rec)
        system = (
            "You check whether evidence supports rubric claims. For EACH rubric "
            "item, decide whether the OBSERVATIONS (tool results from a video-QA "
            "session) contain enough to entail the item's claim (met=true) or not "
            "(met=false). Judge only what the observations show — not what a "
            "reader might infer beyond them.")
        body_label = "OBSERVATIONS"
    else:
        items = rubric["items"]
        graded_text = trace_rec["teacher_answer"]
        system = (
            "You grade an answer against a rubric. For EACH rubric item, decide "
            "whether the ANSWER actually asserts the item's claim (met=true) or "
            "does not (met=false). Judge only what the answer states — not whether "
            "the claim is true, not fluency, not length. "
            "Return a verdict for every item id.")
        body_label = "ANSWER"

    listing = "\n".join(f"- [{it['id']}] {it['claim']}" for it in items)
    user = (f"QUESTION:\n{trace_rec['question']}\n\n"
            f"{body_label}:\n{graded_text}\n\n"
            f"RUBRIC ITEMS:\n{listing}")
    digest = hashlib.sha256((graded_text or "").encode()).hexdigest()[:16]
    key = (f"[qagen-ab-grade]:[{against}]:[{judge}]:"
           f"[{trace_rec['example_id']}]:[{digest}]")
    got = run_pass(system, user, RubricVerdicts, cache_key=key, model=judge)
    met = {v.id: v.met for v in got.verdicts}

    # Self-test calibration (lfvqa.dataset.qa.selftest --apply): a positive item the GOLD
    # answer never asserts, or a pitfall it does assert, is mis-scoped and must
    # not count for or against a teacher. Filtered here at SCORING time — the
    # judge still sees the full item list, so cached verdicts stay valid.
    def scoped(it):
        ge = it.get("gold_entailed")
        return ge is not False if it["kind"] in POSITIVE_KINDS else ge is not True

    items = [it for it in items if scoped(it)]
    pos = [it for it in items if it["kind"] in POSITIVE_KINDS]
    pit = [it for it in items if it["kind"] == "pitfall"]
    pos_w = sum(it["weight"] for it in pos) or 1
    pos_hit = sum(it["weight"] for it in pos if met.get(it["id"]))
    pit_hit = sum(abs(it["weight"]) for it in pit if met.get(it["id"]))
    out = {"positive_score": round(pos_hit / pos_w, 3),
           "pitfalls_hit": pit_hit,
           "net": round(pos_hit / pos_w - pit_hit / (pos_w or 1), 3),
           "verdicts": met}
    if against == "trail":
        # G6's actual gate condition: every essential item entailed.
        out["g6_pass"] = all(met.get(it["id"], False) for it in items)
    return out
