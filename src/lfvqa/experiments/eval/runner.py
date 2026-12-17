"""Run the agent over an eval split and score it.

For each QA example: run the agent on the real video (live tool backends),
grade the final answer with the LLM judge, and compute process-level metrics
against the gold trail. Writes per-example rows + an aggregate summary.

Trails containing ``gold``-granularity observations are **refused**: gold tools
read the screenplay, so scoring an episode that used them measures the annotation,
not the film. Pass ``allow_gold=True`` only for plumbing smoke tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from lfvqa.experiments.agent.loop import VideoAgent
from lfvqa.common.logging import get_logger
from lfvqa.paths import RUNS_DIR
from lfvqa.experiments.eval import metrics
from lfvqa.experiments.eval.judge import AnswerJudge
from lfvqa.experiments.schemas import QAExample, Rollout

log = get_logger("lfvqa.experiments.eval")


class GoldGranularityError(RuntimeError):
    """A trail used gold-granularity observations where real grounding is required."""


def gold_steps(roll: Rollout) -> List[int]:
    return [s.step for s in roll.trail
            if s.meta is not None and s.meta.granularity == "gold"]


def evaluate(
    examples: List[QAExample],
    agent: VideoAgent | None = None,
    judge: AnswerJudge | None = None,
    out_dir: Path = RUNS_DIR / "eval",
    allow_gold: bool = False,
) -> Dict[str, Any]:
    agent = agent or VideoAgent()
    judge = judge or AnswerJudge()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    rollouts = []
    for ex in examples:
        log.info("rollout %s (%s)", ex.id, ex.q_type)
        roll = agent.run(ex.film_id, ex.question, example_id=ex.id)
        if not allow_gold:
            gold = gold_steps(roll)
            if gold:
                raise GoldGranularityError(
                    f"rollout {ex.id} used gold-granularity observations at steps {gold}; "
                    f"eval refuses gold trails (pass allow_gold=True for smoke only)")
        rollouts.append(roll)

        graded = judge.grade(ex.question, ex.final_answer, roll.answer)
        f1 = metrics.tool_call_f1(roll.trail, ex.trail)
        row = {
            "id": ex.id,
            "q_type": ex.q_type,
            "answer_pass": float(graded.get("pass", False)),
            "correctness": graded.get("correctness", 0.0),
            "coverage": graded.get("coverage", 0.0),
            "tool_f1": f1["f1"],
            "tool_precision": f1["precision"],
            "tool_recall": f1["recall"],
            "seq_match": metrics.sequence_match(roll.trail, ex.trail),
            "n_steps_pred": len(roll.trail),
            "n_steps_gold": len(ex.trail),
        }
        rows.append(row)

    summary = metrics.aggregate(rows)
    # Provenance: which granularity/source answered each tool (so results are
    # attributable across experiments).
    provenance = {}
    for step in (s for roll in rollouts for s in roll.trail):
        if step.meta is not None:
            provenance.setdefault(step.tool.value, {
                "granularity": step.meta.granularity,
                "source": step.meta.source,
                "model": step.meta.model})

    (out_dir / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    (out_dir / "rollouts.json").write_text(
        json.dumps([r.model_dump() for r in rollouts], indent=2, default=str))
    log.info("eval summary: %s", summary)
    return {"summary": summary, "rows": rows, "provenance": provenance}
