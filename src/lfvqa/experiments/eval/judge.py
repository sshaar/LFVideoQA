"""LLM-judge for open-ended answers.

The gold answer is a paragraph about who-believes-what; exact match is hopeless,
so a judge model scores the agent's answer against the gold on coverage of the
required belief facts. Defaults to the same vLLM endpoint as the agent, but you
can point it elsewhere (e.g. a stronger judge) via LFVQA_JUDGE_* env vars.
"""

from __future__ import annotations

import json
import os
from typing import Dict

from lfvqa.experiments.agent.model import DEFAULT_MODEL, GenerationParams, MainModel

_RUBRIC = """You are grading a free-form answer to a question about a film, \
focused on characters' beliefs / theory-of-mind.

QUESTION:
{question}

REFERENCE (gold) ANSWER:
{gold}

CANDIDATE ANSWER:
{pred}

Score the candidate on whether it captures the belief facts in the reference:
- correctness (0-1): are the stated beliefs/attributions correct, no contradictions
- coverage (0-1): fraction of the reference's key belief facts that are present
Return STRICT JSON: {{"correctness": float, "coverage": float, "verdict": "pass"|"fail", "notes": str}}
A "pass" requires correctness >= 0.7 and coverage >= 0.6."""


class AnswerJudge:
    def __init__(self, model: MainModel | None = None) -> None:
        self.model = model or MainModel(
            model=os.environ.get("LFVQA_JUDGE_MODEL", os.environ.get("LFVQA_MAIN_MODEL", DEFAULT_MODEL)),
            base_url=os.environ.get("LFVQA_JUDGE_BASE_URL"),
        )

    def grade(self, question: str, gold: str, pred: str) -> Dict:
        prompt = _RUBRIC.format(question=question, gold=gold, pred=pred)
        res = self.model.chat(
            [{"role": "user", "content": prompt}],
            params=GenerationParams.instruct(),
        )
        text = res.content.strip()
        try:
            start, end = text.index("{"), text.rindex("}") + 1
            data = json.loads(text[start:end])
        except Exception:
            data = {"correctness": 0.0, "coverage": 0.0, "verdict": "fail",
                    "notes": f"unparseable judge output: {text[:200]}"}
        data["pass"] = data.get("verdict") == "pass"
        return data
