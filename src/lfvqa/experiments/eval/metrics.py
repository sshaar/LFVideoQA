"""Evaluation metrics over trails.

Two families (design doc §1):
* final-answer accuracy — open-ended, graded by an LLM judge (see judge.py).
* process-level — does the agent's tool use resemble the gold trail?
    - tool_call_f1: bag-of-(tool, key-args) overlap, order-free.
    - sequence_match: normalized LCS over the tool-name sequence.
    - difficulty is keyed off L_min (min solving trail length), reported here.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from lfvqa.experiments.schemas import Step

# Which args identify a call for F1 (timestamps fuzz; queries/ids matter).
# Telemetry only — these metrics grade *resemblance* to the gold trail and must
# never be used as a reward (CRITIQUE T2).
_KEY_ARGS = {
    "browse_timeline": (),    # keyed by nothing: its window fuzzes
    "find_clips": ("query",),
    "subtitle_search": ("query",),
    "transcribe": (),
    "character_presence": ("name",),
    "vqa": ("question",),
    "invalid": (),
}


def _call_key(step: Step) -> tuple:
    keys = _KEY_ARGS.get(step.tool.value, ())
    return (step.tool.value, tuple(str(step.args.get(k, "")) for k in keys))


def tool_call_f1(pred: Sequence[Step], gold: Sequence[Step]) -> Dict[str, float]:
    from collections import Counter
    p, g = Counter(_call_key(s) for s in pred), Counter(_call_key(s) for s in gold)
    overlap = sum((p & g).values())
    prec = overlap / max(sum(p.values()), 1)
    rec = overlap / max(sum(g.values()), 1)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    return dp[len(a)][len(b)]


def sequence_match(pred: Sequence[Step], gold: Sequence[Step]) -> float:
    pa = [s.tool.value for s in pred]
    ga = [s.tool.value for s in gold]
    if not ga:
        return 1.0 if not pa else 0.0
    return _lcs(pa, ga) / max(len(pa), len(ga))


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """Mean of each numeric field across per-example metric rows."""
    if not rows:
        return {}
    keys = {k for r in rows for k, v in r.items() if isinstance(v, (int, float))}
    return {k: sum(r.get(k, 0.0) for r in rows) / len(rows) for k in keys}
