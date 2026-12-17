"""Per-question and corpus-level scores from judge verdicts (paper, Eq. 1).

These functions take the judge's labels and the rubric's claim roles and nothing
else, so they can be checked by hand and reused on verdicts produced by any
judge.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Mapping

ASSERTED, CONTRADICTED, OMITTED = "asserted", "contradicted", "omitted"
LABELS = (ASSERTED, CONTRADICTED, OMITTED)


@dataclass(frozen=True)
class QuestionScore:
    recall: float          # |A ∩ C| / |C|
    precision: float       # |A| / (|A| + |X|), 0 when the answer takes no position
    f1: float
    contradiction: float   # |X| / |K|
    n_claims: int          # |K|
    n_core: int            # |C|

    def as_dict(self) -> dict:
        return asdict(self)


def score_question(verdicts: Mapping[str, str], roles: Mapping[str, str]) -> QuestionScore:
    """Score one answer.

    ``verdicts`` maps claim id -> asserted|contradicted|omitted; ``roles`` maps
    claim id -> core|context for every rubric claim. A rubric claim the judge
    did not label counts as omitted, so a skipped claim can never raise recall.
    An answer that asserts and contradicts nothing has precision 0, not 1.
    """
    claims = list(roles)
    if not claims:
        raise ValueError("a question needs at least one rubric claim")
    labels = {cid: verdicts.get(cid, OMITTED) for cid in claims}
    bad = {v for v in labels.values() if v not in LABELS}
    if bad:
        raise ValueError(f"unknown verdict label(s): {sorted(bad)}")
    core = [cid for cid in claims if roles[cid] == "core"]
    asserted = sum(1 for cid in claims if labels[cid] == ASSERTED)
    contradicted = sum(1 for cid in claims if labels[cid] == CONTRADICTED)
    core_asserted = sum(1 for cid in core if labels[cid] == ASSERTED)

    recall = core_asserted / len(core) if core else 0.0
    attempted = asserted + contradicted
    precision = asserted / attempted if attempted else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    contradiction = contradicted / len(claims)
    return QuestionScore(recall, precision, f1, contradiction, len(claims), len(core))


def aggregate(scores: Iterable[QuestionScore]) -> Dict[str, float]:
    """Question-level means, as reported in the paper's tables."""
    scores = list(scores)
    if not scores:
        return {"n": 0}
    n = len(scores)
    mean = lambda f: sum(getattr(s, f) for s in scores) / n  # noqa: E731
    return {"n": n, "recall": mean("recall"), "precision": mean("precision"),
            "f1": mean("f1"), "contradiction": mean("contradiction")}
