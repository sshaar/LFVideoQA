"""The LF-VideoQA evaluation metric (paper, Section 3.3).

An LLM judge labels every rubric claim of a question as ``asserted``,
``contradicted`` or ``omitted`` by a model answer. From those labels:

    R_q      = |A ∩ C| / |C|            recall over the CORE claims C
    P_q      = |A| / (|A| + |X|)        precision over every rubric claim
    F1_q     = 2 P R / (P + R)
    Contra_q = |X| / |K|                contradiction rate over the rubric K

Each is averaged over questions. :mod:`lfvqa.metric.scores` holds the formulas
(pure functions, no model); :mod:`lfvqa.metric.evaluate` runs the judge over a
predictions file and reports them.
"""

from lfvqa.metric.scores import QuestionScore, aggregate, score_question

__all__ = ["QuestionScore", "aggregate", "score_question"]
