"""Reference-similarity primitives: how much of the gold text an answer reproduces.

One definition of every overlap measure this repo reports, so the free proxy
(``lfvqa qa.lexical``) and the judged grade (``lfvqa qa.claims --grade``) cannot drift
apart. Two "comparable" numbers computed by two tokenisers stop being comparable
the first time one of them is edited, and nobody finds out until a table is wrong.

What is here, and what each one can see
---------------------------------------
Against the GOLD PROSE — how close the answer is to the reference text:

* ``rouge_n``   n-gram precision/recall/F1. R1 is bag-of-words, R2 needs adjacent
                pairs, so R2 separates "used the same vocabulary" from "said the
                same phrases".
* ``rouge_l``   LCS-based F1: order-sensitive, so a shuffled bag of the right
                words scores below the sentence that states them in sequence.
* ``token_f1``  F1 over STEMMED CONTENT tokens (stopwords dropped, inflections
                folded). ROUGE keeps stopwords and rewards writing fluent English;
                this one is about content and treats "believes"/"believed" alike.
* ``chrf``      character 6-gram F2 (sacreBLEU's default shape). Blind to word
                boundaries, so it survives morphology and the spelling of names
                the word measures miss entirely.

Against the CORE CLAIMS — how much of the required content is present:

* ``claim_rouge1_recall`` unigram recall over the concatenated claims: of the
                words the claims are made of, how many appear anywhere.
* ``claim_rouge_l``       per claim, the best single answer SENTENCE by ROUGE-L,
                averaged. The graded form of ``claim_coverage``.
* ``claim_coverage``      per claim, whether ONE sentence carries >= threshold of
                its content words. The thresholded form, which is what a
                claim-recall proxy has to be to mean anything.

Sentence-level on purpose: an answer that scatters a claim's words across five
unrelated sentences has not asserted it, and whole-answer matching is exactly how
a padded answer buys recall.

**None of this can see correctness.** A measured v2 agent answer named both
characters, quoted the right subtitles, and asserted the opposite belief: every
measure here scores it a near miss. They are reported BESIDE the judge, never
instead of it.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

from lfvqa.dataset.qa.curate import _STOP, _stem

_WORD = re.compile(r"[a-z0-9']+")
_CONTENT = re.compile(r"[a-z']+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")

#: Fraction of a claim's content words that must appear in ONE answer sentence
#: for that claim to count as covered. Two thresholds because they answer
#: different questions: .5 is "did the answer go near this claim", .7 is "did it
#: actually state it", and on the v2 arms the two differ by an order of magnitude.
THRESHOLDS = (0.5, 0.7)


def content_tokens(text: str) -> set:
    """Stemmed content words — what a sentence is *about*, minus grammar.

    The project's own tokeniser (``qa.curate``), not a new one: curate already
    decides what counts as the same word across inflections, and a second opinion
    here would mean two modules disagreeing about whether two claims match.
    """
    return set(content_counts(text))


def content_counts(text: str) -> Counter:
    """``content_tokens`` as a multiset — for F1, where repetition counts."""
    return Counter(_stem(w) for w in _CONTENT.findall((text or "").lower())
                   if w not in _STOP and len(w) > 2)


def sentences(text: str) -> List[str]:
    return [s for s in _SENTENCE.split(text or "") if s.strip()]


def _ngrams(text: str, n: int) -> Counter:
    """Plain lowercased word tokens, stopwords KEPT — standard ROUGE-N."""
    w = _WORD.findall((text or "").lower())
    return Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))


def _prf(overlap: float, n_cand: float, n_ref: float,
         beta: float = 1.0) -> Tuple[float, float, float]:
    if not n_cand or not n_ref:
        return 0.0, 0.0, 0.0
    p, r = overlap / n_cand, overlap / n_ref
    if not p and not r:
        return p, r, 0.0
    b2 = beta * beta
    return p, r, (1 + b2) * p * r / (b2 * p + r)


def rouge_n(cand: str, ref: str, n: int) -> Tuple[float, float, float]:
    """(precision, recall, f1) over n-gram overlap."""
    c, r = _ngrams(cand, n), _ngrams(ref, n)
    return _prf(sum((c & r).values()), sum(c.values()), sum(r.values()))


def rouge_l(cand: str, ref: str) -> float:
    """ROUGE-L F1: longest common subsequence over word tokens.

    Quadratic, but the strings here are a few hundred words and the whole corpus
    runs in seconds — a linear approximation would buy nothing and be one more
    thing that disagrees with the literature.
    """
    a, b = _WORD.findall((cand or "").lower()), _WORD.findall((ref or "").lower())
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(cur[j], prev[j + 1]))
        prev = cur
    return _prf(prev[-1], len(a), len(b))[2]


def token_f1(cand: str, ref: str) -> float:
    """F1 over stemmed content tokens — ROUGE-1 with grammar and inflection out.

    Multiset, not set: an answer that says a name once and one that says it six
    times are different answers, and set overlap calls them identical.
    """
    c, r = content_counts(cand), content_counts(ref)
    return _prf(sum((c & r).values()), sum(c.values()), sum(r.values()))[2]


def chrf(cand: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score, sacreBLEU's default shape (n<=6, beta=2).

    Whitespace removed and case folded before n-gramming, as in the reference
    implementation. Word measures score a paraphrase of a character name at zero;
    this one does not, which is why it is here beside them rather than instead of
    one — on this benchmark, half of what an answer must get right is a name.

    Averaged over orders in the standard way: mean precision and mean recall
    across n, combined once. Orders with no n-gram on either side are skipped
    rather than counted as zero, so a four-word answer is not punished for being
    too short to have a 6-gram.
    """
    a = re.sub(r"\s+", "", (cand or "").lower())
    b = re.sub(r"\s+", "", (ref or "").lower())
    if not a or not b:
        return 0.0
    ps: List[float] = []
    rs: List[float] = []
    for n in range(1, max_n + 1):
        c = Counter(a[i:i + n] for i in range(len(a) - n + 1))
        r = Counter(b[i:i + n] for i in range(len(b) - n + 1))
        if not c or not r:
            continue
        overlap = sum((c & r).values())
        ps.append(overlap / sum(c.values()))
        rs.append(overlap / sum(r.values()))
    if not ps:
        return 0.0
    p, r = sum(ps) / len(ps), sum(rs) / len(rs)
    if not p and not r:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


def claim_coverage(answer: str, claim_texts: Sequence[str],
                   threshold: float) -> Tuple[int, int]:
    """(covered, total) claims whose content words a SINGLE sentence carries."""
    sent_tokens = [content_tokens(s) for s in sentences(answer)] or [set()]
    covered = total = 0
    for text in claim_texts:
        toks = content_tokens(text)
        if not toks:
            continue
        total += 1
        if max(len(toks & s) / len(toks) for s in sent_tokens) >= threshold:
            covered += 1
    return covered, total


def claim_rouge_l(answer: str, claim_texts: Sequence[str]) -> float:
    """Mean over claims of the best single answer sentence, by ROUGE-L.

    The ungraded twin of ``claim_coverage``: no threshold, so an answer that
    states most of a claim is distinguishable from one that states none of it —
    which the thresholded number, by design, is not.
    """
    sents = sentences(answer) or [""]
    scored = [max(rouge_l(s, text) for s in sents)
              for text in claim_texts if content_tokens(text)]
    return sum(scored) / len(scored) if scored else 0.0


#: Column key -> (header, format) for every similarity number, in report order.
#: One list, so the free table and the judged report cannot print different
#: subsets of the same measurement.
COLUMNS: List[Tuple[str, str, str]] = [
    ("rouge1", "R1", "{:>7.3f}"),
    ("rouge2", "R2", "{:>7.3f}"),
    ("rougeL", "RL", "{:>7.3f}"),
    ("token_f1", "tokF1", "{:>7.3f}"),
    ("chrf", "chrF", "{:>7.3f}"),
    ("claim_rouge1_recall", "clmR1", "{:>7.3f}"),
    ("claim_rougeL", "clmRL", "{:>7.3f}"),
    ("coverage@0.5", "cov.5", "{:>7.3f}"),
    ("coverage@0.7", "cov.7", "{:>7.3f}"),
]

#: Keys whose pooled value is a mean of the per-answer numbers.
MEAN_KEYS = [k for k, _, _ in COLUMNS if not k.startswith("coverage@")]


def similarity(answer: str, gold: str,
               core_claims: Sequence[str]) -> Dict[str, float]:
    """Every reference-similarity number for ONE answer.

    Coverage is returned as counts as well as ratios: pooling an arm means
    summing covered claims over total claims (micro), and averaging per-answer
    ratios instead would weight a one-claim question like a six-claim one.
    """
    core = list(core_claims or [])
    out: Dict[str, float] = {
        "words": len((answer or "").split()),
        "rouge1": round(rouge_n(answer, gold, 1)[2], 4),
        "rouge2": round(rouge_n(answer, gold, 2)[2], 4),
        "rougeL": round(rouge_l(answer, gold), 4),
        "token_f1": round(token_f1(answer, gold), 4),
        "chrf": round(chrf(answer, gold), 4),
        # ROUGE-1 RECALL against the concatenated core claims: of the words the
        # claims are made of, how many does the answer contain at all? Recall,
        # not F1 — an answer is not penalised here for saying more, because the
        # metric it proxies scores recall over core claims.
        "claim_rouge1_recall": round(rouge_n(answer, " ".join(core), 1)[1], 4),
        "claim_rougeL": round(claim_rouge_l(answer, core), 4),
    }
    for t in THRESHOLDS:
        covered, total = claim_coverage(answer, core, t)
        out[f"covered@{t}"] = covered
        out[f"coverage@{t}"] = round(covered / total, 4) if total else 0.0
        out["core_claims"] = total          # identical for every threshold
    return out


def pool(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Pool per-answer similarity blocks into one arm-level row.

    Means for the text measures, MICRO for coverage (claims summed over claims,
    not ratios averaged) — the same denominator ``qa.claims`` pools recall over.
    """
    rows = [r for r in rows if r]
    if not rows:
        return {"n": 0}
    out: Dict[str, float] = {"n": len(rows)}
    out["words"] = round(sum(r.get("words", 0) for r in rows) / len(rows), 1)
    for key in MEAN_KEYS:
        out[key] = round(sum(float(r.get(key) or 0.0) for r in rows) / len(rows), 4)
    total = sum(int(r.get("core_claims") or 0) for r in rows)
    out["core_claims"] = total
    for t in THRESHOLDS:
        covered = sum(int(r.get(f"covered@{t}") or 0) for r in rows)
        out[f"covered@{t}"] = covered
        out[f"coverage@{t}"] = round(covered / total, 4) if total else 0.0
    return out
