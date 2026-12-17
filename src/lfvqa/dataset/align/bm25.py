"""Okapi BM25 over subtitle cues — pure Python, no new dependencies.

Retrieval over the alignment index is lexical only. The box is CPU-only and the package's base deps
are pydantic+pyyaml by design, so pulling sentence-transformers in for an
embedding index would be a real cost; BM25 answers the "find the line about X"
query that ``subtitle_search`` and ``find_clips`` actually get, and the fidelity
label does not depend on it. Swap in embeddings behind this same interface if
error analysis shows lexical recall is the bottleneck.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

K1 = 1.5
B = 0.75

_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    """Strip a plural ``s`` only. Deliberately the smallest stemmer that works.

    Without it ``subtitle_search("haint")`` misses the film's own "These ain't
    haints" — an exact-token index answers 2 of sinners-2025's 4 haint lines.
    Heavier stemming (``-ing``/``-ed``) is not worth the false merges here: film
    dialogue is short and a wrong conflation costs precision on a 10-hit budget.
    """
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> List[str]:
    return [_stem(w) for w in _TOKEN.findall(text.lower())]


class BM25:
    """Static index over a document list. Built once per film at backend startup."""

    def __init__(self, docs: Sequence[str]) -> None:
        self.docs = [tokenize(d) for d in docs]
        self.n = len(self.docs)
        self.lengths = [len(d) for d in self.docs]
        self.avg_len = (sum(self.lengths) / self.n) if self.n else 0.0
        self.freqs: List[Counter] = [Counter(d) for d in self.docs]
        df: Counter = Counter()
        for doc in self.docs:
            df.update(set(doc))
        # Standard BM25 idf with the +1 guard, so a term in every doc scores ~0
        # rather than going negative.
        self.idf: Dict[str, float] = {
            term: math.log(1 + (self.n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def score(self, query_tokens: Sequence[str], doc_idx: int) -> float:
        if not self.avg_len:
            return 0.0
        freq = self.freqs[doc_idx]
        length = self.lengths[doc_idx]
        total = 0.0
        for term in query_tokens:
            tf = freq.get(term)
            if not tf:
                continue
            idf = self.idf.get(term, 0.0)
            denom = tf + K1 * (1 - B + B * length / self.avg_len)
            total += idf * tf * (K1 + 1) / denom
        return total

    def search(self, query: str, candidates: Iterable[int] | None = None
               ) -> List[Tuple[int, float]]:
        """Score candidates against the query; returns (doc_idx, score) desc, score>0.

        ``candidates`` restricts scoring to a subset — this is how ``in_range``
        narrows a search to a time window or scene without rebuilding the index.
        """
        terms = tokenize(query)
        if not terms:
            return []
        pool = range(self.n) if candidates is None else candidates
        scored = [(i, self.score(terms, i)) for i in pool]
        return sorted([(i, s) for i, s in scored if s > 0], key=lambda x: (-x[1], x[0]))
