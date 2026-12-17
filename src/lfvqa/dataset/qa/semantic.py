"""Embedding-based scores for an arm's answers — the semantic half of the free proxy.

    lfvqa qa.semantic --run-dir data/runs/baseline-textqa    # every arm under it
    lfvqa qa.semantic --answers data/runs/.../answers.jsonl  # one arm
    lfvqa qa.semantic --run-dir data/runs/... --json

Why this exists beside ``lfvqa qa.lexical``
-----------------------------------------
``qa.lexical`` compares strings. Its own docstring is blunt that this ranks
vocabulary, and the failure it cannot see is an answer that matches every
content word and asserts the opposite. But it has a second, quieter failure in
the other direction: **an answer that states a core claim correctly in its own
words scores near zero for it.** These questions are about what a character
believes, and "Monk takes Bosco's praise at face value" and "Monk does not
suspect Bosco is mocking him" share almost no content tokens. ROUGE calls that a
miss; the judge does not.

So the two proxies bracket the judge from opposite sides — lexical over-credits
paraphrase-free copying, semantic over-credits topical drift — and an arm that
moves on one but not the other is telling you which.

**Neither is the metric.** Cosine similarity is still not entailment: the
embedding of a proposition and of its negation sit close together, because they
are about the same thing. Nothing here can separate "she trusts him" from "she
does not trust him". ``lfvqa qa.claims --grade`` remains the only measure that
can, and these columns exist to decide what to judge and to explain a judged
number afterwards, never to stand in for one.

What it measures
----------------
One encoder (``all-mpnet-base-v2`` by default), four numbers per answer:

``bertF1``
    BERTScore's algorithm — greedy token-to-token matching over contextual
    embeddings, precision from the answer's tokens, recall from the gold's —
    against the gold PROSE. **Not baseline-rescaled and not on the reference
    RoBERTa backbone**, so it is comparable across the arms in this table and
    NOT to a published BERTScore. Unrescaled values sit high and compressed;
    read the spread between arms, not the absolute.
``cosG``
    Cosine between the mean-pooled answer and the mean-pooled gold. Whole
    documents, so it is dominated by topic — every arm answering the right
    question scores high. Useful mainly as a floor check: an arm that drops here
    answered something else.
``clmCos``
    Per CORE CLAIM, the best cosine over the answer's individual sentences,
    averaged. The semantic twin of ``qa.lexical``'s ``clmRL``, and the column
    that actually moves: it credits a claim restated in different words.
``sCov.6``
    Fraction of core claims whose best answer sentence clears 0.60 cosine — a
    threshold calibrated against the gold and against a different question's
    gold from the same film, not picked by eye. The semantic twin of ``cov@.5``.

The gold ceiling is not optional
--------------------------------
The GOLD row runs the gold answer through this same code. ``bertF1`` and
``cosG`` are 1.0 there by construction and say nothing; ``clmCos`` and
``sCov.7`` are the honest ceiling, and they are well under 1.0 because a claim
is a proposition while prose states several at once.

The denominator is the metric's own
-----------------------------------
Core claims come from :func:`lfvqa.dataset.qa.claims.core_ids`, not a
``role == "core"`` filter, and retired questions are dropped — exactly as
``grade_file`` and ``qa.lexical`` do. A second opinion about the denominator is
how two numbers about one corpus stop being about one corpus.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from lfvqa import paths
from lfvqa.baselines.textqa.score import rubric_key
from lfvqa.common.logging import get_logger, setup_logging
from lfvqa.dataset.qa import claims as claims_mod
from lfvqa.dataset.qa import textsim

log = get_logger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-mpnet-base-v2"

#: Cosine at which a core claim counts as covered by one answer sentence.
#:
#: CALIBRATED, not chosen. Measured on 120 sampled questions (358 core claims)
#: with two controls: the gold answer, which should clear the bar, and a
#: **different question's gold from the same film**, which should not — the
#: realistic confusion, since two questions about one film share its characters,
#: setting and vocabulary. Per-claim best cosine: gold mean 0.765, same-film
#: wrong-question mean 0.365.
#:
#:     thresh   gold ceiling   wrong-question   separation
#:       0.50          0.970            0.182        0.788
#:       0.55          0.935            0.105        0.830
#:       0.60          0.913            0.075        0.838   <- chosen
#:       0.65          0.863            0.045        0.818
#:       0.70          0.748            0.025        0.723
#:
#: 0.60 maximises the gap and leaves the gold ceiling at 0.913, close to
#: ``qa.lexical``'s ``cov@.5`` ceiling of 0.963 — so the two coverage columns
#: can be read side by side. It is still a threshold on topicality, NOT on
#: truth: 7.5% of wrong-question sentences clear it, which is the floor any
#: number in this column carries.
COVER_THRESHOLD = 0.6

#: (key, label, format) — mirrors ``qa.lexical._COLUMNS`` so the two tables read
#: as one report rather than two.
COLUMNS = [("n", "n", "{:>6.0f}"), ("words", "words", "{:>7.0f}"),
           ("bertF1", "bertF1", "{:>8.3f}"), ("cosG", "cosG", "{:>7.3f}"),
           ("clmCos", "clmCos", "{:>8.3f}"),
           ("sCov", f"sCov.{int(COVER_THRESHOLD * 10)}", "{:>7.3f}")]


class Encoder:
    """Mean-pooled and token-level embeddings from one transformer, L2-normalised.

    Pooled vectors are cached by text: the gold answers and the claim texts are
    identical across every arm in a sweep, so a nine-arm table would otherwise
    encode the same 9,250 claims nine times. Token embeddings are NOT cached —
    23k answers at ~250 tokens x 768 dims would be ~18 GB — so BERTScore is
    computed in chunks and the states are dropped as it goes.
    """

    def __init__(self, model_id: str = DEFAULT_MODEL, device: str = "",
                 batch_size: int = 128, max_length: int = 384) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        if not device:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()
        self._cache: Dict[str, "object"] = {}
        log.info("encoder %s on %s", model_id, device)

    def _forward(self, texts: Sequence[str]):
        enc = self.tok(list(texts), padding=True, truncation=True,
                       max_length=self.max_length, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**enc).last_hidden_state
        return out, enc["attention_mask"]

    def pooled(self, texts: Sequence[str]):
        """(N, D) normalised mean-pooled vectors, attention-masked."""
        todo = [t for t in dict.fromkeys(texts) if t not in self._cache]
        for i in range(0, len(todo), self.batch_size):
            chunk = todo[i:i + self.batch_size]
            states, mask = self._forward(chunk)
            m = mask.unsqueeze(-1).float()
            vec = (states * m).sum(1) / m.sum(1).clamp(min=1e-9)
            vec = self.torch.nn.functional.normalize(vec, dim=-1).cpu()
            for t, v in zip(chunk, vec):
                self._cache[t] = v
        if not texts:
            return self.torch.zeros((0, self.model.config.hidden_size))
        return self.torch.stack([self._cache[t] for t in texts])

    def token_states(self, texts: Sequence[str]):
        """List of (T_i, D) normalised token vectors, specials and padding dropped."""
        out = []
        for i in range(0, len(texts), self.batch_size):
            chunk = list(texts[i:i + self.batch_size])
            states, mask = self._forward(chunk)
            states = self.torch.nn.functional.normalize(states, dim=-1)
            ids = self.tok(chunk, padding=True, truncation=True,
                           max_length=self.max_length,
                           return_tensors="pt")["input_ids"].to(self.device)
            special = self.torch.zeros_like(mask, dtype=self.torch.bool)
            for sid in self.tok.all_special_ids:
                special |= ids == sid
            keep = mask.bool() & ~special
            for row, k in zip(states, keep):
                out.append(row[k].cpu())
        return out


def _bertscore(cand, ref, torch) -> Tuple[float, float, float]:
    """Greedy token matching — BERTScore's arithmetic, no IDF, no rescaling.

    An empty side scores 0 rather than raising: an arm that answered nothing is a
    result about that arm, and it must reach the table as a zero rather than
    stopping the sweep.
    """
    if cand.shape[0] == 0 or ref.shape[0] == 0:
        return 0.0, 0.0, 0.0
    sim = cand @ ref.T                       # both already L2-normalised
    p = float(sim.max(dim=1).values.mean())  # each answer token -> best gold token
    r = float(sim.max(dim=0).values.mean())  # each gold token   -> best answer token
    f = 0.0 if p + r <= 0 else 2 * p * r / (p + r)
    return p, r, f


def score_rows(rows: Sequence[Tuple[str, str]],
               corpus: Dict[str, Tuple[List[str], str]],
               enc: Encoder) -> Dict[str, object]:
    """Score (key, answer) pairs. Same join and denominator as ``qa.lexical``."""
    pairs = [(k, a) for k, a in rows if k in corpus]
    if not pairs:
        return {"n": 0}
    torch = enc.torch
    bert: List[float] = []
    cos_g: List[float] = []
    clm: List[float] = []
    cov: List[float] = []
    words: List[float] = []

    for i in range(0, len(pairs), enc.batch_size):
        chunk = pairs[i:i + enc.batch_size]
        answers = [a or "" for _, a in chunk]
        golds = [corpus[k][1] for k, _ in chunk]

        for cand, ref in zip(enc.token_states(answers), enc.token_states(golds)):
            bert.append(_bertscore(cand, ref, torch)[2])
        a_vec, g_vec = enc.pooled(answers), enc.pooled(golds)
        cos_g.extend((a_vec * g_vec).sum(-1).tolist())

        for key, answer in chunk:
            answer = answer or ""
            words.append(len(answer.split()))
            core = corpus[key][0]
            sents = textsim.sentences(answer) or ([answer] if answer.strip() else [])
            if not sents or not core:
                # An empty answer covers nothing. Recorded as a zero rather than
                # skipped: dropping it would raise the arm's mean by removing its
                # worst rows, which is how an arm that answered nothing scores well.
                clm.append(0.0)
                cov.append(0.0)
                continue
            best = (enc.pooled(core) @ enc.pooled(sents).T).max(dim=1).values
            clm.append(float(best.mean()))
            cov.append(float((best >= COVER_THRESHOLD).float().mean()))

    return {"n": len(pairs),
            "words": round(statistics.mean(words), 1) if words else 0.0,
            "bertF1": round(statistics.mean(bert), 4),
            "cosG": round(statistics.mean(cos_g), 4),
            "clmCos": round(statistics.mean(clm), 4),
            "sCov": round(statistics.mean(cov), 4)}


def load_corpus(src: Optional[Path] = None) -> Dict[str, Tuple[List[str], str]]:
    """rubric_key -> (core claim texts, gold answer). Identical to qa.lexical's."""
    from lfvqa.dataset.qa.lexical import load_core_claims

    return load_core_claims(src or (paths.CLAIMS_DIR / "claims.jsonl"))


def answers_of(path: Path) -> List[Tuple[str, str]]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("film_id") and rec.get("question"):
                out.append((rubric_key(rec["film_id"], rec["question"]),
                            rec.get("answer") or ""))
    return out


def print_table(rows: List[Tuple[str, Dict[str, object]]]) -> None:
    width = max(24, *(len(n) for n, _ in rows)) + 2
    header = f"{'arm':<{width}}" + "".join(
        f"{label:>{len(fmt.split('>')[1].split('.')[0])}}" for _, label, fmt in COLUMNS)
    print(header)
    print("-" * len(header))
    for name, r in rows:
        if not r.get("n"):
            print(f"{name:<{width}}  (nothing joined the claim corpus)")
            continue
        print(f"{name:<{width}}" + "".join(fmt.format(r.get(k, 0.0))
                                           for k, _, fmt in COLUMNS))


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Embedding-based scores for an arm's answers. No judge, no spend.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--run-dir", nargs="*", type=Path, default=[],
                   help="Score every <DIR>/<arm>/answers.jsonl.")
    p.add_argument("--answers", nargs="*", type=Path, default=[],
                   help="Score these answer files directly.")
    p.add_argument("--claims", type=Path, default=None,
                   help="Claim sets to score against.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default="", help="cuda / cpu (default: cuda if present)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    setup_logging()

    if not args.run_dir and not args.answers:
        p.error("pass --run-dir DIR or --answers FILE")

    from lfvqa.dataset.qa.lexical import find_arms

    corpus = load_corpus(args.claims)
    arms = find_arms(args.run_dir, args.answers)
    if not arms:
        raise SystemExit("no answers.jsonl found under the given paths")
    enc = Encoder(args.model, args.device, args.batch_size)

    rows: List[Tuple[str, Dict[str, object]]] = []
    for name, path in arms:
        log.info("scoring %s", name)
        rows.append((name, score_rows(answers_of(path), corpus, enc)))
    rows.sort(key=lambda kv: -float(kv[1].get("clmCos") or 0))
    # The ceiling, through the identical code path.
    rows.append(("GOLD (ceiling)",
                 score_rows([(k, g) for k, (_, g) in corpus.items()], corpus, enc)))

    if args.json:
        print(json.dumps({n: r for n, r in rows}, indent=2))
        return 0
    print()
    print_table(rows)
    print()
    print(f"encoder {args.model}")
    print("bertF1   greedy token matching vs the gold PROSE — BERTScore's arithmetic,")
    print("         NOT baseline-rescaled and not on RoBERTa: compare arms here, never")
    print("         against a published BERTScore. Values sit high and compressed.")
    print("cosG     mean-pooled answer vs mean-pooled gold — whole documents, so it is")
    print("         topic-dominated and mostly a floor check.")
    print("clmCos   per CORE CLAIM, best cosine over the answer's sentences, averaged.")
    print(f"sCov.{int(COVER_THRESHOLD * 10)}   core claims whose best sentence clears {COVER_THRESHOLD} cosine.")
    print()
    print("Cosine is not entailment: a proposition and its negation embed close")
    print("together. `lfvqa qa.claims --grade` is the metric; this decides what to judge.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
