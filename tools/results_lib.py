"""Shared pieces of the results pipeline: the judge cache key, the per-arm
lexical cache, and where the analysis data lives.

This used to be imported from iclr-paper/scripts/make_results_table.py; that
directory was removed when the paper moved to iclr2027/, and the module was
never committed, so the three functions the tools relied on live here now.

    grade_key          the call-cache key ``claims.grade_answer`` writes under —
                       byte-identical to claims.py, or every replay misses
    lexical_for        one arm's lexical proxy, cached on the file's size+mtime
    precompute_lexical fill that cache for many arms in a process pool
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
import sys                                                   # noqa: E402
sys.path.insert(0, str(REPO / "src"))

from lfvqa.dataset.qa import claims as C            # noqa: E402
from lfvqa.dataset.qa import lexical as L           # noqa: E402

RUNS = REPO / "data" / "runs"


def _rel(p: Path) -> Path:
    """A stable relative path for cache keys: under data/runs when it is, else
    under the repo — a merged arm's materialised file lives in iclr2027/."""
    for base in (RUNS, REPO):
        try:
            return p.relative_to(base)
        except ValueError:
            continue
    return p
#: every derived results file: the bundle, the cases, and the two caches.
#: Under iclr2027/ (gitignored) beside the paper that consumes them.
DATA = REPO / "paper_data" / "results"
LEX_CACHE = DATA / "lexical"

MODEL_NAMES = {
    "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "gemma-4-26b-a4b-it": "Gemma4-26B-A4B",
    "keye-vl-1-5-8b": "Keye-VL-1.5-8B",
    "internvl3-5-8b": "InternVL3.5-8B",
}


def grade_key(rec: dict, answer: str, judge: str) -> str:
    """The key ``claims.grade_answer`` caches a verdict under. Both sides of the
    judging job are in it: the answer digest and the kept-claim listing digest
    (see claims.py:385-394). Must stay identical to that code."""
    kept = C.kept_claims(rec)
    listing = "\n".join(f"[{c['id']}] {c['claim']}" for c in kept)
    digest = hashlib.sha1((answer or "").encode()).hexdigest()[:16]
    cdigest = hashlib.sha1(listing.encode()).hexdigest()[:8]
    return (f"[qagen-claims-grade]:[{C.PJ_FINGERPRINT}]:[{judge}]:"
            f"[{rec['example_id']}]:[{cdigest}]:[{digest}]")


# ----------------------------------------------------------------------------
# lexical proxy, cached per arm
# ----------------------------------------------------------------------------
def lexical_for(answers: Path, corpus) -> dict:
    st = answers.stat()
    tag = f"{st.st_size}-{int(st.st_mtime)}"
    key = hashlib.sha1(str(_rel(answers)).encode()).hexdigest()[:12]
    cached = LEX_CACHE / f"{answers.parent.name}.{key}.json"
    if cached.exists():
        d = json.loads(cached.read_text())
        if d.get("_tag") == tag:
            return d
    d = L.score_answers(answers, corpus)
    d["_tag"] = tag
    d["_arm"] = str(_rel(answers))
    LEX_CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(d, indent=1))
    return d


LEX_PERQ_CACHE = DATA / "lexical_perq"
#: the per-answer lexical fields a film-clustered bootstrap needs
PERQ_KEYS = ("rougeL", "claim_rougeL", "covered@0.5", "covered@0.7", "core_claims")


def lexical_perq_for(answers: Path, corpus) -> list:
    """Per-answer lexical rows for one file — ``[film, rougeL, claim_rougeL,
    covered@0.5, covered@0.7, core_claims]`` — so an arm's lexical columns can
    carry the same film-clustered bootstrap interval the judge columns do.
    Cached beside the per-arm aggregate, on the same size+mtime tag."""
    st = answers.stat()
    tag = f"{st.st_size}-{int(st.st_mtime)}"
    key = hashlib.sha1(str(_rel(answers)).encode()).hexdigest()[:12]
    cached = LEX_PERQ_CACHE / f"{answers.parent.name}.{key}.json"
    if cached.exists():
        d = json.loads(cached.read_text())
        if d.get("_tag") == tag:
            return d["rows"]
    from lfvqa.baselines.textqa.score import rubric_key
    from lfvqa.dataset.qa import textsim
    rows = []
    with open(answers, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not (rec.get("film_id") and rec.get("question")):
                continue
            k = rubric_key(rec["film_id"], rec["question"])
            if k not in corpus:
                continue
            core, gold = corpus[k]
            sim = textsim.similarity(rec.get("answer") or "", gold, core)
            rows.append([rec["film_id"]] + [sim[x] for x in PERQ_KEYS])
    LEX_PERQ_CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps({"_tag": tag, "_arm": str(_rel(answers)),
                                  "rows": rows}))
    return rows


_CORPUS = None


def _lex_worker(sub: str) -> str:
    global _CORPUS
    if _CORPUS is None:
        _CORPUS = L.load_core_claims(L.DEFAULT_CLAIMS)
    lexical_for(RUNS / sub / "answers.jsonl", _CORPUS)
    lexical_perq_for(RUNS / sub / "answers.jsonl", _CORPUS)
    return sub


def precompute_lexical(subs, workers: int = None) -> None:
    """ROUGE over ~6k answers is a minute or two per arm single-threaded; fifty
    arms serially is an hour, so fill the cache in parallel first."""
    todo = [s for s in dict.fromkeys(subs) if (RUNS / s / "answers.jsonl").exists()]
    workers = workers or min(8, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sub in pool.map(_lex_worker, todo):
            print(f"  lexical: {sub}", flush=True)
