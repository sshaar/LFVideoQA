"""Evidence-given text QA: build the per-question context for each setting.

Settings (see RESULTS.md):

  cited_scenes_text   the question's evidence scenes, in film order, each
                      rendered exactly as the Screenplay arm renders a scene.
  verifier_view_text  the Stage 3 verifier's view: those same full-text scenes
                      plus the one-line summary of every other scene, all in
                      film order.

"Evidence scenes" = ``script_gate.scenes`` in data/qa/claims/claims.jsonl, the
scene list that Table 1's "Cited scenes" / "Span" columns count
(tools/build_dataset_stats.py). It is the list of scenes the Stage 3 verifier
was shown in full (``scriptgate.render_evidence``'s ``shown``).

Only scene ids are read from the question record. No claim text, reference
answer, belief record, context-set field or outline text enters a prompt;
``leak_check`` asserts it per prompt.

The answer prompt is the Screenplay arm's (``textqa.prompts.build_answer_prompt``
over a document), with one change: the header sentence that names the document.
"""
from __future__ import annotations

import functools
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from lfvqa import paths                                      # noqa: E402
from lfvqa.baselines.textqa import prompts, transcript       # noqa: E402
from lfvqa.dataset.qa import claims as C                     # noqa: E402
from lfvqa.dataset.qa import scriptgate as G                 # noqa: E402

HERE = Path(__file__).resolve().parent
SETTINGS = ("cited_scenes_text", "verifier_view_text")
CACHE_NS = "evidence-given-v1"
SMOKE_SEED = 20261205
SMOKE_PER_TYPE = 5
Q_TYPES = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "N1", "N2", "N3")

#: The Screenplay arm's header is transcript.SCRIPT_HEADER:
#:   "This is the film's complete screenplay: every scene in order, with its slug
#:    line, the action as written, and every line of dialogue attributed to the
#:    character who speaks it. It is the shooting script rather than a record of
#:    the finished film, so it states what was written to happen."
#: Only the first sentence (what the document is) changes.
HEADERS = {
    "cited_scenes_text": (
        "This is a selection of scenes from the film's screenplay: the selected "
        "scenes in order, each with its slug line, the action as written, and "
        "every line of dialogue attributed to the character who speaks it. It is "
        "the shooting script rather than a record of the finished film, so it "
        "states what was written to happen."),
    "verifier_view_text": (
        "This is the film's screenplay with most scenes abridged: every scene in "
        "order, with its slug line; selected scenes are given in full, with the "
        "action as written and every line of dialogue attributed to the character "
        "who speaks it, and every other scene is given as a one-line summary. It "
        "is the shooting script rather than a record of the finished film, so it "
        "states what was written to happen."),
}
SUMMARY_PREFIX = "Summary: "


# --------------------------------------------------------------------------- #
# questions
# --------------------------------------------------------------------------- #
def load_records() -> List[dict]:
    """The 6,327 live questions: dataset.jsonl rows joined to their claims
    record (for script_gate.scenes and kept claims). Order = dataset.jsonl."""
    live = [json.loads(l) for l in open(paths.CLAIMS_DIR / "dataset.jsonl") if l.strip()]
    recs = {}
    for l in open(paths.CLAIMS_DIR / "claims.jsonl"):
        r = json.loads(l)
        recs[r["example_id"]] = r
    out = []
    for d in live:
        r = recs[d["example_id"]]
        assert not r.get("retired"), d["example_id"]
        assert r["question"] == d["question"], d["example_id"]
        out.append(r)
    return out


def smoke_ids(records: List[dict], seed: int = SMOKE_SEED,
              per_type: int = SMOKE_PER_TYPE) -> List[str]:
    by = defaultdict(list)
    for r in records:
        by[r["q_type"]].append(r["example_id"])
    rng = random.Random(seed)
    out = []
    for qt in Q_TYPES:
        out += rng.sample(sorted(by[qt]), per_type)
    return out


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def scene_lines(scene: dict) -> List[str]:
    """One scene exactly as transcript.render_script renders it (title line,
    then one line per non-empty event). tests/test_evidence_given.py checks that
    re-assembling every scene with this reproduces render_script byte for byte."""
    lines = [transcript._scene_title(scene)]
    for event in scene.get("events") or []:
        text = str(event.get("text") or "").strip()
        if not text:
            continue
        if event.get("type") == "dialogue":
            who = str(event.get("character") or "").strip()
            paren = str(event.get("parenthetical") or "").strip().strip("()")
            lines.append(f"{who} ({paren}): {text}" if who and paren
                         else f"{who}: {text}" if who else text)
        else:
            lines.append(text)
    return lines


@functools.lru_cache(maxsize=None)
def film_scenes(film: str) -> List[Tuple[str, dict]]:
    """(scene_id, scene) in film order, from the same screenplay_resolved.json
    the Screenplay arm and the Stage 3 verifier read."""
    scenes = transcript._screenplay_scenes(film)
    return [(f"s_{s['scene_number']:03d}", s) for s in scenes]


@functools.lru_cache(maxsize=None)
def summaries(film: str) -> Dict[str, str]:
    """scene_id -> one-line summary, as scriptgate.render_evidence takes them
    (records.load_film summaries, whitespace collapsed)."""
    f = G._film(film)
    return {s.get("scene_id"): " ".join((s.get("summary") or "").split())
            for s in (f.scenes if f else [])}


def evidence_scenes(rec: dict) -> List[str]:
    return list((rec.get("script_gate") or {}).get("scenes") or [])


def build_document(rec: dict, setting: str) -> Tuple[str, dict]:
    """(document, stats) for one question under one setting."""
    film = rec["film_id"]
    scenes = film_scenes(film)
    ids = {sid for sid, _ in scenes}
    ev = evidence_scenes(rec)
    missing = [s for s in ev if s not in ids]
    if missing:
        raise KeyError(f"{rec['example_id']}: evidence scene(s) {missing} not in screenplay")
    full = set(ev)
    lines: List[str] = [HEADERS[setting], ""]
    n_sum = 0
    if setting == "cited_scenes_text":
        for sid, sc in scenes:
            if sid in full:
                lines += scene_lines(sc) + [""]
    elif setting == "verifier_view_text":
        summ = summaries(film)
        for sid, sc in scenes:
            if sid in full:
                lines += scene_lines(sc) + [""]
                continue
            # render_evidence's STORY CONTEXT skip rules: no summary, or an
            # OMITTED placeholder scene, gets no line.
            s = summ.get(sid) or ""
            if not s or (sc.get("heading") or "").strip().upper() == "OMITTED":
                continue
            lines += [transcript._scene_title(sc), SUMMARY_PREFIX + s, ""]
            n_sum += 1
    else:
        raise ValueError(setting)
    doc = "\n".join(lines)
    a = (rec.get("anchor") or {}).get("scene_id")
    return doc, {"n_full": len(full), "n_summary": n_sum, "anchor_in_full": a in full,
                 "full_scenes": sorted(full)}


def build_prompt(rec: dict, setting: str) -> Tuple[str, str, dict]:
    doc, st = build_document(rec, setting)
    system, user = prompts.build_answer_prompt(rec["question"], doc)
    return system, user, st


def cache_key(rec: dict, setting: str, model: str, system: str, user: str) -> str:
    d = hashlib.sha1((system + "\x00" + user).encode()).hexdigest()[:12]
    return f"[{CACHE_NS}]:[{setting}]:[{model}]:[{rec['example_id']}]:[{d}]"


# --------------------------------------------------------------------------- #
# leak check
# --------------------------------------------------------------------------- #
def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", (s or "").lower()).split())


@functools.lru_cache(maxsize=None)
def film_source_norm(film: str) -> str:
    """The film's whole screenplay (as the Screenplay arm renders it) plus every
    scene summary, normalised: the material a prompt is allowed to contain."""
    return _norm(transcript.render_script(film) + "\n" + "\n".join(summaries(film).values()))


def leak_check(rec: dict, prompt_text: str, allow_source: bool = True) -> List[str]:
    """Strings from the rubric or the reference answer that appear in the
    prompt (case/punctuation/whitespace-normalised substring). Every claim the
    record carries is checked, kept or not, plus the gold answer, its earlier
    S2 version, and every sentence of it with >= 6 words."""
    p = _norm(prompt_text)
    hits = []
    cands = [("claim", c.get("claim", "")) for c in rec.get("claims", [])]
    for fld in ("gold_answer", "gold_answer_s2"):
        g = rec.get(fld) or ""
        cands.append((fld, g))
        for sent in re.split(r"(?<=[.!?])\s+", g):
            if len(sent.split()) >= 6:
                cands.append((fld + ":sentence", sent))
    for kind, text in cands:
        t = _norm(text)
        if t and len(t.split()) >= 4 and t in p:
            # a short claim can occur verbatim in the screenplay itself ("Monk
            # takes the award."); that is the source, not an injected rubric
            if allow_source and t in film_source_norm(rec["film_id"]):
                continue
            if t in _norm(rec.get("question", "")):   # the question is in every prompt by design
                continue
            hits.append(f"{kind}: {text[:80]}")
    return hits
