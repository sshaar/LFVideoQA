"""P4s — verify every kept claim against the SCREENPLAY, not the belief record.

    lfvqa qa.scriptgate --ids IDS.txt --dry-run          # render prompts, count tokens, spend $0
    lfvqa qa.batch create --stage scriptgate --ids IDS.txt   # submit (the only paid path)
    lfvqa qa.batch download && lfvqa qa.batch process
    lfvqa qa.scriptgate --ids IDS.txt                    # replay from cache, write the gated file
    lfvqa qa.scriptgate --all --promote                  # install it as data/qa/claims/claims.jsonl

Why this exists: a 22-question audit against
the script found 3 core claims the film contradicts and 7 more resting on beliefs
the film never shows. Every one is upstream of P4 — witnesses defaulted to the
parser's cast list (a phone partner "sees" what happens in the room), Pass 2b
inventing a target's mind from ``observed_d_behavior``, beliefs carried across
flashback time jumps, silence read as acceptance, ignorance read as false belief.
P4 cannot catch any of it because its evidence IS the extraction: the belief
record plus the pass-1 window. Nothing after Pass 1 ever reads the screenplay.

This stage does. For each live question, one call judges each kept claim against
the raw script of the anchor window (±1) plus every scene the outline cites (plus,
for revision claims, the scene where the prior belief was first recorded). Belief
claims get typed rules — ignorance is not a false belief, "X takes Y to believe P"
needs an observed channel, acceptance needs a visible response — and the falsity
half of "falsely believes" may lean on the pass-1 summaries, which come from the
script-parsing summariser rather than the belief extractor. A claim whose only
failing part is such a qualifier is REWRITTEN without it, not dropped, so the
false-belief types keep their belief content.

Outcomes use the claims file's own vocabulary: ``verdict`` becomes
``script_unsupported`` / ``script_contradicted`` (so ``kept_claims`` excludes them
with no other change), a contradicted CORE claim retires the question with
``retired_why = "script_gate"``, and any change marks ``prose_stale`` so the
existing S2b repair + S3b gold gate re-certify the record.

Spend discipline: this module never calls OpenAI live unless ``--live`` is
passed. Without it every call is served from the cache or reported as PENDING,
and the pending calls are what ``lfvqa qa.batch create --stage scriptgate`` submits.

Salvage (``--salvage``): a question retired because no core claim survived often
keeps two or more supported context claims AND a replacement question the first
call wrote for them — which is never tried, because a replacement is only tried
when a core survives (nothing says what the new question's core would be). With
``--salvage`` those survivors go through the outline-mode call as the outline for
the NEW question: it assigns each a role, re-checks it against the script, and
writes the gold. A second wave, one call per candidate. The replacement must
clear the same shape lints and the same type rule (``--allow-retype``) as any
revision; a candidate whose second call finds no core, or says the survivors do
not answer the new question either, stays retired with the reason recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from pydantic import BaseModel

from lfvqa import paths
from lfvqa.dataset.qa.claims import (DEFAULT_VERIFIER, MIN_CLAIMS, S2B_FINGERPRINT,
                                   kept_claims, repair_prose, selftest_gold)

SCRIPTGATE_DIR = paths.QA_DIR / "scriptgate"
DEFAULT_MAX_CALLS = 4000
#: The screenplay model dir to read; falls back to the first subdir present.
SCRIPT_MODEL = "qwen3.5-27b"
#: Per-scene and total caps on rendered script, in characters. The largest
#: arc in the live corpus renders to ~17k chars over 8 scenes; the caps are a
#: backstop, and truncation is always marked in the prompt, never silent.
SCENE_CHAR_CAP = 14_000
EVIDENCE_CHAR_CAP = 240_000
#: How much of the film the STORY CONTEXT block covers. "whole" (default since
#: the 2026-09-02 hand grade, plan §9): every scene's heading + summary, 8–23k
#: tokens, placed FIRST so all questions of a film share a cacheable prefix.
#: "window" is the earlier ±CONTEXT_BEFORE/AFTER span, kept for comparison.
#: Why whole: four of the five contradictions the gate missed were settled
#: 19–55 scenes from the anchor (the venom is real; Carl never learns Stagg is
#: fake) — a window cannot carry that, and the summaries are cheap.
CONTEXT_MODES = ("whole", "window")
DEFAULT_CONTEXT = "whole"
#: Scenes shown IN FULL = anchor ±WINDOW plus what the outline cites plus the
#: origin scene of a revised / false belief.
WINDOW = 1
#: Scenes shown as heading + pass-1 summary (STORY CONTEXT): this many before
#: and after the anchor, and ±CONTEXT_AROUND every cited/origin scene. Measured
#: 2026-09-02 on the live corpus: only 5 of 169 Q3 false beliefs were first
#: recorded inside the ±1 window and 38 more than 20 scenes earlier; 87 of 503
#: Q2 priors inside it. The full-text window cannot carry that; ~100 tokens of
#: summary per scene can.
CONTEXT_BEFORE = 15
CONTEXT_AFTER = 5
CONTEXT_AROUND = 3
CONTEXT_MAX = 60

_SCENE_RE = re.compile(r"s_\d{3}")
_TAG_RE = re.compile(r"^\s*\[[BF]\d+\]\s*[—–-]*\s*")
_WORD_RE = re.compile(r"[a-z0-9']+")


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #

class _GateVerdict(BaseModel):
    id: str
    label: str          # supported | unsupported | contradicted
    #: Non-empty only when the claim's sole failing part is a truth-value or
    #: ignorance qualifier and the belief itself is supported: the claim
    #: rewritten without that qualifier.
    rewrite: str
    why: str


class GateOut(BaseModel):
    verdicts: List[_GateVerdict]
    #: Do the SURVIVING claims still answer the question as asked? "yes" | "no".
    answers_question: str
    #: Gold prose asserting exactly the surviving claims; "" when nothing changed.
    revised_gold: str
    #: A replacement question the surviving core claims answer; "" unless
    #: answers_question is "no" and at least two core claims survive.
    revised_question: str
    #: The type the revised question tests (Q1..Q8, N1..N3); "" when no revision.
    revised_type: str
    revision_note: str


class _DraftVerdict(BaseModel):
    id: str
    label: str          # supported | unsupported | contradicted
    #: The outline claim rewritten as one self-contained proposition (S2's job).
    final: str
    #: core | context (P4's job).
    role: str
    why: str


class DraftGateOut(BaseModel):
    """Outline mode: one call replaces S2 (gold + claim set), P4 (roles, record
    check) and the script gate. Same question-level fields as GateOut."""
    verdicts: List[_DraftVerdict]
    answers_question: str
    revised_gold: str
    revised_question: str
    revised_type: str
    revision_note: str


DRAFT_ADDENDUM = """\

INPUT MODE — OUTLINE. The CLAIMS below are a drafted ANSWER OUTLINE, not a final \
claim set: a line may be compound, use pronouns, or carry a scene locator. For \
each numbered claim, besides the label, return:
- "final": the claim rewritten as ONE self-contained, judgeable proposition of \
at most 25 words — names not pronouns, no scene locators (where and when belong \
to the question), no annotation vocabulary, the outline's meaning kept exactly \
(never strengthened, weakened or merged). If the line joins several assertions, \
keep the one the question requires and say in "why" what was dropped; if only a \
sub-assertion is supportable, "final" is that sub-assertion and the label \
judges it. Empty string when the label is not "supported".
- "role": "core" if a complete, correct answer to the QUESTION must assert it \
(ask: could an answer omit it and still fully answer what was asked? if yes, \
it is not core); "context" for premise, setup, a restatement of the question's \
scenario, naming who spoke, or background the question did not ask for. When \
unsure, "context".
"answers_question" is then judged over the supported CORE claims, and \
"revised_gold" is REQUIRED here: the gold answer, 60-140 words of plain prose, \
asserting every supported claim in its "final" wording, each recognisably, and \
nothing else."""



def drafts_as_claims(drafts: Iterable[dict]) -> List[dict]:
    """Curated drafts (S1c) as pseudo claims records the gate can take: the
    outline claims are the claim set, every one provisionally core and kept, and
    there is no gold yet — the gate writes it."""
    from lfvqa.dataset.qa.holder_labels import label_for

    out = []
    for d in drafts:
        outline = [c for c in (d.get("answer_outline") or [])
                   if (c.get("claim") or "").strip()]
        claims = [{"id": f"c{i + 1}", "claim": c["claim"].strip(), "outline_index": i,
                   "role": "core", "verdict": "entailed",
                   "source_path": c.get("source_path", "")}
                  for i, c in enumerate(outline)]
        if not claims:
            continue
        out.append({
            "example_id": d["example_id"], "film_id": d["film_id"],
            "q_type": d["q_type"], "holder": d.get("holder"),
            "holder_label": label_for(d["film_id"], d.get("holder")),
            "anchor": d.get("anchor"), "question": d["question"],
            "gold_answer": "", "distractor": d.get("distractor", ""),
            "claims": claims, "n_claims": len(claims), "n_kept": len(claims),
            "n_core": len(claims), "retired": False, "retired_why": None,
            "prose_stale": False, "thin_core": len(claims) < MIN_CLAIMS,
            "from_draft": True})
    return out


#: Retirement policies.
#:   strict  — any core contradicted, or fewer than MIN_CLAIMS kept, or no core.
#:   guarded — no core survives, or contradicted cores >= surviving cores.
#:             Matches the hand grade's outcomes on 21 of 23 (§11). Default.
#:   lenient — no core survives.
POLICIES = ("strict", "guarded", "lenient")
DEFAULT_POLICY = "guarded"
Q_TYPES = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "N1", "N2", "N3")


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #

P4S_SYSTEM = """\
You verify the claims of a film-QA gold answer against the film's SCREENPLAY. \
The claims were derived from an automatic belief annotation that is sometimes \
wrong; the script is the ground truth here. Judge ONLY from the text shown. \
Film knowledge, plausibility, and narrative sense are not evidence.

For each numbered CLAIM return one label:
- "supported" — the script shown establishes it; a careful reader must conclude it.
- "unsupported" — the script shown does not establish it (silence, absence, or \
an inference the text does not force).
- "contradicted" — the script shown says otherwise.
Default to "unsupported" when unsure: a wrong claim corrupts every answer graded \
against it, while a dropped claim costs one point of coverage.

PRESENCE. A claim that puts a person at a moment (witnesses, hears, sees, is \
told, learns) needs that person physically there in the text. A character who \
is only mentioned is not present. A character on the other end of a phone call \
or an INTERCUT conversation perceives only what is said on the line — never \
gestures, looks, or actions in the other room. Someone asleep, unconscious, \
out of earshot, or elsewhere perceives nothing. The cast lists shown come from \
a parser and may include people who are merely mentioned; the text decides.

BELIEF CLAIMS — the rules that matter:
- "X believes P" is supported when X asserts P, acts on P, endorses or goes \
along with P, or is told P and shows no doubt. Do not require the proposition \
to be spoken verbatim; a response that builds on P shows belief in P. X being \
absent when not-P happened is NOT belief in P.
- "X knows / understands / learns Q": supported when X witnesses Q, is told Q, \
or is present when Q becomes evident — a realization by witnessing needs no \
statement. Contradicted when the film shows X acting on not-Q or being kept \
from Q (check the WHOLE STORY CONTEXT, not just the anchor).
- "X falsely believes P" / "X is wrong" / "X's belief is mistaken" has two \
halves. The belief half follows the rules above. The falsity half is judged \
against the WHOLE film: it is supported only when some scene establishes not-P, \
and it is CONTRADICTED when the film shows P to be true — a belief the story \
treats as delusion early and vindicates late is a true belief. If the belief \
half is supported and the falsity half is merely not established, label the \
claim "supported" and put the claim REWRITTEN WITHOUT the qualifier in \
"rewrite" (same meaning otherwise, <=25 words, names not pronouns). A claim \
that consists ONLY of the qualifier ("X's belief is wrong") is contradicted \
when P is true and unsupported when nothing settles it.
- "X does not know Q": supported only if Q happened where X was absent and no \
scene in the film shows X told or learning it; ignorance by silence alone is \
unsupported.
- "X takes / thinks / believes Y believes P" is supported only with an observed \
channel: X sees or hears Y assert or act on P; X tells Y P; X is present when Y \
is told P; or X and Y both witness the event P describes. In every case the \
text must let X identify what P is about — overhearing one side of a phone \
call to an unnamed party is not a channel. X's own view of P projected onto Y \
is unsupported. If Y visibly does not hold P in X's presence, it is contradicted.
- "X accepts / believes / rejects what Y said" needs a visible response from X \
— words, action, or going along with it. Silence is unsupported. The tell \
itself ("Y tells X P") is supported if the text shows it with X present.
- "X learns P by witnessing" / "by being told" / "by inference": the route \
must be the one in the text.
- "X revises / realizes / changes their mind": the prior belief must be visible \
in the same story period. A belief from a flashback or a different year does \
not carry into another period; a "revision" whose prior lives on the other side \
of a time jump is unsupported.
- "A happens before B": judge from scene order; no belief reasoning needed.

STORY CONTEXT is the WHOLE film: one line per scene, in film order, with the \
heading and a short neutral summary from an independent pass; the scenes shown \
in full below are marked *. Read all of it before judging. Use it for what \
happened anywhere in the film, who was present where, the order of events, \
which story period a scene belongs to, whether a character ever learns \
something, and whether a belief is true or false in the end. Never use it to \
establish what anyone believes or thinks — only the full text can — and never \
use it to contradict a belief a character visibly holds in the full text.

AFTER THE VERDICTS — the surviving set. Take the claims you labelled \
"supported" (with any rewrites applied). Then:
- "answers_question": "yes" if a complete answer built from the surviving CORE \
claims alone still fully answers the QUESTION as asked; "no" if the dropped \
claims were what the question was about (e.g. the question asks what a person \
works out, and every surviving claim is about someone else).
- "revised_gold": if you dropped or rewrote ANY claim, write the gold answer \
again as 60-140 words of plain prose that asserts every surviving claim, each \
recognisably, and asserts NOTHING beyond them — no dropped content, no new \
facts, names in normal case, no scene ids. Empty string if nothing changed.
- "revised_question": only when answers_question is "no" AND at least two \
surviving claims are core: write ONE replacement question that those surviving \
core claims answer completely, following these rules exactly — one open \
interrogative (what / how / when / who), never a yes/no or an "A or B"; open \
with a short diegetic anchor (a place, occasion or object, at most 12 words, \
never an outcome and never a scene id); ask about the TOPIC of the belief, \
never state its value or that it is false; no ", and what supports that" tail; \
use only character names that the original question or the surviving claims \
already use; the question must not be answerable from its own wording. If the \
surviving claims are only events with no belief, knowledge or perception in \
them, write the question anyway and type it honestly below. Empty string \
otherwise. Then also fill revised_gold for the revised question.
- "revised_type": the type the revised question tests, one of: Q1 cohort \
knowledge split (what each of several people takes to be the case at one \
moment); Q2 realization moment (when someone's understanding changes); Q3 \
in-scene false belief (what someone takes to be the case right before acting); \
Q4 source attribution (how a fact reaches someone); Q5 first-order ToM (what X \
takes Y to believe); Q6 higher-order ToM (what X takes Y to believe about Z); \
Q7 deception detection (what X makes of what X is told); Q8 ordered discoveries; \
N1 epistemic arc across the film; N2 how X's model of Y changes; N3 causal chain \
to a belief. Empty string when there is no revised question.
- "revision_note": one sentence on why the question still holds, or what it \
now asks instead. Empty string if nothing changed.

Return ONLY the JSON object: one verdict per claim id ("rewrite" empty unless \
the qualifier rule applies, "why" one short sentence citing the scene), then \
answers_question, revised_gold, revised_question, revised_type, revision_note."""

P4S_FINGERPRINT = hashlib.sha1(P4S_SYSTEM.encode()).hexdigest()[:8]
DRAFTGATE_FINGERPRINT = hashlib.sha1((P4S_SYSTEM + DRAFT_ADDENDUM).encode()).hexdigest()[:8]


# --------------------------------------------------------------------------- #
# Evidence: the screenplay
# --------------------------------------------------------------------------- #

_SCRIPT_CACHE: Dict[str, Dict[str, dict]] = {}
_FILM_CACHE: Dict[str, object] = {}


def load_script(film_id: str, model: str = SCRIPT_MODEL) -> Dict[str, dict]:
    """scene_id -> resolved screenplay scene (heading, characters, events)."""
    if film_id not in _SCRIPT_CACHE:
        base = paths.SCRIPTS_DIR / film_id
        candidates = [base / model] + sorted(p for p in base.iterdir() if p.is_dir()) \
            if base.is_dir() else []
        path = next((c / "screenplay_resolved.json" for c in candidates
                     if (c / "screenplay_resolved.json").exists()), None)
        if path is None:
            raise FileNotFoundError(f"no screenplay_resolved.json under {base}")
        data = json.loads(path.read_text())
        _SCRIPT_CACHE[film_id] = {f"s_{s['scene_number']:03d}": s
                                  for s in data.get("scenes", [])}
    return _SCRIPT_CACHE[film_id]


def _film(film_id: str):
    if film_id not in _FILM_CACHE:
        from lfvqa.dataset.qa.records import load_film
        _FILM_CACHE[film_id] = load_film(film_id)
    return _FILM_CACHE[film_id]


def _norm(text: str) -> Set[str]:
    return set(_WORD_RE.findall((text or "").lower()))


def _similar(a: str, b: str, floor: float = 0.75) -> bool:
    wa, wb = _norm(a), _norm(b)
    if not wa or not wb:
        return False
    if wa == wb:
        return True
    return len(wa & wb) / len(wa | wb) >= floor


def origin_texts(q_type: str, basis: Optional[List[dict]]) -> List[str]:
    """The belief texts whose first appearance the judge should see."""
    if not basis:
        return []
    key = {"Q2": "prior_belief", "N3": "prior_belief", "Q3": "false_belief"}.get(q_type)
    if key is None:
        return []
    return [_TAG_RE.sub("", r.get(key, "") or "")
            for r in basis if isinstance(r, dict) and r.get(key)]


def prior_origin_scenes(film, holder: str, basis: Optional[List[dict]],
                        anchor: str, limit: int = 2) -> List[str]:
    """Scenes where a revision's ``prior_belief`` was first recorded (see
    :func:`belief_origin_scenes`)."""
    return belief_origin_scenes(
        film, holder, [_TAG_RE.sub("", r.get("prior_belief", "") or "")
                       for r in (basis or []) if isinstance(r, dict)
                       and r.get("prior_belief")], anchor, limit)


def belief_origin_scenes(film, holder: str, texts: List[str], anchor: str,
                         limit: int = 2) -> List[str]:
    """Scenes before ``anchor`` where each belief text first appears in the
    holder's timeline.

    A prior arrives as ``[B44] — text``; the tag is a per-run rendering with
    no index on disk, so the text is matched against the holder's earlier
    updates (inferred claims, told propositions, revised-to beliefs, false
    beliefs). This is what lets the judge see that Patrick's "next opponent is
    Art" was formed in the 2006 flashback, thirteen years before the elevator.
    Reworded carries are missed — that is what STORY CONTEXT is for.
    """
    if not film or not texts:
        return []
    timeline = (film.first_order or {}).get(holder) or {}
    updates = timeline.get("updates", []) or []
    anchor_n = int(anchor[2:]) if _SCENE_RE.fullmatch(anchor or "") else None
    priors = texts
    found: List[str] = []
    for prior in priors:
        if not prior.strip():
            continue
        hit = None
        for update in updates:
            sid = update.get("scene_id", "")
            n = int(sid[2:]) if _SCENE_RE.fullmatch(sid) else None
            if anchor_n is not None and n is not None and n >= anchor_n:
                break
            texts = ([i.get("claim", "") for i in update.get("inferred") or []]
                     + [t.get("proposition", "") for t in update.get("told") or []]
                     + [r.get("revised_to", "") for r in update.get("revisions") or []]
                     + list(update.get("false_beliefs_held") or []))
            if any(_similar(prior, t) for t in texts):
                hit = sid
                break        # the FIRST scene it appears in is the origin
        if hit and hit not in found:
            found.append(hit)
        if len(found) >= limit:
            break
    return found


def scene_ids_for(rec: dict, draft: Optional[dict], film,
                  basis: Optional[List[dict]]) -> Tuple[List[str], Dict[str, str]]:
    """Ordered scene ids to show, and why each is there."""
    anchor = (rec.get("anchor") or {}).get("scene_id", "")
    why: Dict[str, str] = {}
    if _SCENE_RE.fullmatch(anchor):
        k = int(anchor[2:])
        for j in range(k - WINDOW, k + WINDOW + 1):
            why[f"s_{j:03d}"] = "anchor" if j == k else "window"
    outline = (draft or {}).get("answer_outline") or []
    for sid in _SCENE_RE.findall(json.dumps(outline)):
        why.setdefault(sid, "cited")
    texts = origin_texts(rec.get("q_type", ""), basis)
    for sid in belief_origin_scenes(film, rec.get("holder", ""), texts, anchor):
        why.setdefault(sid, "prior_origin")
    return sorted(why), why


def context_scene_ids(anchor: str, full_ids: Iterable[str], n_scenes: int,
                      before: int = CONTEXT_BEFORE, after: int = CONTEXT_AFTER,
                      around: int = CONTEXT_AROUND, cap: int = CONTEXT_MAX
                      ) -> List[str]:
    """The STORY CONTEXT span: anchor−before..anchor+after, ±around each scene
    shown in full, clipped to the film and capped (nearest-to-anchor first)."""
    if not _SCENE_RE.fullmatch(anchor or ""):
        return []
    k = int(anchor[2:])
    wanted: Set[int] = set(range(k - before, k + after + 1))
    for sid in full_ids:
        if _SCENE_RE.fullmatch(sid):
            j = int(sid[2:])
            wanted.update(range(j - around, j + around + 1))
    wanted = {j for j in wanted if 1 <= j <= n_scenes}
    keep = sorted(wanted, key=lambda j: (abs(j - k), j))[:cap]
    return [f"s_{j:03d}" for j in sorted(keep)]


def _dialogue_names(scene: dict) -> List[str]:
    seen: List[str] = []
    for ev in scene.get("events", []) or []:
        if ev.get("type") == "dialogue":
            name = (ev.get("character") or "").strip()
            if name and name not in seen:
                seen.append(name)
    return seen


def render_evidence(film_id: str, scene_ids: Iterable[str], why: Dict[str, str],
                    anchor: str, context: str = DEFAULT_CONTEXT
                    ) -> Tuple[str, str, List[str]]:
    """(SCRIPT block, STORY CONTEXT block, scene ids shown in full)."""
    from lfvqa.dataset.beliefs.screenplay import render_scene

    script = load_script(film_id)
    film = _film(film_id)
    summaries = {s.get("scene_id"): s.get("summary", "")
                 for s in (film.scenes if film else [])}
    parts = [f"SCRIPT (full text; scenes in film order; the question's anchor is {anchor}):"]
    used = len(parts[0])
    shown: List[str] = []
    for sid in scene_ids:
        scene = script.get(sid)
        if scene is None:
            continue
        text = render_scene(scene)
        if len(text) > SCENE_CHAR_CAP:
            text = text[:SCENE_CHAR_CAP] + "\n[... scene truncated for length ...]"
        head = (f"\n=== {sid} | {scene.get('heading', '')} | role: {why.get(sid, '')}\n"
                f"cast list (parser; may include people only mentioned): "
                f"{', '.join(scene.get('characters') or []) or '(none)'}\n"
                f"has dialogue: {', '.join(_dialogue_names(scene)) or '(none)'}\n")
        block = head + text
        if used + len(block) > EVIDENCE_CHAR_CAP:
            parts.append(f"\n[... {sid} and later scenes omitted for length ...]")
            break
        parts.append(block)
        used += len(block)
        shown.append(sid)
    if context == "whole":
        ctx = sorted(script)
        label = "every scene of the film"
    else:
        ctx = context_scene_ids(anchor, shown, len(script))
        label = "scenes around the ones shown in full"
    lines = []
    for sid in ctx:
        scene = script.get(sid)
        summary = " ".join((summaries.get(sid) or "").split())
        if scene is None or not summary:
            continue
        if (scene.get("heading") or "").strip().upper() == "OMITTED":
            continue        # a placeholder the summariser describes at length
        mark = "*" if sid in shown else " "
        lines.append(f"{mark}{sid} | {scene.get('heading', '')} | {summary}")
    context_block = ""
    if lines:
        context_block = (f"STORY CONTEXT ({label}; heading + short neutral summary, "
                         f"film order; * = shown in full below):\n" + "\n".join(lines))
    return "\n".join(parts), context_block, shown


def build_prompt(rec: dict, draft: Optional[dict], context: str = DEFAULT_CONTEXT
                 ) -> Tuple[str, str, List[str]]:
    """(user prompt, cache digest, scenes shown) for one claims record.

    Layout: FILM + STORY CONTEXT first (identical for every question of a film,
    so the prompt cache can serve it), then the question, its claims, and the
    full-text scenes."""
    from lfvqa.dataset.qa.rubric import basis_for

    film_id = rec["film_id"]
    anchor = (rec.get("anchor") or {}).get("scene_id", "")
    film = _film(film_id)
    basis = None
    if rec.get("q_type") in ("Q2", "N3", "Q3"):
        try:
            basis = basis_for(film_id, rec["q_type"], rec.get("holder"), anchor)
        except Exception:
            basis = None
    sids, why = scene_ids_for(rec, draft, film, basis)
    script_block, context_block, shown = render_evidence(film_id, sids, why, anchor,
                                                         context)
    kept = kept_claims(rec)
    listing = "\n".join(f"[{c['id']}] {c['claim']}" for c in kept)
    user = (f"FILM: {film_id}\n\n{context_block}\n\n"
            f"QUESTION: {rec['question']}\n"
            f"HOLDER (the character the question is about): "
            f"{rec.get('holder_label') or rec.get('holder') or ''}\n\n"
            f"CLAIMS:\n{listing}\n\n{script_block}")
    digest = hashlib.sha1((listing + context_block + script_block).encode()).hexdigest()[:8]
    return user, digest, shown


# --------------------------------------------------------------------------- #
# The call — cache, collect, or (only with --live) call
# --------------------------------------------------------------------------- #

class Pending(Exception):
    """The result is not cached and this run may not call out."""


def _call(system: str, user: str, schema, key: str, model: str,
          effort: str, live: bool):
    from lfvqa.common.cache import get_cached_response, set_active_model
    from lfvqa.common.openai import llm
    from lfvqa.common.openai.llm import DEFAULT_EFFORT, DEFAULT_VERBOSITY
    from lfvqa.dataset.qa import batch as batch_mod

    set_active_model(model)
    final = key if effort == DEFAULT_EFFORT else f"{key}:[eff={effort},verb={DEFAULT_VERBOSITY}]"
    cached = get_cached_response(final)
    if cached is not None:
        return schema.model_validate(cached)
    if batch_mod.is_collecting():
        # The twin records the request and raises batch._Pending.
        return llm.run_pass(system, user, schema, cache_key=key, model=model,
                            effort=effort)
    if live:
        from lfvqa.dataset.qa.claims import _call as live_call
        return live_call(system, user, schema, key, model, effort)
    raise Pending(final)


_TYPE_CODE_RE = re.compile(r"\b([QN]\d)\b", re.I)


def _type_code(text: str) -> str:
    """'Q1 cohort knowledge split (...)' -> 'Q1'. The model echoes the
    description it was shown; only the code is the type."""
    m = _TYPE_CODE_RE.search(text or "")
    return m.group(1).upper() if m else ""


_VERB_PAIR_RE = re.compile(
    r"\b(understand|understands|know|knows|believe|believes|think|thinks|take|takes|"
    r"assume|assumes|expect|expects)\s+or\s+"
    r"(understand|understands|know|knows|believe|believes|think|thinks|take|takes|"
    r"assume|assumes|expect|expects)\b", re.I)


_PRONOUN_RE = re.compile(r"\b(he|she|they|him|her|them|his|hers|their|theirs|"
                         r"himself|herself|themselves)\b", re.I)
_INTERROGATIVE_RE = re.compile(r"\b(what|how|when|who|whom|whose|which|why|does|do|"
                               r"did|is|are|was|were|has|have|had)\b", re.I)


def _question_body(question: str) -> str:
    """The question after its anchor clause — the text before the first comma
    when that opening carries no interrogative — else the question itself."""
    head, sep, rest = (question or "").partition(",")
    if sep and not _INTERROGATIVE_RE.search(head):
        return rest
    return question


def _mentions(text: str, holder: str) -> bool:
    """Any word of the holder's label (>2 letters) appears in the text."""
    words = [w for w in re.findall(r"[A-Za-z']+", holder or "") if len(w) > 2]
    low = (text or "").lower()
    return any(re.search(r"\b" + re.escape(w.lower()) + r"\b", low) for w in words)


def revision_lints(question: str, core_claims: List[dict], holder: Optional[str],
                   q_type: Optional[str], original_question: str) -> List[str]:
    """The shape lints, read for a REPLACEMENT question.

    Two of the corpus lints misfire on revisions by construction and are
    re-read here rather than dropped: ``disjunctive`` when the only " or " is a
    verb pair ("understand or believe"), and ``answer_in_question`` when the
    overlap with the first core claim is carried by character names the
    question is entitled to use (a cohort question names its cohort). The
    overlap is recomputed with the names in the original question and the
    surviving claims removed from both sides.
    """
    from lfvqa.dataset.qa import lints as lints_mod

    first = core_claims[0]["claim"] if core_claims else None
    problems = lints_mod.lint(question, first_claim=first, holder=holder, q_type=q_type)
    # A replacement must stay about the same holder: the record's holder is the
    # join key to its belief basis, and a question that quietly moves to another
    # character (Joan -> Grace) is a different question under the same id. The
    # name surviving only in the ANCHOR clause does not count ("At Rhodes's
    # trailer, how does Josie's reaction change?" passed the whole-question test
    # and is about Josie): the body must name the holder or carry a pronoun for
    # them. Skim of the 30-film run's 139 accepted replacements, 2026-09-08: 4
    # had moved this way, 4 more named the holder in the anchor and said "she"
    # or "his" in the body, which is fine.
    if holder and _mentions(original_question, holder):
        body = _question_body(question)
        if not _mentions(question, holder) or (
                body is not question and not _mentions(body, holder)
                and not _PRONOUN_RE.search(body)):
            problems.append("holder_changed")
    if "disjunctive" in problems:
        core = question.split(",", 1)[1] if "," in question else question
        stripped = _VERB_PAIR_RE.sub(" ", core)
        if " or " not in stripped.lower():
            problems.remove("disjunctive")
    if "answer_in_question" in problems and first:
        names = set()
        for text in [original_question, question] + [c["claim"] for c in core_claims]:
            names.update(w.lower() for w in re.findall(r"\b[A-Z][a-z]+\b", text or ""))
        strip = lambda t: " ".join(w for w in (t or "").split() if w.strip(".,;:?!'\"").lower() not in names)
        if lints_mod.answer_overlap(strip(question), strip(first)) < lints_mod.ANSWER_OVERLAP_MAX:
            problems.remove("answer_in_question")
    return problems


def gate_question(rec: dict, draft: Optional[dict], model: str = DEFAULT_VERIFIER,
                  effort: str = "medium", live: bool = False,
                  context: str = DEFAULT_CONTEXT) -> dict:
    """One P4s verdict record for a live claims record."""
    user, digest, shown = build_prompt(rec, draft, context)
    outline_mode = bool(rec.get("from_draft"))
    if outline_mode:
        # A salvage input shares its example_id with the record it came from
        # and, when every claim survived as context, its listing and scenes
        # too — and the QUESTION is not in the digest. Its own namespace keeps
        # the second call from replaying the first.
        prefix = "[qagen-claims-salvage]" if rec.get("salvage_from") else "[qagen-claims-draftgate]"
        key = f"{prefix}:[{DRAFTGATE_FINGERPRINT}]:[{rec['example_id']}]:[{digest}]"
        got = _call(P4S_SYSTEM + DRAFT_ADDENDUM, user, DraftGateOut, key, model,
                    effort, live)
    else:
        key = (f"[qagen-claims-scriptgate]:[{P4S_FINGERPRINT}]:[{rec['example_id']}]:"
               f"[{digest}]")
        got = _call(P4S_SYSTEM, user, GateOut, key, model, effort, live)
    valid = {c["id"] for c in kept_claims(rec)}
    verdicts = {}
    for v in got.verdicts:
        if v.id in valid:
            if outline_mode:
                verdicts[v.id] = {"label": v.label, "rewrite": "", "why": v.why,
                                  "final": " ".join(v.final.split()),
                                  "role": v.role.strip().lower()}
            else:
                verdicts[v.id] = {"label": v.label, "rewrite": " ".join(v.rewrite.split()),
                                  "why": v.why}
    for cid in valid:
        # A claim the judge skipped is unsupported, not missing — the same
        # "no hole in the denominator" rule PJ applies.
        verdicts.setdefault(cid, {"label": "unsupported", "rewrite": "",
                                  "why": "no verdict returned"})
    return {"example_id": rec["example_id"], "film_id": rec["film_id"],
            "q_type": rec["q_type"], "scenes": shown, "verdicts": verdicts,
            "answers_question": (got.answers_question or "yes").strip().lower(),
            "revised_gold": " ".join(got.revised_gold.split()),
            "revised_question": " ".join(got.revised_question.split()),
            "revised_type": _type_code(got.revised_type),
            "revision_note": got.revision_note.strip(),
            "verifier": model,
            "p4s_fingerprint": DRAFTGATE_FINGERPRINT if outline_mode else P4S_FINGERPRINT,
            "outline_mode": outline_mode, "evidence_chars": len(user)}


# --------------------------------------------------------------------------- #
# Applying verdicts to a claims record
# --------------------------------------------------------------------------- #

_GOLD_FIELDS = ("gold_verdicts", "gold_recall", "gold_gaps", "build_error",
                "judge", "pj_fingerprint")


def apply_gate(rec: dict, gate: dict, policy: str = DEFAULT_POLICY,
               allow_retype: bool = False) -> dict:
    """A new claims record with the gate's verdicts folded in. Pure.

    ``policy`` decides retirement (see POLICIES). When the gate says the
    surviving claims no longer answer the question, a revised question is
    accepted only if it passes the shape lints and tests the same type
    (``allow_retype`` records a type change instead of retiring on it).
    """
    out = json.loads(json.dumps(rec))
    verdicts = gate["verdicts"]
    n = Counter()
    core_contradicted = False
    for claim in out["claims"]:
        v = verdicts.get(claim["id"])
        if v is None or claim.get("verdict") != "entailed":
            continue
        n["judged"] += 1
        label = v["label"]
        claim["script_why"] = v.get("why", "")
        if rec.get("from_draft") and v.get("role") in ("core", "context"):
            claim["role"] = v["role"]
        if label == "supported":
            n["supported"] += 1
            if v.get("rewrite") and v["rewrite"] != claim["claim"]:
                claim["script_rewrite_from"] = claim["claim"]
                claim["claim"] = v["rewrite"]
                n["rewritten"] += 1
            if rec.get("from_draft") and v.get("final") and v["final"] != claim["claim"]:
                claim["outline_claim"] = claim["claim"]
                claim["claim"] = v["final"]
        elif label == "contradicted":
            claim["verdict"] = "script_contradicted"
            n["contradicted"] += 1
            if claim.get("role", "core") == "core":
                core_contradicted = True
                n["core_contradicted"] += 1
        else:
            claim["verdict"] = "script_unsupported"
            n["unsupported"] += 1
    kept = kept_claims(out)
    core = [c for c in kept if c.get("role", "core") == "core"]
    n_core_contra = n["core_contradicted"]
    changed = bool(n["unsupported"] or n["contradicted"] or n["rewritten"]
                   or rec.get("from_draft"))     # a draft has no gold yet: always write it
    reason = None
    if not core:
        reason = "no_core"
    elif policy == "strict":
        if core_contradicted:
            reason = "core_contradicted"
        elif len(kept) < MIN_CLAIMS:
            reason = "kept_below_min"
    elif policy == "guarded" and n_core_contra and n_core_contra >= len(core):
        reason = "core_mostly_contradicted"
    out["n_kept"], out["n_core"] = len(kept), len(core)
    out["thin_core"] = len(core) < MIN_CLAIMS

    # --- the question itself: does the surviving set still answer it?
    answers = (gate.get("answers_question") or "yes") == "yes"
    revised_q = gate.get("revised_question") or ""
    revised_type = gate.get("revised_type") or ""
    revision = {"answers_question": answers, "revised": False, "lints": [],
                "revised_type": revised_type, "note": gate.get("revision_note", "")}
    if reason is None and not out.get("retired") and not answers:
        problems = revision_lints(revised_q, core, out.get("holder"), out.get("q_type"),
                                  out.get("question", "")) if revised_q else ["no_revision"]
        revision["lints"] = problems
        same_type = revised_type == out.get("q_type")
        if problems:
            reason = "not_answerable"
        elif not same_type and not allow_retype:
            reason = "not_answerable"
            revision["lints"] = [f"type_changed:{revised_type or '?'}"]
        else:
            out["question_revised_from"] = out["question"]
            out["question"] = revised_q
            revision["revised"] = True
            if not same_type:
                out["q_type_original"] = out["q_type"]
                out["q_type"] = revised_type
            changed = True

    if reason and not out.get("retired"):
        out["retired"], out["retired_why"] = True, "script_gate"
    if changed and not out.get("retired"):
        # The prose (and any gold verdicts) were certified against the old
        # set; both must be redone. Cleared, not left stale-but-plausible.
        for field in _GOLD_FIELDS:
            out.pop(field, None)
        revised_gold = gate.get("revised_gold") or ""
        if revised_gold:
            out["gold_answer_s2"] = out.get("gold_answer_s2") or out["gold_answer"]
            out["gold_answer"] = revised_gold
            out["prose_repaired"] = True
            out["prose_stale"] = False
            out["s2b_fingerprint"] = f"scriptgate:{gate.get('p4s_fingerprint')}"
        else:
            out["prose_stale"] = True
    out["script_gate"] = {"p4s_fingerprint": gate.get("p4s_fingerprint"),
                          "scenes": gate.get("scenes", []),
                          "judged": n["judged"], "supported": n["supported"],
                          "unsupported": n["unsupported"],
                          "contradicted": n["contradicted"],
                          "core_contradicted": n_core_contra,
                          "rewritten": n["rewritten"], "changed": changed,
                          "policy": policy, "reason": reason,
                          "revision": revision}
    return out


# --------------------------------------------------------------------------- #
# Salvage: a no-core retirement whose survivors answer the replacement question
# --------------------------------------------------------------------------- #

_SALVAGE_FROM = ("judged", "supported", "unsupported", "contradicted", "reason",
                 "scenes")


def salvage_record(gated: dict, gate: dict, allow_retype: bool = False
                   ) -> Tuple[Optional[dict], str]:
    """The outline-mode input for a second call on a ``no_core`` retirement, or
    ``(None, why)``. Pure.

    Only a ``no_core`` retirement qualifies: the question's own content died,
    but at least MIN_CLAIMS supported claims remain and the first call wrote a
    replacement question for them. The survivors are handed over as the outline
    for the NEW question (every one provisionally core; the call decides), under
    their original ids so a salvaged claim still points at the claim it was. The
    replacement must clear the same lints and the same type rule as any other
    revision — the 30-film run's candidates were 146, of which 101 pass the
    lints and 15 also keep their type, so without ``allow_retype`` this is a
    small salvage.
    """
    sg = gated.get("script_gate") or {}
    if not gated.get("retired") or sg.get("reason") != "no_core":
        return None, "not_no_core"
    if gated.get("retired_why") != "script_gate":
        return None, "retired_earlier"
    survivors = kept_claims(gated)
    if len(survivors) < MIN_CLAIMS:
        return None, "survivors_below_min"
    revised_q = gate.get("revised_question") or ""
    if not revised_q:
        return None, "no_revision"
    revised_type = gate.get("revised_type") or ""
    q_type = gated.get("q_type")
    same_type = revised_type == q_type
    if not same_type and not allow_retype:
        return None, f"type_changed:{revised_type or '?'}"
    lint_type = revised_type if revised_type in Q_TYPES else q_type
    problems = revision_lints(revised_q, survivors, gated.get("holder"), lint_type,
                              gated.get("question", ""))
    if problems:
        return None, "lints:" + ",".join(problems)
    out = json.loads(json.dumps(gated))
    out["question_revised_from"] = out["question"]
    out["question"] = revised_q
    if not same_type:
        out["q_type_original"] = q_type
        out["q_type"] = revised_type
    for claim in out["claims"]:
        if claim.get("verdict") == "entailed":
            claim["salvage_role_from"] = claim.get("role", "core")
            claim["role"] = "core"
    out["gold_answer"] = ""
    out["retired"], out["retired_why"] = False, None
    out["from_draft"] = True
    out["salvage_from"] = {k: sg.get(k) for k in _SALVAGE_FROM}
    out.pop("script_gate", None)
    for field in _GOLD_FIELDS:
        out.pop(field, None)
    out["n_kept"] = out["n_core"] = len(survivors)
    out["thin_core"] = len(survivors) < MIN_CLAIMS
    return out, ""


def apply_salvage(cand: dict, gate2: dict, policy: str = DEFAULT_POLICY,
                  allow_retype: bool = False) -> dict:
    """Fold the second call into the salvage input. One replacement only: when
    the survivors do not answer the NEW question either, the record comes back
    retired rather than chasing a third question. Pure."""
    gate2 = dict(gate2)
    if (gate2.get("answers_question") or "yes") != "yes":
        gate2["revised_question"] = ""
    out = apply_gate(cand, gate2, policy=policy, allow_retype=allow_retype)
    out.pop("from_draft", None)
    if not out["retired"]:
        # salvage_record read the lints over ALL survivors, before anyone had
        # said which of them are core. The answer-leak lint compares the
        # question with the FIRST CORE claim, so it is read again with the
        # roles the second call assigned (2 of the first 667 live replacements
        # leaked their core claim this way).
        core = [c for c in kept_claims(out) if c.get("role", "core") == "core"]
        problems = revision_lints(out["question"], core, out.get("holder"),
                                  out.get("q_type"), out.get("question_revised_from", ""))
        if problems:
            out["retired"], out["retired_why"] = True, "script_gate"
            out["script_gate"]["reason"] = "not_answerable"
            out["script_gate"]["revision"]["lints"] = problems
    out["salvaged"] = not out["retired"]
    out["script_gate"]["salvaged"] = not out["retired"]
    out["script_gate"]["salvage_from"] = out.pop("salvage_from")
    return out


def _salvage(new: dict, gate: dict, draft: Optional[dict], args
             ) -> Tuple[dict, dict]:
    """The second wave for one record. Returns the salvaged (record, gate), or
    the originals with ``script_gate.salvage`` saying why not: a candidacy
    reason, ``pending`` (collected or awaiting the batch), or ``failed:<reason>``
    from the second call."""
    from lfvqa.dataset.qa import batch as batch_mod

    allow_retype = getattr(args, "allow_retype", False)
    cand, why = salvage_record(new, gate, allow_retype)
    if cand is None:
        new["script_gate"]["salvage"] = why
        return new, gate
    try:
        gate2 = gate_question(cand, draft, args.model, args.effort,
                              live=getattr(args, "live", False),
                              context=getattr(args, "context", None) or DEFAULT_CONTEXT)
    except Exception as exc:
        if not batch_mod.is_pending(exc):
            raise
        new["script_gate"]["salvage"] = "pending"
        return new, gate
    out = apply_salvage(cand, gate2, getattr(args, "policy", None) or DEFAULT_POLICY,
                        allow_retype)
    gate = {**gate, "salvage": gate2}
    if out["retired"]:
        new["script_gate"]["salvage"] = f"failed:{out['script_gate']['reason']}"
        return new, gate
    return out, gate


# --------------------------------------------------------------------------- #
# Selection and I/O
# --------------------------------------------------------------------------- #

def load_claims(path: Path) -> List[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found")
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def load_drafts(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            out[d.get("example_id", "")] = d
    return out


def stratified(rows: List[dict], n: int, seed: int) -> List[dict]:
    """``n`` rows spread evenly over q_types, shuffled within type by seed."""
    rng = random.Random(seed)
    buckets: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        buckets[r["q_type"]].append(r)
    for b in buckets.values():
        rng.shuffle(b)
    out: List[dict] = []
    while len(out) < n and any(buckets.values()):
        for q in sorted(buckets):
            if buckets[q] and len(out) < n:
                out.append(buckets[q].pop())
    return out


def select(rows: List[dict], args) -> List[dict]:
    live = [r for r in rows if not r.get("retired")]
    if getattr(args, "film", None):
        live = [r for r in live if r["film_id"] in set(args.film)]
    if getattr(args, "q_type", None):
        live = [r for r in live if r["q_type"] in set(args.q_type)]
    if getattr(args, "ids", None):
        wanted = {l.strip() for l in Path(args.ids).read_text().splitlines() if l.strip()}
        picked = [r for r in live if r["example_id"] in wanted]
        missing = wanted - {r["example_id"] for r in picked}
        if missing:
            print(f"  !! {len(missing)} id(s) not live in the claims file: "
                  f"{sorted(missing)[:5]}")
        return picked
    if getattr(args, "sample", None):
        return stratified(live, args.sample, getattr(args, "seed", 20260902))
    return live


def run(rows: List[dict], drafts: Dict[str, dict], args, out_dir: Optional[Path]
        ) -> Tuple[List[dict], List[dict], List[str]]:
    """Gate ``rows``. Returns (gate records, gated claims records, pending ids).

    Under ``lfvqa qa.batch create`` the collector twin is active and every miss is
    recorded for submission; otherwise a miss is reported as pending and nothing
    is called unless ``args.live``.
    """
    from lfvqa.dataset.qa import batch as batch_mod

    gates, gated, pending = [], [], []
    for i, rec in enumerate(rows, 1):
        draft = drafts.get(rec["example_id"])
        try:
            gate = gate_question(rec, draft, args.model, args.effort,
                                 live=getattr(args, "live", False),
                                 context=getattr(args, "context", None) or DEFAULT_CONTEXT)
            new = apply_gate(rec, gate,
                             policy=getattr(args, "policy", None) or DEFAULT_POLICY,
                             allow_retype=getattr(args, "allow_retype", False))
            if (getattr(args, "salvage", False) and new["retired"]
                    and new["script_gate"].get("reason") == "no_core"):
                new, gate = _salvage(new, gate, draft, args)
                if new["script_gate"].get("salvage") == "pending":
                    # The first wave is written as it stands; the id counts as
                    # pending so --promote waits for the salvage batch.
                    pending.append(rec["example_id"])
            if (not new["retired"] and new.get("prose_stale")
                    and getattr(args, "repair_prose", False)):
                new["gold_answer_s2"] = new.get("gold_answer_s2") or new["gold_answer"]
                new["gold_answer"] = _repair(new, args)
                new["prose_repaired"] = True
                new["s2b_fingerprint"] = S2B_FINGERPRINT
                new["prose_stale"] = False
            # The gold gate runs on every live record that has no certified
            # gold: the ones this gate changed (apply_gate cleared the old
            # verdicts) AND the ones no S3b ever reached — the wave-6 claims
            # came out of S2 with no gold gate at all.
            if (not new["retired"] and not new.get("gold_verdicts")
                    and getattr(args, "selftest", False)):
                new.update(_selftest(new, args))
                if new.get("build_error"):
                    new["retired"], new["retired_why"] = True, "gold_gate"
        except Exception as exc:
            if not batch_mod.is_pending(exc):
                raise
            pending.append(rec["example_id"])
            continue
        gates.append(gate)
        gated.append(new)
        if out_dir and i % 100 == 0:
            print(f"  {i}/{len(rows)} judged, {len(pending)} pending", flush=True)
    return gates, gated, pending


def _repair(rec: dict, args) -> str:
    return _via(lambda: repair_prose(rec, args.model, args.effort), args)


def _selftest(rec: dict, args) -> dict:
    return _via(lambda: selftest_gold(rec, effort=args.effort), args)


def _via(fn, args):
    """Run a claims.py call under the same spend discipline as this module:
    cache hit or collector; live only with --live."""
    from lfvqa.dataset.qa import batch as batch_mod
    if getattr(args, "live", False) or batch_mod.is_collecting():
        return fn()
    with batch_mod._collector(nested=True):
        try:
            return fn()
        except Exception as exc:
            if batch_mod.is_pending(exc):
                raise Pending(str(exc))
            raise


def dry_run(rows: List[dict], drafts: Dict[str, dict], out_dir: Path,
            context: str = DEFAULT_CONTEXT) -> dict:
    """Render every prompt to disk and size it. Spends nothing, needs no key."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chars = Counter()
    counts = Counter()
    scenes = Counter()
    ctx = Counter()
    for rec in rows:
        user, digest, shown = build_prompt(rec, drafts.get(rec["example_id"]), context)
        (out_dir / f"{rec['example_id'].replace(' ', '_')}.txt").write_text(
            f"# key digest {digest}\n# scenes {shown}\n\n{user}")
        chars[rec["q_type"]] += len(user) + len(P4S_SYSTEM)
        counts[rec["q_type"]] += 1
        scenes[rec["q_type"]] += len(shown)
        ctx[rec["q_type"]] += user.count("\n*s_") + user.count("\n s_")
    total_chars = sum(chars.values())
    print(f"dry run: {len(rows)} prompt(s) written to {out_dir}")
    print("  type   n   full scenes   context scenes   avg chars   ~tokens (chars/4)")
    for t in sorted(counts):
        print(f"  {t:<4} {counts[t]:>4}   {scenes[t] / counts[t]:>11.1f}   "
              f"{ctx[t] / counts[t]:>14.1f}   {chars[t] / counts[t]:>9.0f}   "
              f"{chars[t] / counts[t] / 4:>8.0f}")
    print(f"  total ~{total_chars / 4 / 1e6:.2f}M input tokens for {len(rows)} "
          f"call(s) (+ ~{len(rows) * 300 / 1e6:.2f}M output)")
    return {"n": len(rows), "chars": total_chars,
            "tokens_est": int(total_chars / 4)}


def report(gates: List[dict], gated: List[dict], pending: List[str],
           rows: List[dict]) -> dict:
    by_type: Dict[str, Counter] = defaultdict(Counter)
    salvage: Counter = Counter()
    for g, r in zip(gates, gated):
        c = by_type[r["q_type"]]
        sg = r["script_gate"]
        c["questions"] += 1
        for k in ("judged", "supported", "unsupported", "contradicted", "rewritten"):
            c[k] += sg[k]
        c["changed"] += sg["changed"]
        c["retired"] += bool(sg["reason"])
        rv = sg.get("revision") or {}
        c["q_revised"] += bool(rv.get("revised"))
        c["not_answerable"] += (sg.get("reason") == "not_answerable")
        c["q_salvaged"] += bool(sg.get("salvaged"))
        if sg.get("salvage"):
            salvage[sg["salvage"].split(":")[0]] += 1
    print("\n  type  q   claims  supported  unsupp  contra  rewrit  q_changed  q_retired  q_revised  not_answ")
    tot = Counter()
    for t in sorted(by_type):
        c = by_type[t]
        tot.update(c)
        print(f"  {t:<4} {c['questions']:>3}  {c['judged']:>6}  {c['supported']:>9}  "
              f"{c['unsupported']:>6}  {c['contradicted']:>6}  {c['rewritten']:>6}  "
              f"{c['changed']:>9}  {c['retired']:>9}  {c['q_revised']:>9}  {c['not_answerable']:>8}")
    if tot:
        print(f"  ALL  {tot['questions']:>3}  {tot['judged']:>6}  {tot['supported']:>9}  "
              f"{tot['unsupported']:>6}  {tot['contradicted']:>6}  {tot['rewritten']:>6}  "
              f"{tot['changed']:>9}  {tot['retired']:>9}  {tot['q_revised']:>9}  {tot['not_answerable']:>8}")
    if tot.get("q_salvaged") or salvage:
        print(f"\n  salvage: {tot['q_salvaged']} question(s) recovered; not: "
              + ", ".join(f"{k} {n}" for k, n in salvage.most_common()))
    if pending:
        print(f"\n  {len(pending)} of {len(rows)} PENDING (not cached; nothing was "
              f"called). Submit with: lfvqa qa.batch create --stage scriptgate ...")
    return {"by_type": {t: dict(c) for t, c in by_type.items()},
            "total": dict(tot), "pending": len(pending),
            "salvage": dict(salvage)}


def write_outputs(all_rows: List[dict], gates: List[dict], gated: List[dict],
                  pending: List[str], out_dir: Path, summary: dict) -> Path:
    """gate.jsonl (verdicts), claims.jsonl (drop-in replacement: gated records
    replace their originals, everything else passes through), report.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gates))
    replaced = {r["example_id"]: r for r in gated}
    merged = [replaced.get(r["example_id"], r) for r in all_rows]
    path = out_dir / "claims.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in merged))
    (out_dir / "report.json").write_text(json.dumps(
        {**summary, "p4s_fingerprint": P4S_FINGERPRINT, "pending_ids": pending,
         "gated": len(gated), "written": time.strftime("%Y-%m-%d %H:%M")}, indent=1))
    return path


def promote(gated_path: Path, target: Path) -> None:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = target.with_name(f"{target.name}.bak-{stamp}")
    shutil.copy2(target, backup)
    shutil.copy2(gated_path, target)
    print(f"promoted {gated_path} -> {target}  (backup: {backup.name})")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--all", action="store_true", help="every live question")
    p.add_argument("--sample", type=int, default=None,
                   help="stratified by q_type, seeded")
    p.add_argument("--seed", type=int, default=20260902)
    p.add_argument("--ids", type=Path, default=None,
                   help="file of example_ids, one per line (the audit set)")
    p.add_argument("--film", action="append", default=None)
    p.add_argument("--q-type", action="append", default=None)
    p.add_argument("--claims", type=Path, default=paths.CLAIMS_DIR / "claims.jsonl")
    p.add_argument("--drafts", type=Path, default=paths.DRAFTS_DIR / "curated.jsonl",
                   help="the curated drafts whose outlines cite the scenes")
    p.add_argument("--out", type=Path, default=SCRIPTGATE_DIR)
    p.add_argument("--model", default=DEFAULT_VERIFIER)
    p.add_argument("--effort", default="medium")
    p.add_argument("--from-drafts", action="store_true",
                   help="outline mode: take curated DRAFTS (--drafts) instead of a "
                        "claims file; one call writes the gold, the claim set with "
                        "roles, and the verdicts (replaces S2 + P4 + the gate)")
    p.add_argument("--policy", choices=POLICIES, default=DEFAULT_POLICY,
                   help="retirement rule (plan §5/§9/§11): strict = any core "
                        "contradicted; guarded = contradicted cores >= surviving "
                        "(default); lenient = only when no core survives")
    p.add_argument("--allow-retype", action="store_true",
                   help="accept a revised question of a different type (records "
                        "q_type_original) instead of retiring on the type change")
    p.add_argument("--salvage", action="store_true",
                   help="second wave on no-core retirements that keep >=2 supported "
                        "claims and a replacement question: the survivors are re-gated "
                        "as the outline for the replacement (cached or pending)")
    p.add_argument("--context", choices=CONTEXT_MODES, default=DEFAULT_CONTEXT,
                   help="STORY CONTEXT span: the whole film (default) or the "
                        "±15/5 window; must match between batch create and replay")
    p.add_argument("--dry-run", action="store_true",
                   help="render prompts + count tokens; no key, no calls")
    p.add_argument("--repair-prose", action="store_true",
                   help="S2b on changed records (cached or pending, like the gate)")
    p.add_argument("--selftest", action="store_true",
                   help="S3b gold gate on every live record without a certified "
                        "gold: the ones this gate changed, and the ones S3b never "
                        "reached (cached or pending)")
    p.add_argument("--live", action="store_true",
                   help="allow SYNC OpenAI calls on cache misses. Off by default: "
                        "the paid path is lfvqa qa.batch create --stage scriptgate")
    p.add_argument("--promote", action="store_true",
                   help="copy the gated claims.jsonl over --claims (with backup); "
                        "refused while anything is pending")
    p.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS)
    args = p.parse_args(argv)

    if not (args.all or args.sample or args.ids or args.film or args.q_type):
        p.error("pass --all, --sample N, --ids FILE, --film F or --q-type T")

    drafts = load_drafts(args.drafts)
    if args.from_drafts:
        # Outline mode: the drafts ARE the input; the gate writes gold + claims.
        all_rows = drafts_as_claims(drafts.values())
    else:
        all_rows = load_claims(args.claims)
    rows = select(all_rows, args)
    print(f"scriptgate: {len(rows)} live question(s) selected "
          f"(P4s {P4S_FINGERPRINT}, verifier {args.model})")
    if len(rows) > args.max_calls:
        raise SystemExit(f"{len(rows)} > --max-calls {args.max_calls}. Raise it deliberately.")

    if args.dry_run:
        dry_run(rows, drafts, args.out / "dry-run", args.context)
        return 0

    gates, gated, pending = run(rows, drafts, args, args.out)
    summary = report(gates, gated, pending, rows)
    path = write_outputs(all_rows, gates, gated, pending, args.out, summary)
    print(f"\nwrote {len(gated)} gated record(s) -> {path}")
    if args.promote:
        if pending:
            raise SystemExit("refusing --promote: pending calls remain")
        promote(path, args.claims)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
