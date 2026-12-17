"""S1 — draft a question from a context pack (QA_DATAGEN_DESIGN §4, prompt P1).

    python -m lfvqa.dataset.qa.draft --sample 3                 # draft 3 packs, print them
    python -m lfvqa.dataset.qa.draft --q-type Q4 --sample 2 -k 3

**This costs money and it is capped on purpose.** Drafting every pack would be
19,249 x K calls; Phase 3 only needs >=1000 examples, so the full corpus is never the
right run. ``--sample`` is required and ``--max-calls`` (default 30) is a hard stop:
the tool refuses rather than silently spending. Responses are cached by
``lfvqa.common.cache``, so re-running the same sample is free.

The asymmetry S1 exists to bridge: it sees the structured belief annotations, the
test-taker sees ONLY the film. Its job is to turn a record into a question a viewer
could answer without ever having read the annotations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel


from lfvqa import paths
from lfvqa.dataset.qa import lints
from lfvqa.dataset.qa.context import ContextPack, packs_for
from lfvqa.dataset.qa.exemplars import EXEMPLAR_FILM, exemplars_for
from lfvqa.dataset.qa.pack import Q_TYPES, eligible_films, render
from lfvqa.dataset.qa.records import load_film
from lfvqa.dataset.qa.packgate import has_tension
from lfvqa.dataset.qa.select import cap_cells, q7_polarity, score, select, tension
from lfvqa.dataset.qa.timeline import load_timeline

#: The design's privileged-teacher model (QA_DATAGEN_DESIGN §4). Drafting is where
#: question quality is decided, so it is not the place to economise. Set to
#: gpt-5.6-sol 2026-08-17 — the model the qagen A/B (E1) already selected as the
#: teacher, so the drafter and the teacher are now the same model.
#:
#: Every S1 call goes through the Batch API (``lfvqa qa.batch``): 50% off, and
#: nothing in drafting is latency-sensitive.
DEFAULT_MODEL = "gpt-5.6-sol"
DEFAULT_K = 1
#: Hard stop. Nothing here should ever quietly become a 50k-call run.
DEFAULT_MAX_CALLS = 30
DRAFT_DIR = paths.DRAFTS_DIR


class OutlineClaim(BaseModel):
    claim: str
    source_path: str


class DraftQA(BaseModel):
    """P1's return shape. Every field is required — OpenAI strict mode ignores
    defaults, so the model must always emit them (empty string/list as sentinel)."""
    #: "usable" or "thin". A drafter that must always produce a question will
    #: produce one from a pack that cannot carry it; this is the refusal path.
    verdict: str
    #: Why the pack was refused. "" when usable.
    thin_reason: str
    question: str
    answer_outline: List[OutlineClaim]
    scene_anchors: List[str]
    names_used: List[str]
    #: The specific wrong answer a careful viewer might give — a sentence someone
    #: would actually write, not "a viewer might be confused". Required, because a
    #: pack with no plausible wrong answer is a pack with no question in it.
    distractor: str


#: Claims an outline may carry. The shipped corpus has a median of 3 that S3 turns
#: into a median of 10 rubric items, and the gold answer then scores 0.47 against
#: its own rubric. A long outline is where an unsatisfiable rubric comes from.
OUTLINE_MIN, OUTLINE_MAX = 2, 4

P1_SYSTEM = """\
You write questions for a film-QA dataset. You see structured belief annotations; \
the test-taker sees ONLY the film. Your question is good if a viewer who watched \
carefully answers it and a viewer who watched carelessly gets it wrong. It is bad \
if it can be answered from the question itself, from the question's shape, or from \
genre convention.

READING THE PACK. Four parts, and the third is the one to read first.
- `basis` — the belief records the question is built from. `claim` is what is \
believed; `source` is how it was acquired; `basis` lists the canonical events it \
rests on.
- `scenes` — pass-1 canonical events with `participants` and `witnesses`. This is \
the ground truth for who could possibly have known something. If your question \
implies someone knew a thing, they must be in one of these lists.
- `basis[].target_state` — WHAT THE OTHER PERSON ACTUALLY BELIEVES, from a separate \
extraction pass, at this same scene. A record says "X believes Y believes P"; \
`target_state` says what Y believes in their own right. **Compare them.** Where X's \
model of Y diverges from Y's own state — especially where `target_state` carries \
`false_beliefs_held` — that gap is the question. Where they agree, X is simply \
right about Y and there is usually nothing to ask.
- `name_budget` / `named_later` / `forbidden_names` / `notes` — see NAMING below.

REFUSE A THIN PACK. Before writing, ask: is there a specific wrong answer a careful \
person might give here? If not — the belief is uncontested, X's model of Y matches \
Y exactly, the belief rests on a single unremarkable action, or the holder is \
someone the film never picks out — set verdict="thin", say why in thin_reason, \
leave question empty, and stop. A refused pack costs one call. A thin question costs \
a rubric, a grading pass, and a benchmark number that means nothing.

THE ANCHOR — point at ONE moment, do not narrate it.
- At most 12 words before your first question word, or 18 if you need a \
disambiguator (below).
- Name a PLACE, an OCCASION or an OBJECT ("in the utility hallway", "on the \
publishers' conference call", "at the beach overlook"). Never report what anyone \
does, decides, learns, reveals, wins, accepts or refuses there.
- Anchor diegetically: never a scene number, event id, or annotation vocabulary.
- The test-taker's job includes FINDING the moment. A synopsis does that job for \
them, and smuggles the answer's setup in as premise.
- **CHECK `anchor_location_rivals` FIRST.** It counts other scenes in this film at \
the same location with this holder present. You cannot work this out yourself — you \
see three scenes of about a hundred and twenty. If it is 0, the place alone is \
enough. If it is 1 or more, naming the place is NOT enough and your question has \
several possible answers: add ONE distinguishing detail that is not an outcome — a \
time ("months after the injury"), another person present ("with Art"), or an object \
("over the fixed poker table"). Those locate the moment without saying what anyone \
believes, which is the whole point. Never disambiguate with what happens there.
- The location string can also disagree with what the film shows (an annotation \
labelled a scene "CORNER SUITE 2" whose own summary opens "Charlie enters Sterling's \
office"). Prefer what the SUMMARY shows a viewer over the location label.

TOPIC, NEVER VALUE. Name what the belief is ABOUT. Never state what it says, whether \
it is true, or that it is contested.
- Yes: "what does Bosco make of Monk's attitude to the new title"
- No: "...and what does Monk's reaction show is actually true" — announces the gap, \
which IS the question.
- No: "when does Monk first realize Cliff will not contribute" — the content of the \
realization is the answer; only its timing is left.
- No: "who is still reading it as just a routine drill" — hands over the mistake.
- Test yourself: strike every word of your question that the gold answer also needs. \
If the gold is now mostly written, rewrite the question.

ONE OPEN INTERROGATIVE. A question word already forbids a yes/no answer; you do not \
need to defend against it.
- No "A, or B?" alternatives. They are coin flips with a prior: 57% of this \
dataset's source-attribution answers read "inferred from behaviour", so a model that \
always guesses that scores without watching anything.
- No ", and what supports that reading?" or "...and what gives it away?" tails. \
Every answer must cite its on-screen basis — that is a standing requirement of the \
answer, not something to announce in each question.

VARY THE FRAME. If every question of a type opens the same way, the type is the \
answer key. Take the exemplars' level of specificity, not their sentence shape.

NAMING. Freely use name_budget. You may use named_later — the viewer watches the \
whole film — unless the name is itself the reveal. NEVER use forbidden_names: the \
film never says them aloud, so no viewer could connect one to a person. The scene \
text names people the film does not; that is the annotation talking. Follow the \
lists, not the prose.

ANSWER OUTLINE: {OUTLINE_MIN} to {OUTLINE_MAX} claims, no more. Each is one assertion \
about who believes what, written as a viewer would see it, never as the annotation \
says it. Do not write "the belief annotation marks X"; write what happens, and put \
every annotation reference (event ids, scene ids, basis fields) in source_path.

DISTRACTOR: required and concrete. Write the specific wrong answer you expect — the \
inversion, the wrong holder, the surface event mistaken for the belief. Not "a viewer \
might be confused"; a sentence someone would actually write.

Return ONLY the JSON object.""".replace(
    "{OUTLINE_MIN}", str(OUTLINE_MIN)).replace("{OUTLINE_MAX}", str(OUTLINE_MAX))

#: Fingerprint of the drafting rules. Folded into every cache key so editing P1
#: invalidates its own cached drafts instead of replaying answers written under the
#: old rules — a hash rather than a hand-bumped version because the one time you
#: forget to bump is the time you are checking whether the edit worked.
P1_FINGERPRINT = hashlib.sha1(P1_SYSTEM.encode()).hexdigest()[:8]

#: What reasoning each type must require — NOT how to phrase it.
#:
#: The v1 specs dictated question shape, and dictated the two shapes P1-v2 bans:
#: Q4 was "told, or inferred from behaviour?" (the disjunctive template, verbatim),
#: Q3 was "...and what is actually true?" (announces the false belief), and Q2/Q5/Q7
#: carried the "and what gives it away?" tail. A type spec is injected into every
#: user prompt and is more specific than the system rules, so it wins the
#: disagreement — which is how a system prompt banning a shape and a corpus full of
#: that shape coexisted. Each spec now names the epistemic structure and stops.
Q_TYPE_SPEC = {
    "Q1": "Cohort knowledge split — at one moment several people are in different "
          "epistemic states. What does each take to be the case?",
    "Q2": "Realization moment — X's understanding changes at a locatable point in "
          "the film. The answer must say when; the question must not say what.",
    "Q3": "In-scene false belief at a threshold — right before an act, X holds a "
          "belief the film has shown to be wrong. Ask what X takes to be the case. "
          "Do NOT signal that X is mistaken; noticing the gap is the task.",
    "Q4": "Source attribution — a fact reaches people by different routes "
          "(c_told_d, observed_d_behavior, shared_witnessing, d_absence), and one "
          "scene often carries more than one route. Ask how someone comes to know "
          "it, open. Never offer the routes as alternatives to pick between.",
    "Q5": "First-order ToM — X holds a model of what Y believes. Ask what X takes "
          "Y to believe.",
    "Q6": "Higher-order ToM — X holds a model of what Y believes about Z.",
    "Q7": "Deception detection — X is told things; believed_by_c marks which X "
          "accepts and which X rejects, and BOTH happen across this dataset. Ask "
          "what X makes of the claim. Never phrase it as if either outcome were a "
          "given, and do not ask the film to adjudicate the claim's truth in the "
          "question — the answer settles that.",
    "Q8": "Temporal ordering of learning — X's discoveries, in order.",
    "N1": "Epistemic-arc summary — what X comes to know across the film, in order.",
    "N2": "Relationship/trust evolution — how X's model of Y changes across the film.",
    "N3": "Causal chain — what chain of events leads X to believe Z.",
}

#: Injected once per prompt, after the type spec. This is where the requirements
#: that used to be bolted onto each question ("and what supports that reading?")
#: now live: binding on every answer, announced in none of them.
ANSWER_CONTRACT = """\
ANSWER CONTRACT (applies to every question of every type — do not restate it in \
the question text):
- Every claim in answer_outline names the on-screen basis it rests on, in \
source_path.
- Where a type turns on HOW something was learned (told / observed / witnessed \
together / inferred from an absence), the answer says which. The question does not.
- Where a type turns on WHEN, the answer locates the moment. The question does not.
- Where the holder is wrong, the answer says so. The question does not."""


_client_ready = False


def _ensure_client() -> None:
    """Initialize the shared OpenAI client once, from OPENAI_API_KEY / repo-root .env."""
    global _client_ready
    if _client_ready:
        return
    import os

    from dotenv import load_dotenv

    from lfvqa.common.openai.llm import init_client

    load_dotenv(paths.REPO_ROOT / ".env")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY is not set (put it in the repo-root .env)")
    init_client(key)
    _client_ready = True


def build_user_prompt(pack: ContextPack) -> str:
    spec = Q_TYPE_SPEC.get(pack.q_type, pack.q_type)
    # Never show a film its own answers: the whole exemplar bank is bugonia, so a
    # bugonia pack would be drafted while looking at worked golds for the same film.
    shots = [] if pack.film_id == EXEMPLAR_FILM else exemplars_for(pack.q_type, 2)
    blocks = [f"QUESTION_TYPE: {pack.q_type} — {spec}", ANSWER_CONTRACT]
    if shots:
        blocks.append("EXEMPLARS (a different film; imitate the shape, not the content):\n\n"
                      + "\n\n".join(shots))
    blocks.append("CONTEXT PACK:\n" + json.dumps(pack.to_json(), indent=1))
    return "\n\n".join(blocks)


def draft(pack: ContextPack, k: int = DEFAULT_K, model: str = DEFAULT_MODEL,
          effort: str = "medium") -> List[DraftQA]:
    """K independent drafts for one pack. Cached per (pack, k-index).

    The design asks for temp~0.9 for cheap diversity; the /v1/responses reasoning
    models take no temperature, so diversity comes from independent samples instead —
    each draft gets its own cache key so it is a real second sample rather than a
    replay of the first.
    """
    _ensure_client()
    from lfvqa.common.cache import set_active_model
    from lfvqa.common.openai.llm import run_pass

    # Two ways a cached reply can silently be the wrong reply, both real:
    #   * model — lfvqa.common.cache is model-AGNOSTIC unless told otherwise, so swapping
    #     gpt-5.4-mini for gpt-5.5 would replay the mini answer under the new name.
    #   * prompt — the key names the pack, not P1, so editing the rules would replay
    #     answers drafted under the old rules and show a "fix" that never ran.
    # Namespace by model, and fingerprint the prompt so an edit invalidates itself.
    set_active_model(model)
    user = build_user_prompt(pack)
    out: List[DraftQA] = []
    for i in range(k):
        key = (f"[qagen-s1]:[{P1_FINGERPRINT}]:[{pack.film_id}]:[{pack.q_type}]:"
               f"[{pack.holder}]:[{pack.anchor['scene_id']}]:[draft{i}]")
        # run_pass folds a non-default effort into the key itself, so effort
        # variants of the same draft never replay each other.
        out.append(run_pass(P1_SYSTEM, user, DraftQA, cache_key=key, model=model,
                            effort=effort))
    return out


#: Auxiliaries that open an English polar (yes/no) question.
def polar_lints(question: str) -> List[str]:
    """Deterministic check for questions a bare yes/no could answer.

    The original mechanical check, and for a long time the only one — which is how
    86% of the shipped corpus came to break rules P1 states in prose. It now lives
    in :func:`lfvqa.dataset.qa.lints.polar_tail` beside the six that were missing;
    this delegates so callers and tests that name it keep working.
    """
    return lints.polar_tail(question)


#: Strings a strict-mode model pads list slots with when it has nothing to say.
#: All three forms were found in the wild: the 13-draft pilot had blank claims;
#: the 770-draft production run added field-name strings (a literal
#: "placeholder", a literal "source_path" — which S2 would render into a gold
#: answer) and two outlines whose claims were duplicated verbatim, one N1
#: presenting its four beats twice as an eight-beat arc.
_OUTLINE_FILLER = re.compile(r"^(placeholder|source_path|claim|n/?a|todo|tbd)$",
                             re.IGNORECASE)


def real_claims(draft_qa: "DraftQA") -> List[OutlineClaim]:
    """The outline with padding stripped: blanks, filler strings, verbatim repeats.

    OpenAI strict mode ignores defaults, so every field is always emitted and the
    model pads list fields to a comfortable length. Dropping these discards
    padding, never content — a repeated claim adds no information, a filler
    string carries none — and it does not repair a bad question. The 2-4 outline
    contract (`outline_size`) is checked against what survives, the honest count.
    """
    out: List[OutlineClaim] = []
    seen = set()
    for c in draft_qa.answer_outline:
        text = (c.claim or "").strip()
        if not text or _OUTLINE_FILLER.fullmatch(text):
            continue
        key = " ".join(text.lower().split())
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def draft_lints(pack: ContextPack, draft_qa: "DraftQA") -> List[str]:
    """Every P1-v2 shape rule this draft breaks, plus the outline-size contract.

    Returns ``[]`` for a refusal (``verdict="thin"``): there is no question to lint,
    and reporting a missing question as seven violations would bury the one fact
    that matters, which is that the drafter declined.
    """
    if (draft_qa.verdict or "").strip().lower() == "thin":
        return []
    claims = real_claims(draft_qa)
    first = claims[0].claim if claims else None
    out = lints.lint(draft_qa.question, first_claim=first, holder=pack.holder,
                     q_type=pack.q_type, forbidden_names=pack.forbidden_names,
                     location_rivals=pack.anchor_location_rivals)
    if not OUTLINE_MIN <= len(claims) <= OUTLINE_MAX:
        out.append("outline_size")
    if not (draft_qa.distractor or "").strip():
        out.append("no_distractor")
    return out


def to_record(pack: ContextPack, draft_qa: DraftQA, index: int, model: str,
              effort: str = "medium") -> dict:
    """One inspectable example: the draft plus the provenance to judge it by.

    The naming lists travel with the draft on purpose — a question can only be called
    a leak against the lists that were in force when it was written, and the model and
    prompt fingerprint say which rules produced it.
    """
    from lfvqa.dataset.qa.ids import derive
    rec = {
        "film_id": pack.film_id, "q_type": pack.q_type, "holder": pack.holder,
        "anchor": pack.anchor, "draft_index": index,
        "verdict": draft_qa.verdict,
        "thin_reason": draft_qa.thin_reason,
        "question": draft_qa.question,
        "answer_outline": [c.model_dump() for c in real_claims(draft_qa)],
        # Observability for the padding strip: 12 of the 770 production drafts
        # carried filler or repeats, and a silent drop would hide a prompt
        # regression that made the model pad more.
        "outline_padding_dropped": (len(draft_qa.answer_outline)
                                    - len(real_claims(draft_qa))),
        "scene_anchors": draft_qa.scene_anchors,
        "names_used": draft_qa.names_used,
        "distractor": draft_qa.distractor,
        # What the question was allowed to say, so a reviewer can check it themselves.
        "name_budget": pack.name_budget,
        "named_later": pack.named_later,
        "forbidden_names": pack.forbidden_names,
        "pack_notes": pack.notes,
        # Every P1-v2 shape rule the draft breaks, recorded so S6 can gate without
        # re-deriving it and a reviewer can grep. A prompt rule is a request; this
        # is the check.
        "lints": draft_lints(pack, draft_qa),
        "model": model, "effort": effort, "p1_fingerprint": P1_FINGERPRINT,
    }
    return {"example_id": derive(rec), **rec}


def _show(pack: ContextPack, drafts: List[DraftQA]) -> None:
    print(render(pack))
    for i, d in enumerate(drafts):
        print(f"\n  ── draft {i + 1} ──")
        if (d.verdict or "").strip().lower() == "thin":
            print(f"  REFUSED (thin): {d.thin_reason}")
            continue
        print(f"  Q: {d.question}")
        print("  answer_outline:")
        for claim in real_claims(d):
            print(f"    • {claim.claim}")
            print(f"      ↳ {claim.source_path}")
        print(f"  scene_anchors: {d.scene_anchors}")
        print(f"  names_used:    {d.names_used}")
        if d.distractor:
            print(f"  distractor:    {d.distractor}")
        # The check S5 will do mechanically; surfaced now so a violation is obvious
        # while we are still eyeballing.
        bad = [n for n in d.names_used
               if any(n.lower() == f.lower() for f in pack.forbidden_names)]
        if bad:
            print(f"  ** LEAK: used a NEVER-named character: {bad}")
        broke = draft_lints(pack, d)
        if broke:
            print(f"  ** LINTS: {', '.join(broke)}")
    print("\n" + "=" * 78 + "\n")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sample", type=int, required=True,
                   help="how many packs to draft (REQUIRED — there is no 'all')")
    p.add_argument("-k", type=int, default=DEFAULT_K, help="drafts per pack")
    p.add_argument("--q-type", action="append", default=None)
    p.add_argument("--film", action="append", default=None)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="medium",
                   help="reasoning effort; non-default values get their own cache "
                        "namespace (run_pass folds them into the key)")
    p.add_argument("--pool-per-cell", type=int, default=0,
                   help="cap the candidates per (film, q_type) AFTER ranking. 0 = "
                        "no cap, the default: enumerating a film whole costs 0.2s, "
                        "and the old default of 40 was a prefix of the holder-major "
                        "enumeration rather than a sample — it made 10 of "
                        "challengers' 26 belief-holders unreachable while dropping "
                        "packs that scored the same as the ones it kept. Set it only "
                        "as a memory guard on a whole-corpus run")
    p.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS,
                   help="hard stop on API calls; refuses rather than overspending")
    p.add_argument("--out", type=Path, default=DRAFT_DIR,
                   help="where drafts are written (JSONL, one record per draft)")
    p.add_argument("--no-write", action="store_true", help="print only, persist nothing")
    p.add_argument("--dry-run", action="store_true",
                   help="show which packs WOULD be drafted and exit. Calls nothing, "
                        "so a prompt or selection change can be inspected before it "
                        "is paid for (--no-write still spends: it drafts, then "
                        "discards)")
    p.add_argument("--workers", type=int, default=8,
                   help="concurrent API calls; 1000 serial reasoning calls would "
                        "take hours")
    p.add_argument("--select", choices=("coverage", "scored", "random"),
                   default="coverage",
                   help="how the budget is spent: 'coverage' ranks each (film, "
                        "q_type) cell as 'scored' does and then spreads the draw "
                        "over scenes, holders and runtime; 'scored' ranks without "
                        "spreading (interestingness, dedup, Q7 polarity balance); "
                        "'random' is the original uniform draw, kept as the control")
    p.add_argument("--seed", type=int, default=20260715)
    args = p.parse_args(argv)

    calls = args.sample * args.k
    if calls > args.max_calls:
        raise SystemExit(f"{args.sample} packs x k={args.k} = {calls} calls > "
                         f"--max-calls {args.max_calls}. Raise it deliberately.")

    films = args.film or eligible_films()
    q_types = args.q_type or list(Q_TYPES)

    pool: List[ContextPack] = []
    for film_id in films:
        try:
            film, timeline = load_film(film_id), load_timeline(film_id)
        except Exception:
            continue
        if film is None:
            continue
        for q in q_types:
            pool.extend(packs_for(film, timeline, q))
    pool = cap_cells(pool, args.pool_per_cell)
    if not pool:
        print("no packs to draft from — run: python -m lfvqa.dataset.qa.pack")
        return 1

    chosen = select(pool, args.sample, args.seed, mode=args.select)
    films_hit = len({p.film_id for p in chosen})
    types_hit = len({p.q_type for p in chosen})
    mean_score = sum(score(p) for p in chosen) / len(chosen) if chosen else 0.0
    print(f"drafting {len(chosen)} pack(s) x k={args.k} = {len(chosen) * args.k} call(s) "
          f"to {args.model}\n  pool {len(pool)} packs -> {args.select} over {films_hit} "
          f"film(s) x {types_hit} type(s), mean score {mean_score:.2f}; "
          f"{args.workers} workers; cached calls are free")
    q7_mix: dict = {}
    for pack in chosen:
        pol = q7_polarity(pack)
        if pol:
            q7_mix[pol] = q7_mix.get(pol, 0) + 1
    if q7_mix:
        print(f"  Q7 polarity in draw: {q7_mix}")
    tense = sum(1 for p in chosen if has_tension(p))
    print(f"  carry epistemic tension: {tense}/{len(chosen)} "
          f"({tense / (len(chosen) or 1):.0%})")
    print()

    if args.dry_run:
        print(f"{'film':<38}{'type':<6}{'holder':<24}{'scene':<9}"
              f"{'score':>6}{'tension':>9}")
        for pack in chosen:
            print(f"{pack.film_id[:36]:<38}{pack.q_type:<6}{pack.holder[:22]:<24}"
                  f"{pack.anchor['scene_id']:<9}{score(pack):>6.2f}"
                  f"{tension(pack):>9.2f}")
        print(f"\n--dry-run: nothing was called and nothing was written.")
        return 0

    quiet = len(chosen) > 12          # a long run must not print every pack

    def one(pack: ContextPack):
        return pack, draft(pack, k=args.k, model=args.model, effort=args.effort)

    # Written as each call returns, not at the end. A run that dies at 900/1000 kept
    # its API spend either way (lfvqa.common.cache saves every response the moment it
    # lands), but batching the file write to the end threw away the *file* and forced
    # a full re-loop to rebuild it. Appending per record costs nothing and means a
    # kill -9 loses only the calls still in flight.
    path = args.out / "drafts.jsonl"
    existing = path.read_text().splitlines() if path.exists() else []
    seen = set()
    # draft_index continues from what the file already holds for the slot — a
    # re-drafted slot must not restart at 0, or two records share a derived id.
    next_index: dict = {}
    for line in existing:
        if not line.strip():
            continue
        rec = json.loads(line)
        seen.add(rec["question"])
        slot = (rec["film_id"], rec["q_type"], rec["holder"],
                rec["anchor"]["scene_id"])
        next_index[slot] = max(next_index.get(slot, 0),
                               rec.get("draft_index", 0) + 1)
    written = refused = linted = 0
    lint_counts: dict = Counter()
    fh = None
    if not args.no_write:
        args.out.mkdir(parents=True, exist_ok=True)
        fh = path.open("a")

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool_exec:
            futures = [pool_exec.submit(one, p) for p in chosen]
            done = 0
            for future in as_completed(futures):
                done += 1
                try:
                    pack, drafts = future.result()
                except Exception as exc:
                    print(f"  !! draft failed: {type(exc).__name__}: {str(exc)[:140]}",
                          flush=True)
                    continue
                if quiet:
                    if done % 10 == 0 or done == len(futures):
                        print(f"  {done}/{len(futures)} drafted, {written} written",
                              flush=True)
                else:
                    _show(pack, drafts)
                # Single-threaded here (as_completed runs in the main thread), so the
                # append needs no lock. flush() per record: the point is to survive a
                # crash, and an unflushed buffer is exactly what a crash eats.
                slot = (pack.film_id, pack.q_type, pack.holder,
                        pack.anchor["scene_id"])
                for draft_qa in drafts:
                    # A refusal is a result, not a question. Writing it would give
                    # every thin pack the same empty `question`, which the dedup
                    # below would then collapse into one — losing the count of how
                    # often the drafter declined, which is the number this path
                    # exists to produce.
                    if (draft_qa.verdict or "").strip().lower() == "thin":
                        refused += 1
                        continue
                    if fh is None or draft_qa.question in seen:
                        continue
                    record = to_record(pack, draft_qa, next_index.get(slot, 0),
                                       args.model, args.effort)
                    next_index[slot] = next_index.get(slot, 0) + 1
                    if record["lints"]:
                        linted += 1
                        lint_counts.update(record["lints"])
                    fh.write(json.dumps(record) + "\n")
                    fh.flush()
                    seen.add(record["question"])
                    written += 1
    finally:
        if fh is not None:
            fh.close()
            print(f"\nwrote {written} new draft(s) -> {path}  "
                  f"({len(existing) + written} total)")
        # Both numbers are the point of P1-v2 and neither is an error: a refusal
        # means the pack could not carry a question, and a lint means the draft
        # broke a shape rule and needs redrafting before it is used.
        print(f"refused as thin: {refused}")
        if linted:
            print(f"broke a shape rule: {linted}/{written}  "
                  + ", ".join(f"{k}={v}" for k, v in
                              sorted(lint_counts.items(), key=lambda kv: -kv[1])))
        else:
            print(f"broke a shape rule: 0/{written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
