"""Experiment B — many claims at once against the WHOLE FILM in summaries.

    lfvqa qa.summarygate --ids IDS.txt --dry-run                 # render, size, spend $0
    lfvqa qa.batch create --stage summarygate --ids IDS.txt --model gpt-5.6-terra
    lfvqa qa.batch download && lfvqa qa.batch process
    lfvqa qa.summarygate --ids IDS.txt                           # replay, write gated file
    lfvqa qa.summarygate --ids IDS.txt --compare-with data/qa/scriptgate/gate.jsonl

The sibling of :mod:`lfvqa.dataset.qa.scriptgate` with the opposite trade
(the summary-level variant of P4s). P4s shows the judge the RAW SCRIPT of a
few scenes for ONE question; this shows the judge the ENTIRE FILM as one
heading-plus-summary line per scene (8k–23k tokens for any live film) and asks
it to check a CHUNK of claims — every kept claim of many questions of that
film, tagged with its anchor scene and holder — in one call.

What that buys: whole-film context at a third of the tokens, and the class of
error a scene window cannot see — a belief called false that the film later
shows true, a person placed at an event who is elsewhere, a tell attributed to
the wrong scene or hearer, an order reversed. What it cannot do: summaries
record what HAPPENS, not what anyone thinks, so a belief claim is usually
"undeterminable" here. The default policy therefore drops a claim only when the
summaries CONTRADICT it (``--policy contradiction``); ``--policy strict`` also
drops the undeterminable, which is what makes the two oracles comparable.

Same spend discipline as scriptgate: cache hit, batch collection, or PENDING —
never a live call without ``--live``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from pydantic import BaseModel

from lfvqa import paths
from lfvqa.dataset.qa.claims import DEFAULT_VERIFIER, kept_claims
from lfvqa.dataset.qa import scriptgate as SG

SUMMARYGATE_DIR = paths.QA_DIR / "summarygate"
DEFAULT_MAX_CALLS = 1000
#: Claims per call. A question's claims are never split across chunks, so a
#: chunk may run over by one question.
DEFAULT_CHUNK = 50
POLICIES = ("contradiction", "strict")


class _SumVerdict(BaseModel):
    id: str
    label: str          # supported | contradicted | undeterminable
    why: str


class SumOut(BaseModel):
    verdicts: List[_SumVerdict]


SUM_SYSTEM = """\
You check claims from a film-QA dataset against a SCENE-BY-SCENE SUMMARY of the \
film's screenplay: one line per scene, in film order, with the scene id, the \
heading and a short neutral summary. Each claim names the scene it is anchored \
to and the character it is about. Judge ONLY from the summaries shown; film \
knowledge, plausibility and narrative sense are not evidence.

For each claim return one label:
- "supported" — a summary states the claim's content: the event happens, the \
person is there, the tell is made by that speaker to that hearer, the order is \
as claimed, or a belief's truth-value is as claimed.
- "contradicted" — a summary establishes the opposite: the event does not \
happen or happens differently, the person is elsewhere at that time (or on the \
other end of a phone call and so cannot see what happens in the room), the \
speaker or hearer is a different person, the order is reversed, a proposition \
the claim calls false is shown true (or true shown false), or the character \
visibly acts or speaks against a belief the claim attributes to them.
- "undeterminable" — the summaries neither state nor exclude it. This is the \
expected label for most beliefs, knowledge and inner states: summaries record \
what happens, not what anyone thinks.

Rules:
- A belief or knowledge claim is contradicted only by visible action or speech \
against it in a summary, never by inference about what the character "would" \
think.
- Summaries omit minor characters. A person missing from a summary is NOT \
thereby absent; contradict presence only when a summary places them elsewhere, \
or the scene is a call/intercut with them on the far end.
- Read the whole film before judging a claim about what is true or false in it; \
a later scene may settle it.
- When unsure, "undeterminable". Never guess.
Return ONLY the JSON object: one verdict per claim id, "why" one short sentence \
naming the scene id(s) you relied on."""

SUM_FINGERPRINT = hashlib.sha1(SUM_SYSTEM.encode()).hexdigest()[:8]


# --------------------------------------------------------------------------- #
# Evidence: the film in summaries
# --------------------------------------------------------------------------- #

def film_summary_lines(film_id: str) -> List[str]:
    """``s_044 | HEADING | summary`` for every scene with a summary, film order,
    OMITTED placeholders skipped."""
    script = SG.load_script(film_id)
    film = SG._film(film_id)
    out = []
    for scene in (film.scenes if film else []):
        sid = scene.get("scene_id", "")
        sc = script.get(sid)
        if sc is None or (sc.get("heading") or "").strip().upper() == "OMITTED":
            continue
        summary = " ".join((scene.get("summary") or "").split())
        if summary:
            out.append(f"{sid} | {sc.get('heading', '')} | {summary}")
    return out


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #

def chunks_for(rows: List[dict], chunk: int = DEFAULT_CHUNK
               ) -> List[Tuple[str, List[dict]]]:
    """``[(film_id, [claims records])]`` — per film, anchor order, at most
    ``chunk`` kept claims per chunk without splitting a question."""
    by_film: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        if kept_claims(r):
            by_film[r["film_id"]].append(r)
    out: List[Tuple[str, List[dict]]] = []
    for film_id in sorted(by_film):
        recs = sorted(by_film[film_id],
                      key=lambda r: ((r.get("anchor") or {}).get("scene_id", ""),
                                     r["example_id"]))
        cur: List[dict] = []
        n = 0
        for r in recs:
            k = len(kept_claims(r))
            if cur and n + k > chunk:
                out.append((film_id, cur))
                cur, n = [], 0
            cur.append(r)
            n += k
        if cur:
            out.append((film_id, cur))
    return out


def build_prompt(film_id: str, recs: List[dict]) -> Tuple[str, Dict[str, Tuple[str, str]], str]:
    """(user prompt, short-id -> (example_id, claim id), cache digest)."""
    lines = film_summary_lines(film_id)
    listing, mapping = [], {}
    k = 0
    for r in recs:
        anchor = (r.get("anchor") or {}).get("scene_id", "")
        holder = r.get("holder_label") or r.get("holder") or ""
        for c in kept_claims(r):
            k += 1
            sid = f"k{k}"
            mapping[sid] = (r["example_id"], c["id"])
            listing.append(f"[{sid}] (anchor {anchor}; about {holder}; {r['q_type']}) "
                           f"{c['claim']}")
    film_block = "\n".join(lines)
    claims_block = "\n".join(listing)
    user = (f"FILM: {film_id}\n\nSCENE SUMMARIES ({len(lines)} scenes, film order):\n"
            f"{film_block}\n\nCLAIMS ({len(listing)}):\n{claims_block}")
    digest = hashlib.sha1((film_block + claims_block).encode()).hexdigest()[:8]
    return user, mapping, digest


# --------------------------------------------------------------------------- #
# The call and its application
# --------------------------------------------------------------------------- #

def gate_chunk(film_id: str, recs: List[dict], model: str, effort: str,
               live: bool) -> Tuple[Dict[str, dict], int]:
    """example_id -> gate record (scriptgate shape, raw labels kept in
    ``raw``); plus the prompt size."""
    user, mapping, digest = build_prompt(film_id, recs)
    key = f"[qagen-claims-summarygate]:[{SUM_FINGERPRINT}]:[{film_id}]:[{digest}]"
    got = SG._call(SUM_SYSTEM, user, SumOut, key, model, effort, live)
    raw: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for v in got.verdicts:
        if v.id in mapping:
            eid, cid = mapping[v.id]
            raw[eid][cid] = {"label": v.label, "why": v.why}
    gates: Dict[str, dict] = {}
    for r in recs:
        verdicts = dict(raw.get(r["example_id"], {}))
        for c in kept_claims(r):
            verdicts.setdefault(c["id"], {"label": "undeterminable",
                                          "why": "no verdict returned"})
        gates[r["example_id"]] = {
            "example_id": r["example_id"], "film_id": film_id,
            "q_type": r["q_type"], "raw": verdicts, "oracle": "summaries",
            "verifier": model, "sum_fingerprint": SUM_FINGERPRINT,
            "chunk_key": key}
    return gates, len(user)


def as_scriptgate_verdicts(raw: Dict[str, dict], policy: str) -> Dict[str, dict]:
    """Map the three summary labels onto scriptgate's so ``apply_gate`` can
    be reused unchanged. ``contradiction``: only contradicted drops;
    ``strict``: undeterminable drops too."""
    out = {}
    for cid, v in raw.items():
        label = v["label"]
        if label == "contradicted":
            mapped = "contradicted"
        elif label == "supported":
            mapped = "supported"
        else:
            mapped = "unsupported" if policy == "strict" else "supported"
        out[cid] = {"label": mapped, "rewrite": "", "why": v.get("why", "")}
    return out


def run(rows: List[dict], args, out_dir: Optional[Path]
        ) -> Tuple[List[dict], List[dict], List[str]]:
    from lfvqa.dataset.qa import batch as batch_mod

    chunk = getattr(args, "chunk", DEFAULT_CHUNK) or DEFAULT_CHUNK
    policy = getattr(args, "policy", "contradiction") or "contradiction"
    gates, gated, pending = [], [], []
    for i, (film_id, recs) in enumerate(chunks_for(rows, chunk), 1):
        try:
            got, _ = gate_chunk(film_id, recs, args.model, args.effort,
                                getattr(args, "live", False))
        except Exception as exc:
            if not batch_mod.is_pending(exc):
                raise
            pending.extend(r["example_id"] for r in recs)
            continue
        for r in recs:
            g = got[r["example_id"]]
            g["verdicts"] = as_scriptgate_verdicts(g["raw"], policy)
            g["policy"] = policy
            g["scenes"] = []
            g["p4s_fingerprint"] = f"summaries:{SUM_FINGERPRINT}:{policy}"
            gates.append(g)
            gated.append(SG.apply_gate(r, g))
        if out_dir and i % 20 == 0:
            print(f"  {i} chunk(s) judged, {len(pending)} question(s) pending", flush=True)
    return gates, gated, pending


def dry_run(rows: List[dict], out_dir: Path, chunk: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_film = Counter()
    chars = 0
    calls = 0
    claims = 0
    for film_id, recs in chunks_for(rows, chunk):
        user, mapping, digest = build_prompt(film_id, recs)
        calls += 1
        claims += len(mapping)
        chars += len(user) + len(SUM_SYSTEM)
        per_film[film_id] += 1
        (out_dir / f"{film_id}-{calls:03d}.txt").write_text(
            f"# key digest {digest}\n# {len(mapping)} claims from {len(recs)} questions\n\n{user}")
    print(f"dry run: {calls} call(s) for {claims} claims over {len(per_film)} film(s), "
          f"chunk={chunk}; prompts in {out_dir}")
    print(f"  ~{chars / 4 / 1e6:.2f}M input tokens (chars/4), "
          f"~{claims * 40 / 1e6:.2f}M output")
    return {"calls": calls, "claims": claims, "chars": chars}


def raw_report(gates: List[dict]) -> None:
    by_type: Dict[str, Counter] = defaultdict(Counter)
    for g in gates:
        for v in g["raw"].values():
            by_type[g["q_type"]][v["label"]] += 1
    print("\n  raw summary-oracle labels per type")
    print("  type  supported  contradicted  undeterminable")
    tot = Counter()
    for t in sorted(by_type):
        c = by_type[t]
        tot.update(c)
        print(f"  {t:<4} {c['supported']:>9}  {c['contradicted']:>12}  {c['undeterminable']:>14}")
    print(f"  ALL  {tot['supported']:>9}  {tot['contradicted']:>12}  {tot['undeterminable']:>14}")


def compare(gates: List[dict], other_path: Path) -> None:
    """Claim-level confusion between this oracle's raw labels and a scriptgate
    gate.jsonl on the claims both judged."""
    other = {}
    for line in other_path.read_text().splitlines():
        if line.strip():
            g = json.loads(line)
            for cid, v in g["verdicts"].items():
                other[(g["example_id"], cid)] = v["label"]
    conf: Counter = Counter()
    by_type: Dict[str, Counter] = defaultdict(Counter)
    for g in gates:
        for cid, v in g["raw"].items():
            o = other.get((g["example_id"], cid))
            if o is None:
                continue
            conf[(v["label"], o)] += 1
            by_type[g["q_type"]][(v["label"], o)] += 1
    n = sum(conf.values())
    print(f"\n  {n} claim(s) judged by both (rows: summaries, cols: script gate)")
    cols = ("supported", "unsupported", "contradicted")
    print(f"  {'':<16}" + "".join(f"{c:>13}" for c in cols))
    for r in ("supported", "contradicted", "undeterminable"):
        print(f"  {r:<16}" + "".join(f"{conf[(r, c)]:>13}" for c in cols))
    caught = conf[("contradicted", "contradicted")]
    only_sum = sum(conf[("contradicted", c)] for c in ("supported", "unsupported"))
    only_script = sum(conf[(r, "contradicted")] for r in ("supported", "undeterminable"))
    print(f"  contradictions: both {caught}, summaries-only {only_sum}, "
          f"script-only {only_script}")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--all", action="store_true")
    p.add_argument("--sample", type=int, default=None)
    p.add_argument("--seed", type=int, default=20260902)
    p.add_argument("--ids", type=Path, default=None)
    p.add_argument("--film", action="append", default=None)
    p.add_argument("--q-type", action="append", default=None)
    p.add_argument("--claims", type=Path, default=paths.CLAIMS_DIR / "claims.jsonl")
    p.add_argument("--out", type=Path, default=SUMMARYGATE_DIR)
    p.add_argument("--model", default=DEFAULT_VERIFIER)
    p.add_argument("--effort", default="medium")
    p.add_argument("--chunk", type=int, default=DEFAULT_CHUNK,
                   help="claims per call; must match between batch create and replay")
    p.add_argument("--policy", choices=POLICIES, default="contradiction",
                   help="contradiction: only contradicted claims drop; strict: "
                        "undeterminable drops too")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--live", action="store_true")
    p.add_argument("--compare-with", type=Path, default=None,
                   help="a scriptgate gate.jsonl to confront claim by claim")
    p.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS)
    args = p.parse_args(argv)
    if not (args.all or args.sample or args.ids or args.film or args.q_type):
        p.error("pass --all, --sample N, --ids FILE, --film F or --q-type T")

    all_rows = SG.load_claims(args.claims)
    rows = SG.select(all_rows, args)
    n_calls = len(chunks_for(rows, args.chunk))
    print(f"summarygate: {len(rows)} live question(s) -> {n_calls} call(s) "
          f"(chunk {args.chunk}, policy {args.policy}, {SUM_FINGERPRINT}, {args.model})")
    if n_calls > args.max_calls:
        raise SystemExit(f"{n_calls} > --max-calls {args.max_calls}. Raise it deliberately.")
    if args.dry_run:
        dry_run(rows, args.out / "dry-run", args.chunk)
        return 0

    gates, gated, pending = run(rows, args, args.out)
    raw_report(gates)
    summary = SG.report(gates, gated, pending, rows)
    path = SG.write_outputs(all_rows, gates, gated, pending, args.out, summary)
    print(f"\nwrote {len(gated)} gated record(s) -> {path}")
    if args.compare_with:
        compare(gates, args.compare_with)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
