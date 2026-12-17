"""S1c — curate drafted questions into the answer-ready set.

    python -m lfvqa.dataset.qa.curate --drafts data/qa/drafts/drafts.jsonl
    python -m lfvqa.dataset.qa.curate --drafts ... --exclude curation_exclusions.jsonl
    python -m lfvqa.dataset.qa.curate --drafts ... --max-per-scene 5 --drop-linted

Runs between S1 (draft) and S2 (gold answer). Everything here is deterministic
code over the draft file alone — no model, no API, no cost — and every drop is
recorded with its reason, never silent.

Why this exists: per-draft checks cannot see the corpus. A hand-read of the 388
usable production drafts (2026-08-19, `outline_handgrade.json`) found four
defects that only exist *across* records:

* **Near-duplicate questions.** One moment yields the same question through
  different holders — three separate questions about the same kitchen
  confrontation, twin questions about the same survival-skills story. The
  within-cell dedup in :mod:`lfvqa.dataset.qa.select` compares packs inside one
  ``(film, q_type)`` cell, and the cross-type dedup compares *basis* text at
  selection time; neither sees that two DRAFTED questions across holders ended
  up asking the same thing. Curation compares the drafted artifacts themselves:
  same film and anchor scene, outline claim-text jaccard over
  :data:`NEAR_DUP_JACCARD` — the question wordings differ (different holder
  names), the outlines are where the sameness shows.
* **Scene concentration.** 64% of the drafted questions sit on scenes carrying
  three or more questions; two scenes carry nine each. The tension term in
  selection piles onto the most dramatic moments — good per question, bad for a
  benchmark, where a model that understands five scenes would earn outsized
  credit. ``--max-per-scene`` caps it (0 = report only, the default: how much
  concentration to keep is an editorial call, not a code default).
* **Editorial exclusions.** Some defects need a reader, not a regex: a question
  whose epistemics are confused ("shared witnessing" giving a character access
  to another's private interpretation), or one that is trivially procedural
  ("how does Art learn the score?" — the umpire announces it). Those are culled
  by an exclusion file of ``{question, reason}`` records keyed on normalized
  question text — stable across re-drafts of the same content, unlike file
  order or derived ids.
* **Shape-lint failures.** The standing policy is "redraft, don't ship", but no
  redraft loop is wired yet; ``--drop-linted`` excludes them from the curated
  set instead. Off by default so the flag is a decision, not a surprise.

Ranking within a near-duplicate cluster: fewest lints wins, then the longer
outline, then lexicographic (film, q_type, holder) for determinism.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

#: Rule A — same film, same scene, SAME HOLDER, question-text jaccard at or
#: above this: the same person's same moment asked through two type templates
#: ("what chain leads Charlie to revise her theory" / "when does Charlie revise
#: her theory" — measured at 0.78). Different-holder pairs are exempt from this
#: rule no matter how similar the wording, because reciprocal perspectives are
#: legitimate distinct questions: Cliff's and Sterling's receptions of the same
#: accusation score 0.80 on wording while carrying OPPOSITE verdicts.
SAME_HOLDER_Q_JACCARD = 0.45

#: Rule B — different holders, same scene, and the outlines' content is
#: near-identical once PROPER NOUNS are stripped. The holder swap is exactly
#: what hides these from plain lexical overlap: "how does Frida learn the
#: knife's purpose" beside "how does Jess learn what Cody intends the knife
#: for" share the fact, the route, and the scene, and diverge only in names —
#: raw outline jaccard 0.22, name-stripped well above this bar. Verdict-bearing
#: content survives the stripping, so opposite-verdict perspective pairs stay
#: apart. Tuned on the 388-draft corpus: 0.30 with light stemming recovers the
#: mechanically-visible cross-holder twins (two colleagues witnessing the same
#: firing) while leaving every opposite-verdict pair unmerged; the five
#: paraphrase-heavy twins the hand read found sit below any safe threshold and
#: are culled by the editorial exclusion file instead — a semantic judgment
#: belongs to a reader, not a token count.
CROSS_HOLDER_CONTENT_JACCARD = 0.30

_STOP = frozenset("""a an the of to and or in on at is are was were be been that this
it its he she they them his her their as with for from by not no when where how what
who which after before during while then than there here does do did has have had
about into over under out up down also still only rather merely directly""".split())


def _stem(w: str) -> str:
    """Just enough stemming that 'accepts/accepted/accepting' meet — cross-holder
    outlines describe one fact in different inflections, and exact tokens miss
    them. Deliberately crude; a real stemmer buys nothing a threshold can't."""
    for suffix in ("ing", "ed", "es", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    return w


def _tokens(texts: List[str]) -> frozenset:
    toks = set()
    for text in texts:
        toks.update(_stem(w) for w in re.findall(r"[a-z']+", (text or "").lower())
                    if w not in _STOP and len(w) > 2)
    return frozenset(toks)


def _proper_nouns(texts: List[str]) -> frozenset:
    """Tokens that appear predominantly capitalized mid-prose — character names.

    Claims are prose sentences, so a word capitalized more often than not is a
    name ("Frida", "Slater King"), while ordinary words show up lowercase. This
    is what lets Rule B see that two outlines assert the same fact about
    different people.
    """
    caps: Dict[str, int] = {}
    lows: Dict[str, int] = {}
    for text in texts:
        for w in re.findall(r"[A-Za-z']+", text or ""):
            d = caps if w[:1].isupper() else lows
            k = w.lower()
            d[k] = d.get(k, 0) + 1
    return frozenset(_stem(k) for k, n in caps.items() if n > lows.get(k, 0))


def _jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def norm_question(q: str) -> str:
    return " ".join((q or "").split()).lower()


def outline_claims(rec: dict) -> List[str]:
    return [c.get("claim", "") for c in rec.get("answer_outline") or []
            if (c.get("claim") or "").strip()]


def load_exclusions(paths_: List[Path]) -> Dict[str, str]:
    """normalized question -> reason, from ``{question, reason}`` JSONL files."""
    out: Dict[str, str] = {}
    for p in paths_:
        for line in Path(p).read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            out[norm_question(rec["question"])] = rec.get("reason", "excluded")
    return out


def near_dup_clusters(records: List[dict]) -> List[List[int]]:
    """Indices of records grouped into same-question clusters (size >= 2).

    Scoped to (film, anchor scene) — the hand-read's clusters were all
    single-scene, and cross-scene questions about similar content are
    legitimately different questions. Two rules, tuned against the 388-draft
    hand read (see the constants above): same-holder wording twins, and
    cross-holder same-fact twins visible only after names are stripped.
    """
    by_scene: Dict[tuple, List[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        scene = (rec.get("anchor") or {}).get("scene_id") or rec.get("scene_id")
        by_scene[(rec.get("film_id"), scene)].append(i)

    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    q_sig, o_sig, names = {}, {}, {}
    for i, rec in enumerate(records):
        claims = outline_claims(rec)
        q_sig[i] = _tokens([rec.get("question", "")])
        names[i] = _proper_nouns(claims + [rec.get("question", "")])
        o_sig[i] = _tokens(claims)

    for members in by_scene.values():
        for a_pos, i in enumerate(members):
            for j in members[a_pos + 1:]:
                ri, rj = records[i], records[j]
                same_holder = ((ri.get("holder") or "").strip().lower()
                               == (rj.get("holder") or "").strip().lower())
                if same_holder:
                    if _jaccard(q_sig[i], q_sig[j]) >= SAME_HOLDER_Q_JACCARD:
                        parent[find(i)] = find(j)
                else:
                    strip = names[i] | names[j]
                    oi, oj = o_sig[i] - strip, o_sig[j] - strip
                    if oi and oj and _jaccard(oi, oj) >= CROSS_HOLDER_CONTENT_JACCARD:
                        parent[find(i)] = find(j)
    clusters: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(records)):
        clusters[find(i)].append(i)
    return [sorted(c) for c in clusters.values() if len(c) > 1]


def _keep_rank(rec: dict) -> tuple:
    """Lower sorts first = kept. Fewest lints, then the fuller outline, then a
    deterministic tiebreak so two runs curate identically."""
    return (len(rec.get("lints") or []),
            -len(outline_claims(rec)),
            rec.get("film_id", ""), rec.get("q_type", ""), rec.get("holder", ""))


def curate(records: List[dict], exclusions: Optional[Dict[str, str]] = None,
           max_per_scene: int = 0, drop_linted: bool = False
           ) -> Tuple[List[dict], List[dict]]:
    """(kept, dropped) — every dropped record carries ``curation_drop_reason``."""
    exclusions = exclusions or {}
    dropped: List[dict] = []
    alive = []
    for rec in records:
        reason = exclusions.get(norm_question(rec.get("question", "")))
        if reason is not None:
            dropped.append({**rec, "curation_drop_reason": f"excluded: {reason}"})
        elif drop_linted and rec.get("lints"):
            dropped.append({**rec, "curation_drop_reason":
                            f"lints: {','.join(rec['lints'])}"})
        else:
            alive.append(rec)

    # Near-duplicate suppression: keep the best of each cluster.
    doomed: Dict[int, str] = {}
    for cluster in near_dup_clusters(alive):
        ranked = sorted(cluster, key=lambda i: _keep_rank(alive[i]))
        keeper = ranked[0]
        for i in ranked[1:]:
            doomed[i] = (f"near_duplicate of "
                         f"[{alive[keeper].get('q_type')}/"
                         f"{alive[keeper].get('holder')}] "
                         f"{alive[keeper].get('question', '')[:60]}")
    survivors = []
    for i, rec in enumerate(alive):
        if i in doomed:
            dropped.append({**rec, "curation_drop_reason": doomed[i]})
        else:
            survivors.append(rec)

    # Scene cap, best-first by the same rank. 0 = off (report only).
    if max_per_scene > 0:
        by_scene: Dict[tuple, List[dict]] = defaultdict(list)
        for rec in survivors:
            scene = (rec.get("anchor") or {}).get("scene_id") or rec.get("scene_id")
            by_scene[(rec.get("film_id"), scene)].append(rec)
        survivors = []
        for recs in by_scene.values():
            ranked = sorted(recs, key=_keep_rank)
            survivors.extend(ranked[:max_per_scene])
            for rec in ranked[max_per_scene:]:
                dropped.append({**rec, "curation_drop_reason":
                                f"scene_cap: >{max_per_scene} on this scene"})
    return survivors, dropped


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--drafts", type=Path, required=True,
                   help="S1 drafts JSONL to curate")
    p.add_argument("--out", type=Path, default=None,
                   help="curated output (default: curated.jsonl beside --drafts)")
    p.add_argument("--exclude", type=Path, action="append", default=[],
                   help="JSONL of {question, reason} editorial exclusions; "
                        "repeatable")
    p.add_argument("--max-per-scene", type=int, default=0,
                   help="cap questions per (film, scene); 0 reports only")
    p.add_argument("--drop-linted", action="store_true",
                   help="also exclude drafts that fail any shape lint")
    args = p.parse_args(argv)

    records = [json.loads(l) for l in args.drafts.read_text().splitlines()
               if l.strip()]
    kept, dropped = curate(records, load_exclusions(args.exclude),
                           args.max_per_scene, args.drop_linted)

    out = args.out or args.drafts.parent / "curated.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in kept))
    drop_path = out.parent / (out.stem + ".dropped.jsonl")
    drop_path.write_text("".join(json.dumps(r) + "\n" for r in dropped))

    reasons = Counter(r["curation_drop_reason"].split(":")[0] for r in dropped)
    print(f"{len(records)} draft(s) -> {len(kept)} curated, {len(dropped)} dropped "
          f"-> {out}")
    for reason, n in reasons.most_common():
        print(f"   {reason:<16}{n:>4}")
    scene_counts = Counter(
        (r.get("film_id"), (r.get("anchor") or {}).get("scene_id")
         or r.get("scene_id")) for r in kept)
    hot = [(k, v) for k, v in scene_counts.most_common() if v >= 4]
    if hot:
        cap_note = "" if args.max_per_scene else "  (--max-per-scene to cap)"
        print(f"scenes still carrying >=4 questions: {len(hot)}{cap_note}")
        for (film, scene), n in hot[:5]:
            print(f"   {str(film)[:24]} {scene}: {n}")
    print(f"drop record: {drop_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
