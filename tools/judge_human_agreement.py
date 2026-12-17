#!/usr/bin/env python
"""Human vs LLM-judge agreement on the judge-annotation items.

Unit of analysis: one (answer, claim) pair, labelled asserted / contradicted /
omitted. For each human annotator and each LLM judge this reports raw agreement,
Cohen's kappa and Krippendorff's alpha (nominal), with a bootstrap interval that
resamples questions (claims within a question are not independent).

Human labels come from either
  * the page's "Copy my labels as JSON" export  ({"annotator":..., "labels":{qid:{items:...}}}), or
  * a directory dumped from the artifact database (<dir>/<uid>/q/<qid>.json).

    python tools/judge_human_agreement.py LABELS [LABELS ...]
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "paper_data/judge_annotation"
SHORT = {"asserted": "a", "contradicted": "c", "omitted": "o"}
CATS = "aco"


def load_human(path: Path) -> dict[str, dict]:
    """-> {annotator: {(item_id, claim_id): label}}"""
    out: dict[str, dict] = {}
    if path.is_dir():
        for qdir in sorted(path.glob("**/q")):
            lab = out.setdefault(qdir.parent.name, {})
            for f in sorted(qdir.glob("*.json")):
                doc = json.loads(f.read_text())
                doc = doc.get("data", doc)
                for iid, m in (doc.get("items") or {}).items():
                    for cid, v in m.items():
                        lab[(iid, cid)] = v
    else:
        d = json.loads(path.read_text())
        lab = out.setdefault(str(d.get("annotator") or path.stem), {})
        for q in (d.get("labels") or {}).values():
            for iid, m in (q.get("items") or {}).items():
                for cid, v in m.items():
                    lab[(iid, cid)] = v
    return out


def cohen_kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[c] * cb[c] for c in CATS) / n**2
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def kripp_alpha(units):
    """Nominal alpha. units: iterable of label lists (one list per unit, >=2 labels used)."""
    o = Counter()
    for vals in units:
        m = len(vals)
        if m < 2:
            continue
        cnt = Counter(vals)
        for c in cnt:
            for k in cnt:
                o[(c, k)] += cnt[c] * (cnt[k] - (c == k)) / (m - 1)
    n = sum(o.values())
    if n <= 1:
        return float("nan")
    nc = Counter()
    for (c, _), v in o.items():
        nc[c] += v
    do = sum(v for (c, k), v in o.items() if c != k)
    de = sum(nc[c] * nc[k] for c in nc for k in nc if c != k) / (n - 1)
    return float("nan") if de == 0 else 1 - do / de


def boot(by_q, stat, n=2000, seed=0):
    rng = random.Random(seed)
    qs = list(by_q)
    vals = []
    for _ in range(n):
        sample = [u for q in rng.choices(qs, k=len(qs)) for u in by_q[q]]
        v = stat(sample)
        if v == v:
            vals.append(v)
    if len(vals) < n // 2:
        return (float("nan"), float("nan"))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", nargs="+", type=Path)
    ap.add_argument("--dir", type=Path, default=HERE, help="folder holding items.json and key.json")
    ap.add_argument("--json", type=Path, help="also write the numbers here")
    args = ap.parse_args()

    items = json.loads((args.dir / "items.json").read_text())
    key = json.loads((args.dir / "key.json").read_text())["items"]
    q_of = {it["id"]: it["q"] for it in items["items"]}
    claims = {q: [c[0] for c in v["claims"]] for q, v in items["questions"].items()}
    units = [(iid, cid) for iid, q in q_of.items() for cid in claims[q]]

    raters: dict[str, dict] = {}
    for j in ("luna", "terra", "gemini"):
        raters[j] = {
            (iid, cid): SHORT[v[cid]]
            for iid in q_of
            if (v := key[iid]["verdicts"].get(j))
            for cid in claims[q_of[iid]]
            if cid in v
        }
    humans: dict[str, dict] = {}
    for p in args.labels:
        for name, lab in load_human(p).items():
            humans.setdefault(name, {}).update(lab)
    humans = {f"human{i + 1}" if len(n) > 12 else n: lab for i, (n, lab) in enumerate(sorted(humans.items()))}
    raters.update(humans)

    report = {"annotators": {}, "pairs": [], "alpha_all": {}}
    for h, lab in humans.items():
        done = {q_of[i] for i, _ in lab if i in q_of}
        full = [q for q in done if all((i, c) in lab for i in q_of if q_of[i] == q for c in claims[q])]
        dist = Counter(lab[u] for u in units if u in lab)
        report["annotators"][h] = {"claims": sum(dist.values()), "questions_touched": len(done),
                                   "questions_complete": len(full), "labels": dict(dist)}
        print(f"{h}: {sum(dist.values())} claim labels over {len(done)} questions "
              f"({len(full)} complete)  a/c/o = {dist['a']}/{dist['c']}/{dist['o']}")

    def pair_rows(names):
        for a, b in names:
            by_q = defaultdict(list)
            for u in units:
                if u in raters[a] and u in raters[b]:
                    by_q[q_of[u[0]]].append((raters[a][u], raters[b][u]))
            pairs = [p for v in by_q.values() for p in v]
            if not pairs:
                continue
            k, al = cohen_kappa(pairs), kripp_alpha(pairs)
            klo, khi = boot(by_q, cohen_kappa)
            alo, ahi = boot(by_q, kripp_alpha)
            row = {"a": a, "b": b, "n_claims": len(pairs), "n_questions": len(by_q),
                   "agreement": sum(x == y for x, y in pairs) / len(pairs),
                   "kappa": k, "kappa_ci": [klo, khi], "alpha": al, "alpha_ci": [alo, ahi],
                   "confusion": {f"{x}{y}": c for (x, y), c in sorted(Counter(pairs).items())}}
            report["pairs"].append(row)
            print(f"{a:>8} vs {b:<7} n={len(pairs):4d} ({len(by_q):3d} q)  agree {row['agreement']:.3f}  "
                  f"kappa {k:.3f} [{klo:.3f}, {khi:.3f}]  alpha {al:.3f} [{alo:.3f}, {ahi:.3f}]")

    hn, jn = list(humans), ["luna", "terra", "gemini"]
    print("\n-- human vs LLM judge (claim level; 95% interval resamples questions) --")
    pair_rows([(h, j) for h in hn for j in jn])
    if len(hn) > 1:
        print("\n-- human vs human --")
        pair_rows(list(combinations(hn, 2)))
    print("\n-- LLM judge vs LLM judge, all 600 answers --")
    pair_rows(list(combinations(jn, 2)))
    for name, need in [("all claims with >= 2 judges", 2), ("claims with all 3 judges", 3)]:
        us = [v for u in units if len(v := [raters[j][u] for j in jn if u in raters[j]]) >= need]
        a = kripp_alpha(us)
        report["alpha_all"][f"judges, {name}"] = {"alpha": a, "n_claims": len(us)}
        print(f"  overall alpha, {name}: {a:.3f}  (n={len(us)})")

    print("\n-- LLM judge vs LLM judge, on the claims a human has labelled --")
    labelled = set().union(*humans.values()) if humans else set()
    keep = raters
    raters = {**{j: {u: v for u, v in keep[j].items() if u in labelled} for j in jn}, **humans}
    pair_rows(list(combinations(jn, 2)))

    print("\n-- Krippendorff alpha across several raters (claims with >= 2 of them) --")
    for name, group in [("judges only", jn)] + [(f"{h} + judges", [h] + jn) for h in hn] + \
                       ([("all humans + judges", hn + jn)] if len(hn) > 1 else []):
        us = [[raters[r][u] for r in group if u in raters[r]] for u in units if u in labelled]
        us = [v for v in us if len(v) >= 2]
        a = kripp_alpha(us)
        report["alpha_all"][name] = {"alpha": a, "n_claims": len(us)}
        print(f"{name:>22}: alpha {a:.3f}  (n={len(us)})")

    if args.json:
        args.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
