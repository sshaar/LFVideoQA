"""F1*: the paper's claim F1, gated on the answer's factuality. Cache replay only.

    python experiments/evidence_given/fstar.py [--tau 0.5]

Definition (per question q, one answer):

    fact_q  = supported statements / all statements of the answer, as labelled
              by the factuality judge reading the WHOLE screenplay
              (lfvqa.dataset.qa.factuality, packed run). No statements -> 0.
    gate_q  = 1 if fact_q >= tau else 0                      (tau = 0.5)
    R*_q    = gate_q * R_q,   P*_q = gate_q * P_q,   F1*_q = gate_q * F1_q

where R_q, P_q, F1_q are the paper's claim metrics for that answer (Table 3:
recall over core claims, precision/F1 over all kept claims; bundle._qratios).
A gated-out answer keeps every claim it asserted in the attempted count but
gets credit for none, so R*, P* and F1* all go to 0 for it. Pooled values are
weighted question means: each question carries the 1,200-question sample's
post-stratification weight (N_type / n_type), so they estimate the 6,327-question
dataset. F1* is a different metric from F1 and is always reported beside it,
under its own name.

tau = 0.5 was chosen post hoc in a preliminary factuality study; report it.

Factuality comes from packed judge runs. A pack's verdicts depend on which
answers share it, so each SOURCE below is one packed run; an arm judged in more
than one source is read from the LAST source that holds it.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(HERE))

import numpy as np                                          # noqa: E402

import build_results_bundle as B                            # noqa: E402
import score as S                                           # noqa: E402
from lfvqa.dataset.qa import claims as C                      # noqa: E402
from lfvqa.dataset.qa import factuality as F                  # noqa: E402

SAMPLE = REPO / "data/qa/batch-fgradepack-1200q-20261110/sample.json"
#: (answers file with an "arm" field, pack size). Later sources win.
SOURCES = [
    (REPO / "data/qa/batch-fgradepack-1200q-20261110/answers-1200q.jsonl", 9),
    (HERE / "factuality/round2/answers.jsonl", 9),
    (HERE / "factuality/round2-q38c/answers.jsonl", 9),
]
MODELS = ("gemma-4-26b-a4b-it", "qwen3.6-35b-a3b", "qwen3.8-27b")
#: group -> (baselines, evidence-only settings); the first baseline present is the Δ base
GROUPS = {"text": (("screenplay",), S.TEXT_SETTINGS),
          "video": (("film_video", "screenplay"), S.VIDEO_SETTINGS)}


def arm_name(setting: str, model: str) -> str:
    """The `arm` string a factuality source uses for (setting, model)."""
    return {"screenplay": f"textqa-self/script.{model}",
            "film_video": f"filmqa/film.0.2fps.288p.evs00.srt.{model}"}.get(
        setting, f"evidence_given/{setting}.{model}")


def load_factuality() -> dict:
    """(arm, join key) -> score() dict, from every source in the cache."""
    by = {C._join_key(r["film_id"], r["question"]): r for r in C.load_claims() if not r["retired"]}
    out = {}
    for path, pack in SOURCES:
        if not path.exists():
            continue
        rows = [json.loads(l) for l in open(path) if l.strip()]
        per_q = defaultdict(list)
        for a in rows:
            per_q[C._join_key(a["film_id"], a["question"])].append(a["answer"] or "")
        got = {k: F.cached_packed(by[k], v, pack) for k, v in per_q.items() if k in by}
        for a in rows:
            k = C._join_key(a["film_id"], a["question"])
            j = got.get(k, {}).get(a["answer"] or "")
            if j is not None:
                out[(a["arm"], k)] = F.score(by[k], j)
    return out


def fact_share(s: dict) -> float:
    return s["supported"] / s["n_statements"] if s["n_statements"] else 0.0


def weighted(rows, w):
    """Weighted means of (R, P, F1, R*, P*, F1*, fact) over rows."""
    X = np.array(rows); W = np.array(w)
    return (X * W[:, None]).sum(0) / W.sum()


def boot_delta(d, w, films, draws=2000, seed=B.BOOT_SEED):
    """95% film-clustered CI of a weighted mean difference."""
    d, w = np.array(d), np.array(w)
    fl = sorted(set(films)); fi = {f: i for i, f in enumerate(fl)}
    Sd = np.zeros(len(fl)); Sw = np.zeros(len(fl))
    for x, ww, f in zip(d, w, films):
        Sd[fi[f]] += x * ww; Sw[fi[f]] += ww
    pick = np.random.default_rng(seed).integers(0, len(fl), size=(draws, len(fl)))
    b = Sd[pick].sum(1) / Sw[pick].sum(1)
    return float((d * w).sum() / w.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tau", type=float, default=0.5)
    a = p.parse_args()
    B._init_worker()
    sample = json.load(open(SAMPLE))
    W = {q["key"]: q["weight"] for q in sample["questions"]}
    fact = load_factuality()
    eid2key = {r["example_id"]: C._join_key(r["film_id"], r["question"])
               for r in C.load_claims() if not r["retired"]}

    groups = GROUPS
    res, md = {}, []
    md.append(f"# F1* (claim F1 gated on factuality >= {a.tau})\n")
    md.append("1,200-question stratified sample, weighted to the 6,327-question dataset. "
              "F1 = the paper's claim F1. F1* = F1 for answers whose share of "
              f"screenplay-supported statements is >= {a.tau}, else 0. "
              "Fact = weighted mean share of supported statements. "
              "Each group is scored on the questions every arm in it answered and had judged.\n")
    for model in MODELS:
        for g, (bases, news) in groups.items():
            arms = {}
            for s in list(bases) + list(news):
                try:
                    rows = S.perq_setting(s, model, False)
                except Exception:
                    continue
                if not rows:
                    continue
                arms[s] = {r["eid"]: r for r in rows if r.get("g")}
            if not any(s in arms for s in news) or not any(b in arms for b in bases):
                continue
            # questions in the sample, claim-judged and fact-judged in every arm
            common = None
            for s, rr in arms.items():
                ids = {e for e in rr if eid2key.get(e) in W
                       and (arm_name(s, model), eid2key[e]) in fact}
                common = ids if common is None else common & ids
            if not common:
                md.append(f"\n_{model} {g}: no question has factuality for every arm yet_\n")
                continue
            ids = sorted(common)
            w = [W[eid2key[e]] for e in ids]
            films = [arms[news[0] if news[0] in arms else list(arms)[0]][e]["film"] for e in ids]
            per = {}
            for s, rr in arms.items():
                vals = []
                for e in ids:
                    R, _, _, _, P, F1 = B._qratios(rr[e])
                    fs = fact_share(fact[(arm_name(s, model), eid2key[e])])
                    gt = 1.0 if fs >= a.tau else 0.0
                    vals.append((R, P, F1, gt * R, gt * P, gt * F1, fs))
                per[s] = vals
                m = weighted(vals, w)
                res[f"{g}/{s}|{model}"] = dict(zip(("R", "P", "F1", "R*", "P*", "F1*", "fact"),
                                                   map(float, m)), n=len(ids))
            md.append(f"\n## {M_NAME.get(model, model)} — {g}\n")
            md.append("| Setting | n | Fact | R | P | F1 | R* | P* | **F1*** | ΔF1 | ΔF1* |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
            base = next(b for b in bases if b in arms)
            for s in [x for x in list(bases) + list(news) if x in arms]:
                x = res[f"{g}/{s}|{model}"]
                dd = []
                for col in (2, 5):
                    if s == base:
                        dd.append("—"); continue
                    m_, lo, hi = boot_delta([u[col] - v[col] for u, v in zip(per[s], per[base])], w, films)
                    dd.append(f"{m_*100:+.1f} [{lo*100:+.1f}, {hi*100:+.1f}]")
                md.append(f"| {S.SETTING_LABEL[s]} | {x['n']} | {x['fact']*100:.1f} | {x['R']*100:.1f} | "
                          f"{x['P']*100:.1f} | {x['F1']*100:.1f} | {x['R*']*100:.1f} | {x['P*']*100:.1f} | "
                          f"**{x['F1*']*100:.1f}** | {dd[0]} | {dd[1]} |")
            md.append(f"\nΔ = setting − {S.SETTING_LABEL[base]}, same questions; 95% CI resamples films.")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "fstar.json").write_text(json.dumps({"tau": a.tau, "arms": res}, indent=1))
    (out / "fstar.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


M_NAME = {"gemma-4-26b-a4b-it": "Gemma4-26B", "qwen3.6-35b-a3b": "Qwen3.6-35B", "internvl3-5-8b": "InternVL3.5-8B", "keye-vl-1-5-8b": "Keye-VL-1.5-8B",
          "qwen3.8-27b": "Qwen3.8-27B"}

if __name__ == "__main__":
    sys.exit(main())
