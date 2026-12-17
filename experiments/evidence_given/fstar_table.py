"""F1* for every paper-table arm (build_results_table.select_arms), on the 1,200-q
sample, each arm over the sampled questions it has BOTH claim and factuality
grades for (weighted to the dataset). Cache replay only. See fstar.py for F1*.

    python experiments/evidence_given/fstar_table.py [--tau 0.5]
"""
import argparse, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "tools"), str(HERE)]
import build_results_bundle as B, build_results_table as T, fstar
from lfvqa.dataset.qa import claims as C

def main():
    p = argparse.ArgumentParser(); p.add_argument("--tau", type=float, default=0.5); a = p.parse_args()
    B._init_worker()
    W = {q["key"]: q["weight"] for q in json.load(open(fstar.SAMPLE))["questions"]}
    fact = fstar.load_factuality()
    e2k = {r["example_id"]: C._join_key(r["film_id"], r["question"]) for r in C.load_claims() if not r["retired"]}
    b = json.load(open(REPO / "paper_data/results/results_bundle.json"))
    sel = T.select_arms(b); arms = sel[0] if isinstance(sel, tuple) else sel
    rows = []
    for arm in arms:
        rd = arm["run_dir"]; acc = [0.0] * 7; wsum = 0.0; n = 0
        for r in B.perq_for(rd):
            k = e2k.get(r["eid"])
            if not r.get("g") or k not in W or (rd, k) not in fact:
                continue
            R, _, _, _, P, F1 = B._qratios(r); fs = fstar.fact_share(fact[(rd, k)])
            g = 1.0 if fs >= a.tau else 0.0; w = W[k]
            for i, v in enumerate((fs, R, P, F1, g * R, g * P, g * F1)):
                acc[i] += w * v
            wsum += w; n += 1
        if n:
            rows.append((arm, n, [x / wsum for x in acc]))
    rows.sort(key=lambda t: -t[2][6])
    md = [f"# F1* for the paper-table arms (gate: factuality >= {a.tau})\n",
          "1,200-question sample, weighted to the 6,327-question dataset; each arm over the sampled "
          "questions it has claim and factuality grades for. F1 = paper's claim F1; "
          "F1* = F1 if >= half the answer's statements are screenplay-supported, else 0.\n",
          "| Source | Model | Tier | n | Fact | R | P | F1 | R* | P* | **F1*** | F1*−F1 |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, n, v in rows:
        md.append(f"| {arm['source']} | {fstar.M_NAME.get(arm['answerer'], arm['answerer'])} | {arm.get('granularity') or ''} | {n} | "
                  + " | ".join(f"{x*100:.1f}" for x in v[:6]) + f" | **{v[6]*100:.1f}** | {(v[6]-v[3])*100:+.1f} |")
    out = HERE / "results" / "fstar_table.md"; out.write_text("\n".join(md) + "\n"); print("\n".join(md))

if __name__ == "__main__":
    main()
