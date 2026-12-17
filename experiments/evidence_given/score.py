"""Score the evidence-given arms beside the published arms they replace. Cache replay only.

A and B (text) are compared with the Screenplay arm; C (video) with the whole-film
video + subtitles arm it was cut from AND with Screenplay, on C's own question set.
A setting whose answers are mostly unjudged (judging still pending) is skipped.

    python experiments/evidence_given/score.py [--smoke] [--models qwen3.6-35b-a3b qwen3.8-27b]

Reuses the paper's own code: per-question verdict rows from
tools/build_results_bundle.perq_for (luna verdicts replayed from the call cache;
an answer with no cached verdict is a judge failure, g=0), question-level
pooling (pool_q / _qratios: recall core-only, precision/F1 over all kept claims
= Table 3's Prec/F1 columns), film-clustered CIs (boot_ci_q, 2000 draws, seed
20260916), and the lexical proxy (lfvqa.dataset.qa.lexical.score_answers).

The Screenplay arm is restricted to exactly the questions each new arm answered
and was judged on, so every comparison is over one question set.

Writes results/ (json + md + tex) and verdicts/<arm>.jsonl beside this file.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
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
import results_lib as M                                     # noqa: E402
from lfvqa.common import cache                                # noqa: E402
from lfvqa.dataset.qa import claims as C                      # noqa: E402
from lfvqa.dataset.qa import lexical as L                     # noqa: E402
from lfvqa.experiments import zeroshot_score as Z             # noqa: E402

SETTINGS = ("cited_scenes_text", "verifier_view_text", "cited_scenes_video")
TEXT_SETTINGS = ("cited_scenes_text", "verifier_view_text")
VIDEO_SETTINGS = ("cited_scenes_video",)
SETTING_LABEL = {"screenplay": "Screenplay (published)",
                 "film_video": "Whole-film video + subs (published)",
                 "cited_scenes_text": "A: cited scenes (text)",
                 "verifier_view_text": "B: verifier view (text)",
                 "cited_scenes_video": "C: cited scenes (video)"}
#: Setting C is scored on its own question set (films with video, answered and
#: judged), against BOTH the published whole-film video arm it was built from
#: and the Screenplay arm. Group tag -> (baselines, new settings).
GROUPS = {"text": (("screenplay",), TEXT_SETTINGS),
          "video": (("film_video", "screenplay"), VIDEO_SETTINGS)}
#: the published "Video w/o audio + subtitles" arm (filmqa merges the
#: baseline-filmqa continuation itself, via bundle.perq_for)
FILM_VIDEO_SUB = "filmqa/film.0.2fps.288p.evs00.srt.{model}"
QTS = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "N1", "N2", "N3")
WORK = HERE / "cache"
B.PERQ = WORK / "perq"              # never touch paper_data/results/perq
DATA_RUNS = B.RUNS


# --------------------------------------------------------------------------- #
def answers_path(setting: str, model: str, smoke: bool) -> Path:
    if setting == "screenplay":
        return DATA_RUNS / "textqa-self" / f"script.{model}" / "answers.jsonl"
    if setting == "film_video":
        return B.merged_answers(FILM_VIDEO_SUB.format(model=model))
    return HERE / ("runs-smoke" if smoke else "runs") / setting / model / "answers.jsonl"


def perq_setting(setting: str, model: str, smoke: bool) -> list:
    if setting == "film_video":
        return B.perq_for(FILM_VIDEO_SUB.format(model=model))
    return perq(answers_path(setting, model, smoke))


def perq(path: Path) -> list:
    """bundle.perq_for over an arbitrary answers file (RUNS redirected)."""
    B.RUNS = path.parent.parent.parent
    sub = f"{path.parent.parent.name}/{path.parent.name}"
    try:
        return B.perq_for(sub)
    finally:
        B.RUNS = DATA_RUNS


def subset_file(src: Path, eids: set, name: str) -> Path:
    """The published Screenplay answers restricted to `eids`, as a file the
    lexical scorer can read. Joined through the claims record's example_id."""
    B._init_worker()
    out = WORK / "subsets" / name / "x" / "answers.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for ln in src.read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        rec = B._BY_KEY.get(C._join_key(r.get("film_id", ""), r.get("question", "")))
        if rec and rec["example_id"] in eids:
            lines.append(ln)
    text = "\n".join(lines) + "\n"
    if not out.exists() or out.read_text() != text:
        out.write_text(text)
    return out


def verdict_dump(path: Path, dest: Path) -> None:
    """Raw luna verdicts, keyed by example_id, replayed from the cache."""
    B._init_worker()
    cache.set_active_model(B.LUNA)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w") as f:
        for ln in path.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            rec = B._BY_KEY.get(C._join_key(r.get("film_id", ""), r.get("question", "")))
            if rec is None:
                continue
            got = cache.get_cached_response(M.grade_key(rec, r.get("answer", "") or "", B.LUNA))
            f.write(json.dumps({"example_id": rec["example_id"], "judged": got is not None,
                                "verdicts": ({v["id"]: v["label"] for v in got["verdicts"]}
                                             if got else None)}, ensure_ascii=False) + "\n")
    cache.set_active_model(None)


# --------------------------------------------------------------------------- #
def qr(r):
    """(recall, precision_all, f1_all) for one judged row."""
    x = B._qratios(r)
    return x[0], x[4], x[5]


def paired(base: dict, new: dict, seed: int = B.BOOT_SEED, draws: int = B.BOOT) -> dict:
    """Mean per-question change new - base over the questions both judged, with
    95% bootstrap intervals over QUESTIONS (as asked) and over films (Table 4's
    cluster), same draws and seed as Table 4."""
    ids = sorted(set(base) & set(new))
    D = np.array([[a - b for a, b in zip(qr(new[i]), qr(base[i]))] for i in ids])
    films = [new[i]["film"] for i in ids]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(draws, len(ids)))
    Bq = D[idx].mean(axis=1)
    fl = sorted(set(films))
    fi = {f: k for k, f in enumerate(fl)}
    S = np.zeros((len(fl), 3)); N = np.zeros(len(fl))
    for d, f in zip(D, films):
        S[fi[f]] += d; N[fi[f]] += 1
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(fl), size=(draws, len(fl)))
    Bf = S[pick].sum(axis=1) / N[pick].sum(axis=1)[:, None]
    out = {"n": len(ids)}
    for k, name in enumerate(("recall", "precision", "f1")):
        out[name] = {"mean": float(D[:, k].mean()),
                     "ci_questions": [float(np.percentile(Bq[:, k], 2.5)),
                                      float(np.percentile(Bq[:, k], 97.5))],
                     "ci_films": [float(np.percentile(Bf[:, k], 2.5)),
                                  float(np.percentile(Bf[:, k], 97.5))]}
    return out


def evidence_meta() -> dict:
    """example_id -> (n cited scenes, span minutes, anchor in cited), exactly as
    tools/build_dataset_stats.py computes Table 1's columns."""
    import evidence as E
    out, idx = {}, {}
    for r in E.load_records():
        f = r["film_id"]
        if f not in idx:
            idx[f] = {s["scene_id"]: (s["t_start"], s["t_end"])
                      for s in json.load(open(REPO / f"data/index/{f}/scenes.json"))}
        cited = [s for s in E.evidence_scenes(r) if s in idx[f]]
        span = (max(idx[f][s][1] for s in cited) - min(idx[f][s][0] for s in cited)) / 60
        out[r["example_id"]] = (len(cited), span, r["anchor"]["scene_id"] in cited)
    return out


def nbin(n):
    return "5+" if n >= 5 else str(n)


def sbin(m):
    return "<5" if m < 5 else "5-15" if m < 15 else "15-45" if m <= 45 else ">45"


NBINS = ("2", "3", "4", "5+")
SBINS = ("<5", "5-15", "15-45", ">45")


def score_group(res, gname, bases, news, model, smoke, corpus, meta) -> None:
    """Score `news` beside each baseline in `bases`, all on ONE question set:
    answered and judged in every new setting AND every baseline present."""
    arms = {}
    for s in news:
        f = answers_path(s, model, smoke)
        if f.exists():
            arms[s] = f
    if not arms:
        return
    bases = [b for b in bases if b == "screenplay"
             or (B.RUNS / FILM_VIDEO_SUB.format(model=model) / "answers.jsonl").exists()]
    rows = {s: perq(f) for s, f in arms.items()}
    for s in list(arms):
        g = sum(1 for r in rows[s] if r.get("g"))
        if g < 0.9 * max(len(rows[s]), 1):
            print(f"  skip {s} {model}: only {g}/{len(rows[s])} judged (judging pending?)")
            del arms[s], rows[s]
    if not arms:
        return
    base_all = {b: perq_setting(b, model, smoke) for b in bases}
    judged = None
    for rr in list(rows.values()) + list(base_all.values()):
        ids = {r["eid"] for r in rr if r.get("g")}
        judged = ids if judged is None else judged & ids
    rows_c, files = {}, {}
    for b in bases:
        rows_c[b] = [r for r in base_all[b] if r["eid"] in judged]
        files[b] = subset_file(answers_path(b, model, smoke), judged,
                               f"{gname}.{b}.{model}.{len(judged)}")
    for s in arms:
        rows_c[s] = [r for r in rows[s] if r["eid"] in judged]
        files[s] = subset_file(arms[s], judged, f"{s}.{model}.{len(judged)}")
        verdict_dump(arms[s], HERE / ("verdicts-smoke" if smoke else "verdicts")
                     / f"{s}.{model}.jsonl")
        fails = arms[s].parent / "failures.jsonl"
        nf = sum(1 for _ in open(fails)) if fails.exists() else 0
        res["counts"][f"{s}|{model}"] = {
            "questions_asked": len(rows[s]) + nf, "answered": len(rows[s]),
            "generation_failures": nf,
            "empty_answers": sum(r["empty"] for r in rows[s]),
            "judge_failures": sum(1 for r in rows[s] if not r.get("g")),
            "in_common_set": len(judged)}
    for s, rr in rows_c.items():
        k = f"{gname}/{s}|{model}"
        lex = L.score_answers(files[s], corpus)
        ans = [json.loads(l).get("answer", "") or "" for l in open(files[s]) if l.strip()]
        q = B.pool_q(rr)
        res["arms"][k] = {
            "group": gname, "setting": s, "model": model, "n": q["n"],
            "RL": lex["rougeL"], "ClmRL": lex["claim_rougeL"],
            "Cov@.5": lex["coverage@0.5"], "Hedge": lex["hedge_rate"],
            "recall": q["recall"], "precision": q["precision_all"], "f1": q["f1_all"],
            "contradiction": q["contradiction"],
            "precision_core": q["precision"], "f1_core": q["f1"],
            "no_position": q["no_position"], "zero_recall": q["zero_recall"],
            "decline_lead_share": sum(Z.leads_with_denial(x) for x in ans) / len(ans),
            "denial_phrase_share": sum(Z.denies_premise(x) for x in ans) / len(ans),
            "empty_share": sum(1 for x in ans if not x.strip()) / len(ans),
            "words_mean": st.mean(len(x.split()) for x in ans),
            "ci": B.boot_ci_q(rr)}
        by = {}
        for qt in QTS:
            sub = [r for r in rr if r["qt"] == qt]
            if sub:
                qq = B.pool_q(sub); ci = B.boot_ci_q(sub)
                by[qt] = {"n": qq["n"], "f1": qq["f1_all"], "f1_ci": ci.get("f1_all"),
                          "recall": qq["recall"], "recall_ci": ci.get("recall")}
        res["by_qtype"][k] = by
        ev = defaultdict(list)
        for r in rr:
            n, sp, _ = meta[r["eid"]]
            rec_q = B._qratios(r)[0]
            for key in (("n", nbin(n), "all"), ("n", nbin(n), r["qt"]),
                        ("span", sbin(sp), "all"), ("span", sbin(sp), r["qt"])):
                ev["|".join(key)].append(rec_q)
        res["by_evidence"][k] = {kk: {"n": len(v), "recall": st.mean(v)} for kk, v in ev.items()}
    for b in bases:
        base = {r["eid"]: r for r in rows_c[b]}
        for s in arms:
            res["paired"][f"{s}|{b}|{model}"] = paired(base, {r["eid"]: r for r in rows_c[s]})


# --------------------------------------------------------------------------- #
def f3(x):
    if x is None:
        return "--"
    s = f"{x:.3f}"
    return s[1:] if s.startswith("0.") else ("-" + s[2:] if s.startswith("-0.") else s)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--models", nargs="+", default=["qwen3.6-35b-a3b", "qwen3.8-27b"])
    p.add_argument("--settings", nargs="+", default=list(SETTINGS))
    a = p.parse_args()
    out_dir = HERE / ("results-smoke" if a.smoke else "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = L.load_core_claims(L.DEFAULT_CLAIMS)
    meta = evidence_meta()
    res = {"arms": {}, "paired": {}, "by_qtype": {}, "by_evidence": {}, "counts": {}}

    for model in a.models:
        for gname, (bases, news) in GROUPS.items():
            score_group(res, gname, bases, [x for x in news if x in a.settings],
                        model, a.smoke, corpus, meta)

    (out_dir / "results.json").write_text(json.dumps(res, indent=1))
    write_tables(res, out_dir)
    print((out_dir / "tables.md").read_text())
    return 0


# --------------------------------------------------------------------------- #
def write_tables(res: dict, out_dir: Path) -> None:
    md, tex = [], []
    order = ["screenplay", "film_video", "cited_scenes_text", "verifier_view_text",
             "cited_scenes_video"]
    gorder = list(GROUPS)
    keys = sorted(res["arms"], key=lambda k: (gorder.index(res["arms"][k]["group"]),
                                              res["arms"][k]["model"],
                                              order.index(res["arms"][k]["setting"])))
    rowlab = lambda x: SETTING_LABEL[x["setting"]] + (
        " [C's questions]" if x["group"] == "video" and x["setting"] in ("screenplay", "film_video") else "")
    md.append("## 1. Table 3 format (question-averaged; Precision/F1 over all kept claims, as in Table 3)\n")
    md.append("| Setting | Model | n | RL | ClmRL | Cov@.5 | Hedge | Recall | Precision | F1 | Contra |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        x = res["arms"][k]
        md.append(f"| {rowlab(x)} | {x['model']} | {x['n']} | " + " | ".join(
            f3(x[c]) for c in ("RL", "ClmRL", "Cov@.5", "Hedge", "recall", "precision", "f1",
                               "contradiction")) + " |")
        tex.append(f"{rowlab(x)} & {M.MODEL_NAMES.get(x['model'], x['model'])} & "
                   + " & ".join(f3(x[c]) for c in ("RL", "ClmRL", "Cov@.5", "Hedge", "recall",
                                                    "precision", "f1", "contradiction")) + r" \\")
    md.append("\n```latex\n" + "\n".join(tex) + "\n```\n")

    md.append("## 2. Paired change vs each baseline, same model (new − baseline; 95% CI: questions / films, 2000 draws, seed 20260916)\n")
    md.append("| Setting | vs | Model | n | ΔRecall | ΔPrecision | ΔF1 |")
    md.append("|---|---|---|---|---|---|---|")
    for k, v in res["paired"].items():
        s, b, m = k.split("|")
        cell = lambda d: (f"{d['mean']:+.3f} [{d['ci_questions'][0]:+.3f}, {d['ci_questions'][1]:+.3f}]"
                          f" / [{d['ci_films'][0]:+.3f}, {d['ci_films'][1]:+.3f}]")
        md.append(f"| {SETTING_LABEL[s]} | {SETTING_LABEL[b]} | {m} | {v['n']} | {cell(v['recall'])} | "
                  f"{cell(v['precision'])} | {cell(v['f1'])} |")

    for meas, lab in (("f1", "F1"), ("recall", "Recall")):
        md.append(f"\n## 3. Per question type, {lab} with 95% film-clustered CI (Table 4 settings)\n")
        md.append("| Setting | Model | " + " | ".join(QTS) + " |")
        md.append("|---|---|" + "---|" * len(QTS))
        for k in keys:
            by = res["by_qtype"][k]; m = res["arms"][k]["model"]
            cells = []
            for qt in QTS:
                d = by.get(qt)
                if not d:
                    cells.append("--"); continue
                ci = d[meas + "_ci"] or [None, None]
                cells.append(f"{f3(d[meas])} [{f3(ci[0])}, {f3(ci[1])}] (n={d['n']})")
            md.append(f"| {rowlab(res['arms'][k])} | {m} | " + " | ".join(cells) + " |")

    md.append("\n## 4. Recall by evidence (question-averaged; n per cell)\n")
    for dim, bins, lab in (("n", NBINS, "number of cited scenes"),
                           ("span", SBINS, "evidence span (minutes)")):
        md.append(f"\n### by {lab}\n")
        md.append("| Setting | Model | type | " + " | ".join(bins) + " |")
        md.append("|---|---|---|" + "---|" * len(bins))
        for k in keys:
            ev = res["by_evidence"][k]; m = res["arms"][k]["model"]
            for qt in ("all",) + QTS:
                cells = []
                for b in bins:
                    d = ev.get(f"{dim}|{b}|{qt}")
                    cells.append(f"{f3(d['recall'])} (n={d['n']})" if d else "-- (n=0)")
                md.append(f"| {rowlab(res['arms'][k])} | {m} | {qt} | " + " | ".join(cells) + " |")

    md.append("\n## 5. Hedging and declining\n")
    md.append("| Setting | Model | Hedge (lexical regex) | Declines anywhere (zeroshot_score.denies_premise) | Leads with a decline (leads_with_denial) | No position on any kept claim | Empty | Words |")
    md.append("|---|---|---|---|---|---|---|---|")
    for k in keys:
        x = res["arms"][k]
        md.append(f"| {rowlab(x)} | {x['model']} | {f3(x['Hedge'])} | "
                  f"{f3(x['denial_phrase_share'])} | {f3(x['decline_lead_share'])} | {f3(x['no_position'])} | "
                  f"{f3(x['empty_share'])} | {x['words_mean']:.1f} |")

    md.append("\n## 7. Counts\n")
    md.append("| Setting | Model | asked | answered | generation failures | empty answers | judge failures | in common set |")
    md.append("|---|---|---|---|---|---|---|---|")
    for k, c in res["counts"].items():
        s, m = k.split("|")
        md.append(f"| {SETTING_LABEL[s]} | {m} | {c['questions_asked']} | {c['answered']} | "
                  f"{c['generation_failures']} | {c['empty_answers']} | {c['judge_failures']} | "
                  f"{c['in_common_set']} |")
    (out_dir / "tables.md").write_text("\n".join(md) + "\n")
    (out_dir / "table3_rows.tex").write_text("\n".join(tex) + "\n")


if __name__ == "__main__":
    sys.exit(main())
