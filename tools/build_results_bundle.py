"""One JSON holding every number the paper reports, for every arm on disk.

    python tools/build_results_bundle.py

Nothing here calls an API. Judge verdicts are replayed from the call cache; an
answer with no cached verdict is simply not counted (``judge.n`` says how many
were). Lexical proxies come from ``lfvqa.dataset.qa.lexical``, the same code
``lfvqa qa.lexical`` runs.

Output: paper_data/results/results_bundle.json

  meta      corpus counts, judge, denominators, build time
  gold      the lexical ceiling, same code over the gold answer
  arms[]    one record per run dir: identity of the arm, context size, lexical
            proxy, Luna judge claim-pooled (judge) and question-averaged
            (judge_q) plus a common question subset, per-question-type judge
            numbers, film-clustered bootstrap CIs, and agent rollout statistics
            where the arm is agentic
  judges    the 2026-09-11 three-judge independence run, per arm and pooled

Two per-arm caches make a re-run cheap: the lexical cache
(paper_data/results/lexical) and the per-question verdict cache
(paper_data/results/perq). Both key on the answers
file's size+mtime, so an arm that has not been re-answered is never recomputed.
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from lfvqa.common import cache                      # noqa: E402
from lfvqa.dataset.qa import claims as C            # noqa: E402
from lfvqa.dataset.qa import lexical as L           # noqa: E402
import results_lib as M                            # noqa: E402

RUNS = REPO / "data" / "runs"
OUT = M.DATA / "results_bundle.json"
PERQ = M.DATA / "perq"
CTX_CACHE = M.DATA / "ctx_tokens.json"
DSTATS = REPO / "paper_data" / "dataset_stats.json"
JI = REPO / "data" / "qa" / "batch-cgrade-terra200-20260911" / "analysis"
LUNA = C.DEFAULT_JUDGE

BOOT = 2000
BOOT_SEED = 20260916

#: Bumped whenever a perq row gains a field, so the cached files are rebuilt
#: instead of silently feeding a pooler a key they do not carry.
#: v2 (2026-09-18) added `ka`, asserted over all kept claims.
PERQ_SCHEMA = "v2"

MODEL_NAMES = {
    "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "gemma-4-26b-a4b-it": "Gemma4-26B-A4B",
    "keye-vl-1-5-8b": "Keye-VL-1.5-8B",
    "internvl3-5-8b": "InternVL3.5-8B",
}
READER = "qwen3.6-35b-a3b"          # the fixed answerer of data/runs/textqa-answerer

QT_NAME = {
    "Q1": "Cohort knowledge split", "Q2": "Realization moment",
    "Q3": "False belief at a threshold", "Q4": "Source attribution",
    "Q5": "First-order ToM", "Q6": "Higher-order ToM",
    "Q7": "Deception detection", "Q8": "Order of discoveries",
    "N1": "Epistemic arc", "N2": "Trust evolution", "N3": "Causal chain",
}

#: run dirs we never report: smoke tests and the retired sweeps
SKIP_FAMILIES = {"_archive", "agent-smoke", "filmqa-smoke"}

#: A family whose <arm> dirs CONTINUE another family's arm of the same name.
#: baseline-filmqa/film.0.2fps…qwen3.6 is the 13 films the filmqa run of that
#: arm never reached, written under the old default run name; it is the same
#: arm and is read as such. Nothing on disk is moved.
MERGE_INTO = {"baseline-filmqa": "filmqa"}

#: Run dirs that are one experiment with another run dir: the whole-film Qwen
#: arm is ONE arm whose three longest films (napoleon, wicked, marty) overflow
#: the context at 0.2 fps and were watched at 0.15 fps instead. Key = the dir
#: that carries the rows, value = the arm it belongs to.
CONTINUES = {
    "filmqa/film.0.15fps.288p.evs00.silent.qwen3.6-35b-a3b":
        "filmqa/film.0.2fps.288p.evs00.silent.qwen3.6-35b-a3b",
    "filmqa/film.0.15fps.288p.evs00.srt.qwen3.6-35b-a3b":
        "filmqa/film.0.2fps.288p.evs00.srt.qwen3.6-35b-a3b",
}
MERGED = M.DATA / "merged"


# --------------------------------------------------------------------------- #
# arm identity
# --------------------------------------------------------------------------- #
def parse_arm(family: str, name: str, first: dict) -> dict:
    """What this arm is, from its directory name and its first answer record."""
    a = {"family": family, "arm_id": name, "run_dir": f"{family}/{name}",
         "granularity": None, "captioner": None, "identity": "-",
         "reel": None}
    if family == "agent-zeroshot":
        # env.uniform.video.<policy>.id-faces.g-<gran>.tm-<tool>.<answerer>.b16+think
        parts = name.split(".")
        gran = next(p[2:] for p in parts if p.startswith("g-"))
        a.update(section="Zero-shot agentic", source="agent",
                 source_label=f"agent · {gran}", granularity=gran,
                 answerer=READER, identity="faces", captioner=None,
                 tool_budget=16, thinking=True)
        return a
    if family == "filmqa":
        # film.0.2fps.288p.evs00.<silent|srt>.<model>
        parts = name.split(".")
        model = ".".join(parts[6:]) if len(parts) > 6 else parts[-1]
        track = parts[5]
        fps = float(parts[1] + "." + parts[2].replace("fps", ""))
        a.update(section="Video-based QA",
                 source="video" if track == "silent" else "video+srt",
                 source_label="whole film" + ("" if track == "silent" else " + srt")
                 + (f" · {fps:g} fps" if fps != 0.2 else ""),
                 answerer=model, captioner=model, identity="-",
                 reel=f"{fps:g} fps · {parts[3]}", fps=fps, height=int(parts[3].rstrip("p")))
        return a
    # textqa-self / textqa-answerer
    src = first.get("source") or name.split(".")[0]
    a.update(section="Text-based QA", source=src, source_label=src,
             answerer=first.get("answer_model") or name.split(".")[-1],
             identity=first.get("identity") or "-")
    if src in ("vlm", "vlm+srt"):
        a["captioner"] = first.get("caption_model")
        a["fps"] = 2.0
    else:
        a["identity"] = "-"
    return a


def label(model: str | None) -> str | None:
    return MODEL_NAMES.get(model, model) if model else None


# --------------------------------------------------------------------------- #
# pass 1 — per-question verdicts, one worker per arm
# --------------------------------------------------------------------------- #
_BY_KEY: dict = {}


def _init_worker():
    global _BY_KEY
    if not _BY_KEY:
        rows = C.load_claims()
        _BY_KEY = {C._join_key(c["film_id"], c["question"]): c
                   for c in rows if not c["retired"]}


HEDGE = getattr(L, "HEDGES", None)


def arm_files(sub: str) -> list:
    """The answers files that make up one arm: its own, then any continuation."""
    files = [RUNS / sub / "answers.jsonl"]
    fam, name = sub.split("/", 1)
    for src, dst in MERGE_INTO.items():
        if dst == fam and (RUNS / src / name / "answers.jsonl").exists():
            files.append(RUNS / src / name / "answers.jsonl")
    for src, dst in CONTINUES.items():
        if dst == sub and (RUNS / src / "answers.jsonl").exists():
            files.append(RUNS / src / "answers.jsonl")
    return files


def merged_answers(sub: str) -> Path:
    """One answers file per arm. An arm held in one run dir is that file; an
    arm spread over several is materialised under DATA/merged, de-duplicated on
    (film, question) with the FIRST file winning, and rewritten only when a
    source file changes — so the lexical and per-question caches, which key on
    a file's size+mtime, keep working unchanged."""
    files = arm_files(sub)
    if len(files) == 1:
        return files[0]
    out = MERGED / sub / "answers.jsonl"
    tag = "+".join(f"{f}:{f.stat().st_size}-{int(f.stat().st_mtime)}" for f in files)
    side = out.with_suffix(".src")
    if out.exists() and side.exists() and side.read_text() == tag:
        return out
    seen, lines, dup = set(), [], 0
    for f in files:
        for ln in f.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            k = C._join_key(r.get("film_id", ""), r.get("question", ""))
            if k in seen:
                dup += 1
                continue
            seen.add(k)
            lines.append(ln)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    side.write_text(tag)
    print(f"  merged {sub}: {len(files)} files -> {len(lines)} rows ({dup} duplicate(s) dropped)",
          flush=True)
    return out


def perq_for(sub: str) -> list:
    """Per-question verdict counts for one arm, cached on its answers file(s)."""
    _init_worker()
    files = [merged_answers(sub)]
    tag = "+".join(f"{f.stat().st_size}-{int(f.stat().st_mtime)}" for f in files) \
        + f"-{C.PJ_FINGERPRINT}-{PERQ_SCHEMA}"
    key = hashlib.sha1(sub.encode()).hexdigest()[:12]
    fp = PERQ / f"{sub.replace('/', '__')}.{key}.json"
    if fp.exists():
        d = json.loads(fp.read_text())
        if d.get("_tag") == tag:
            return d["rows"]

    cache.set_active_model(LUNA)
    out = []
    lines = [ln for f in files for ln in f.read_text().splitlines()]
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        rec = _BY_KEY.get(C._join_key(row.get("film_id", ""), row.get("question", "")))
        if rec is None:
            continue
        kept = C.kept_claims(rec)
        if not kept:
            continue
        ans = row.get("answer", "") or ""
        r = {"eid": rec["example_id"], "film": row.get("film_id", ""),
             "qt": rec.get("q_type") or row.get("q_type"),
             "nc": len(C.core_ids(rec)), "nk": len(kept),
             "words": len(ans.split()), "empty": int(not ans.strip()),
             "chars": row.get("transcript_chars") or 0,
             "vtok": row.get("visual_tokens") or 0,
             "calls": row.get("n_tool_calls"), "steps": row.get("n_steps"),
             "errs": row.get("n_errors"), "stop": row.get("stop_reason"),
             "secs": row.get("elapsed_s"), "tools": row.get("tools_used")}
        got = cache.get_cached_response(M.grade_key(rec, ans, LUNA))
        if got is None:
            r["g"] = 0
        else:
            valid = {c["id"] for c in kept}
            v = {x["id"]: x["label"] for x in got["verdicts"] if x["id"] in valid}
            core = C.core_ids(rec)
            r["g"] = 1
            r["a"] = sum(1 for c in core if v.get(c) == "asserted")
            r["cc"] = sum(1 for c in core if v.get(c) == "contradicted")
            # Over ALL kept claims, context included. `ka`/`kc` are what the
            # broadened precision needs: a context claim the answer asserted is
            # a claim it got right, and one it contradicted is a claim it got
            # wrong, and the core-only precision can see neither.
            r["ka"] = sum(1 for x in v.values() if x == "asserted")
            r["kc"] = sum(1 for x in v.values() if x == "contradicted")
        out.append(r)
    cache.set_active_model(None)
    PERQ.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps({"_tag": tag, "_arm": sub, "rows": out}))
    return out


def lexical_merged(sub: str, corpus) -> dict:
    """The lexical proxy over the arm's (merged, de-duplicated) answers file."""
    return M.lexical_for(merged_answers(sub), corpus)


def lexical_ci(sub: str, corpus) -> dict:
    """Film-clustered 95% intervals for the arm's lexical columns, over the
    per-answer rows results_lib.lexical_perq_for keeps (film, rougeL,
    claim_rougeL, covered@0.5, covered@0.7, core_claims). Same resampling as
    boot_ci: films with replacement, BOOT draws, so the lexical columns carry
    the interval the judge columns do."""
    import numpy as np
    rows = M.lexical_perq_for(merged_answers(sub), corpus)
    if not rows:
        return {}
    tot = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0])
    for film, rl, crl, c5, c7, nc in rows:
        t = tot[film]
        t[0] += rl; t[1] += crl; t[2] += c5; t[3] += c7; t[4] += nc; t[5] += 1
    Mx = np.array([tot[f] for f in sorted(tot)], dtype=float)
    k = len(Mx)
    if k < 2:
        return {}
    rng = np.random.default_rng(BOOT_SEED)
    S = Mx[rng.integers(0, k, size=(BOOT, k))].sum(axis=1)
    n = S[:, 5]; core = S[:, 4]
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    safe = lambda a, b: np.divide(a, b, out=np.zeros_like(a), where=b > 0)  # noqa: E731
    return {"n_films": k, "draws": BOOT,
            "rougeL": q(safe(S[:, 0], n)), "claim_rougeL": q(safe(S[:, 1], n)),
            "coverage@0.5": q(safe(S[:, 2], core)), "coverage@0.7": q(safe(S[:, 3], core))}


# --------------------------------------------------------------------------- #
# pooling
# --------------------------------------------------------------------------- #
def pool(rows: list) -> dict:
    """Micro-pooled over claims, exactly as ``lfvqa qa.claims --grade`` reports:
    recall/precision/F1 over CORE claims, contradiction over ALL kept claims.
    Never a mean of per-answer ratios — that weights a one-claim question like
    a six-claim one."""
    sel = [r for r in rows if r.get("g")]
    if not sel:
        return {"n": 0}
    nc = sum(r["nc"] for r in sel)
    nk = sum(r["nk"] for r in sel)
    a = sum(r["a"] for r in sel)
    cc = sum(r["cc"] for r in sel)
    kc = sum(r["kc"] for r in sel)
    ka = sum(r.get("ka", 0) for r in sel)
    rec = a / nc if nc else 0.0
    att = a + cc
    prec = a / att if att else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    # The broadened precision: of every claim the answer took a position on,
    # CONTEXT claims included, how many did it get right? The core-only
    # precision above can neither credit a context claim stated correctly nor
    # charge one stated wrongly -- a context contradiction shows up only in the
    # contradiction column. Recall stays core-only in both, because a context
    # claim is not content the question requires (see qa/claims.py).
    att_all = ka + kc
    prec_all = ka / att_all if att_all else 0.0
    f1_all = (2 * prec_all * rec / (prec_all + rec)) if (prec_all + rec) else 0.0
    full = sum(1 for r in sel if r["nc"] and r["a"] == r["nc"])
    zero = sum(1 for r in sel if r["a"] == 0)
    return {"n": len(sel), "n_core_claims": nc, "n_kept_claims": nk,
            "asserted": a, "core_contradicted": cc,
            "kept_asserted": ka, "kept_contradicted": kc,
            "attempted": att, "attempted_all": att_all,
            "recall": rec, "precision": prec, "f1": f1,
            "precision_all": prec_all, "f1_all": f1_all,
            "contradiction": kc / nk if nk else 0.0,
            "fully_covered": full / len(sel), "zero_recall": zero / len(sel)}


def pool_q(rows: list) -> dict:
    """Macro-averaged over QUESTIONS: score each answer on its own claim set,
    then take the unweighted mean of those per-question ratios. The companion
    to ``pool``, which pools every claim in the corpus into one fraction.

    The two answer different questions. ``pool`` asks "of all the core content
    the corpus requires, how much did this arm state?", so a six-claim question
    counts six times a one-claim one. ``pool_q`` asks "on the average question,
    how much did it state?", so every question counts once. Arm ORDERING is
    near-identical under both (Spearman rho >= .997 on recall and F1); the
    LEVELS are not, because the two denominators weight the corpus differently:
    one-claim questions are 35% of the questions but 14% of the claims, and they
    are the easiest, so macro recall runs above micro recall.

    **Macro precision is not the micro precision's twin.** Per-question
    precision is 0 whenever the answer takes a position on none of that
    question's core claims (``score_prf``'s convention), and that happens on
    20-99% of questions depending on the arm. Averaged over questions it
    therefore measures how often an arm answers at all, not how right it is
    when it does. It is reported for symmetry with the claim-level table and
    must be read as such.
    """
    sel = [r for r in rows if r.get("g")]
    if not sel:
        return {"n": 0}
    per = [_qratios(r) for r in sel]
    n = len(per)
    m = lambda i: sum(p[i] for p in per) / n                       # noqa: E731
    full = sum(1 for r in sel if r["nc"] and r["a"] == r["nc"])
    zero = sum(1 for r in sel if r["a"] == 0)
    return {"n": n,
            "n_core_claims": sum(r["nc"] for r in sel),
            "n_kept_claims": sum(r["nk"] for r in sel),
            "asserted": sum(r["a"] for r in sel),
            "core_contradicted": sum(r["cc"] for r in sel),
            "kept_asserted": sum(r.get("ka", 0) for r in sel),
            "kept_contradicted": sum(r["kc"] for r in sel),
            "recall": m(0), "precision": m(1), "f1": m(2),
            "contradiction": m(3),
            "precision_all": m(4), "f1_all": m(5),
            # How much of each precision column is really an answering rate:
            # the share of questions whose per-question precision is forced to
            # 0 because the answer took a position on nothing in scope.
            # Widening the scope to context claims shrinks it, which is the
            # honest argument for the all-claim column at this averaging.
            "no_position": sum(1 for r in sel if r["a"] + r["cc"] == 0) / n,
            "no_position_all": sum(1 for r in sel
                                   if r.get("ka", 0) + r["kc"] == 0) / n,
            "fully_covered": full / n, "zero_recall": zero / n}


def _qratios(r: dict) -> tuple:
    """(recall, precision, f1, contradiction, precision_all, f1_all) for ONE
    answer, on its own claims.

    The first four follow ``lfvqa.dataset.qa.claims.score_prf`` / ``score``
    exactly, so a question-level mean of them equals a mean of the per-question
    fields those write into ``claim_grades.jsonl``. The last two use the
    broadened precision, over every kept claim rather than the core alone."""
    rec = r["a"] / r["nc"] if r["nc"] else 0.0
    att = r["a"] + r["cc"]
    prec = r["a"] / att if att else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    con = r["kc"] / r["nk"] if r["nk"] else 0.0
    att_all = r.get("ka", 0) + r["kc"]
    prec_all = r.get("ka", 0) / att_all if att_all else 0.0
    f1_all = (2 * prec_all * rec / (prec_all + rec)) if (prec_all + rec) else 0.0
    return rec, prec, f1, con, prec_all, f1_all


def boot_ci_q(rows: list) -> dict:
    """95% CIs for ``pool_q``, resampling whole FILMS -- the same cluster
    ``boot_ci`` uses, so the two tables' intervals are comparable.

    A film is summed to (sum of per-question ratios, question count) first, so a
    draw's macro average is the ratio of those sums: exactly the mean over every
    question in the drawn films."""
    import numpy as np

    sel = [r for r in rows if r.get("g")]
    tot = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0])
    for r in sel:
        t = tot[r["film"]]
        for i, v in enumerate(_qratios(r)):
            t[i] += v
        t[6] += 1
    if len(tot) < 2:
        return {}
    Mx = np.array([tot[f] for f in sorted(tot)], dtype=float)
    k = len(Mx)
    rng = np.random.default_rng(BOOT_SEED)
    S = Mx[rng.integers(0, k, size=(BOOT, k))].sum(axis=1)
    n = S[:, 6]
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    safe = lambda a: np.divide(a, n, out=np.zeros_like(a), where=n > 0)  # noqa: E731
    return {"n_films": k, "draws": BOOT,
            "recall": q(safe(S[:, 0])), "precision": q(safe(S[:, 1])),
            "f1": q(safe(S[:, 2])), "contradiction": q(safe(S[:, 3])),
            "precision_all": q(safe(S[:, 4])), "f1_all": q(safe(S[:, 5]))}


def boot_ci(rows: list) -> dict:
    """95% CIs, resampling whole FILMS with replacement. Films are the
    conservative cluster: a per-claim interval would understate the spread,
    because core claims sit in a few (film, scene) groups.

    Each film is summed to one five-tuple first, so a draw is a sum over films
    rather than over every question in them; the resampling itself is one numpy
    gather, which is what makes a per-question-type interval affordable (52 arms
    x 12 cells is 624 of these)."""
    import numpy as np

    sel = [r for r in rows if r.get("g")]
    tot = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    for r in sel:
        t = tot[r["film"]]
        t[0] += r["nc"]; t[1] += r["nk"]
        t[2] += r["a"]; t[3] += r["cc"]; t[4] += r["kc"]
        t[5] += r.get("ka", 0)
    if len(tot) < 2:
        return {}
    M = np.array([tot[f] for f in sorted(tot)], dtype=np.int64)
    k = len(M)
    rng = np.random.default_rng(BOOT_SEED)
    S = M[rng.integers(0, k, size=(BOOT, k))].sum(axis=1)
    nc, nk, a, cc, kc, ka = (S[:, i].astype(float) for i in range(6))
    rec = np.divide(a, nc, out=np.zeros_like(a), where=nc > 0)
    att = a + cc
    prec = np.divide(a, att, out=np.zeros_like(a), where=att > 0)
    den = prec + rec
    f1 = np.divide(2 * prec * rec, den, out=np.zeros_like(a), where=den > 0)
    att_all = ka + kc
    prec_all = np.divide(ka, att_all, out=np.zeros_like(a), where=att_all > 0)
    den_all = prec_all + rec
    f1_all = np.divide(2 * prec_all * rec, den_all,
                       out=np.zeros_like(a), where=den_all > 0)
    con = np.divide(kc, nk, out=np.zeros_like(a), where=nk > 0)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"n_films": k, "draws": BOOT,
            "recall": q(rec), "precision": q(prec), "f1": q(f1),
            "precision_all": q(prec_all), "f1_all": q(f1_all),
            "contradiction": q(con)}


# --------------------------------------------------------------------------- #
# context size — tiktoken over the exact transcript each arm was handed
# --------------------------------------------------------------------------- #
def ctx_tokens(arm_meta: dict, rows: list, store: dict) -> dict:
    """Mean context tokens per question. The transcript is per (arm, film) and
    every question of that film shares it, so weight by questions per film."""
    from lfvqa.baselines.arms import Arm
    from lfvqa.baselines.textqa import transcript
    from lfvqa.common.openai.batch import count_tokens

    if arm_meta["family"] == "agent-zeroshot":
        return {"ctx_tokens": None, "ctx_chars": None,
                "note": "an agent has no fixed context: it grows turn by turn"}
    per_film = Counter(r["film"] for r in rows)
    chars = {}
    for r in rows:
        chars.setdefault(r["film"], r["chars"])
    if arm_meta["family"] == "filmqa":
        # the context is the reel; transcript_chars is only the appended srt
        tot_c = sum(per_film[f] * chars.get(f, 0) for f in per_film)
        vt = [r["vtok"] for r in rows if r["vtok"]]
        return {"ctx_tokens": (statistics.mean(vt) if vt else None),
                "ctx_chars": tot_c / sum(per_film.values()) if per_film else None,
                "note": "visual tokens for the reel; ctx_chars is the appended srt"}
    spec = dict(source=arm_meta["source"])
    if arm_meta["captioner"]:
        spec["captioner"] = arm_meta["captioner"]
        spec["identity"] = arm_meta["identity"]
    arm = Arm(**spec)
    tid = arm.transcript_id
    tot_t = tot_c = n = 0
    for film, nq in per_film.items():
        k = f"{tid}|{film}"
        if k not in store:
            try:
                txt = transcript.build(film, arm)
            except SystemExit:
                continue
            store[k] = [count_tokens(txt), len(txt)]
        t, c = store[k]
        tot_t += nq * t
        tot_c += nq * c
        n += nq
    return {"ctx_tokens": tot_t / n if n else None,
            "ctx_chars": tot_c / n if n else None}


# --------------------------------------------------------------------------- #
# agent rollout statistics
# --------------------------------------------------------------------------- #
def agent_stats(rows: list, budget: int = 16) -> dict:
    calls = [r["calls"] for r in rows if r["calls"] is not None]
    if not calls:
        return {}
    secs = [r["secs"] for r in rows if r["secs"] is not None]
    errs = [r["errs"] for r in rows if r["errs"] is not None]
    stops = Counter(r["stop"] for r in rows if r["stop"])
    tools = Counter()
    for r in rows:
        for t in (r["tools"] or []):
            tools[t] += 1
    return {"mean_tool_calls": statistics.mean(calls),
            "median_tool_calls": statistics.median(calls),
            "pct_at_budget": sum(1 for c in calls if c >= budget) / len(calls),
            "mean_errors": statistics.mean(errs) if errs else None,
            "pct_with_error": sum(1 for e in errs if e) / len(errs) if errs else None,
            "mean_elapsed_s": statistics.mean(secs) if secs else None,
            "stop_reasons": dict(stops.most_common()),
            "tool_use_rate": {k: v / len(rows) for k, v in tools.most_common()}}


# --------------------------------------------------------------------------- #
# per-type distributions the page draws that the paper's stats file dropped
# --------------------------------------------------------------------------- #
CORE_BINS = [("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4–5", 4, 5), ("6+", 6, 99)]


def per_type_extras(live: list) -> dict:
    """Core-claim bins, anchor quintiles, wide-and-deep share, words per claim
    and anchor length per question type. Runtime per film comes from the
    paper's dataset_stats.json when present, else the scene index."""
    from lfvqa import paths
    rt = {}
    if DSTATS.exists():
        pf = json.loads(DSTATS.read_text()).get("per_film") or {}
        rt = {f: v["runtime_min"] * 60 for f, v in pf.items() if v.get("runtime_min")}
    scenes = {}
    for f in {c["film_id"] for c in live}:
        p = Path(paths.INDEX_DIR) / f / "scenes.json"
        if p.exists():
            sc = json.loads(p.read_text())
            scenes[f] = {x["scene_id"]: (x["t_start"], x["t_end"]) for x in sc}
            rt.setdefault(f, max(t for _, t in scenes[f].values()))
    byq = defaultdict(list)
    for c in live:
        f = c["film_id"]; a = c["anchor"]; core = len(C.core_ids(c))
        pos = a["t_start"] / rt[f] if rt.get(f) else None
        cited = [x for x in (c.get("script_gate") or {}).get("scenes", []) if x in scenes.get(f, {})]
        span = (max(scenes[f][x][1] for x in cited) - min(scenes[f][x][0] for x in cited)) if cited else None
        kept = C.kept_claims(c)
        byq[c["q_type"]].append({
            "core": core, "pos": pos,
            "span_pct": span / rt[f] if (span is not None and rt.get(f)) else None,
            "claim_words": (sum(len(k["claim"].split()) for k in kept) / len(kept)) if kept else None,
            "anchor_min": (a["t_end"] - a["t_start"]) / 60})
    out = {}
    for qt, rs in byq.items():
        n = len(rs)
        out[qt] = {
            "core_bins": {lab: sum(1 for r in rs if lo <= r["core"] <= hi) / n for lab, lo, hi in CORE_BINS},
            "quint": {str(k): sum(1 for r in rs if r["pos"] is not None and min(4, int(5 * r["pos"])) == k) / n for k in range(5)},
            "wide_and_deep": sum(1 for r in rs if (r["span_pct"] or 0) >= 0.25 and r["core"] >= 3) / n,
            "claim_words": statistics.mean(r["claim_words"] for r in rs if r["claim_words"] is not None),
            "anchor_min": statistics.mean(r["anchor_min"] for r in rs)}
    out["_core_bins"] = [b[0] for b in CORE_BINS]
    return out


# --------------------------------------------------------------------------- #
# the judge-independence run
# --------------------------------------------------------------------------- #
def judge_bundle() -> dict:
    def j(name):
        p = JI / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else None

    lt, lg, tg, m3 = j("compare_luna_terra"), j("compare_luna_gemini"), \
        j("compare_terra_gemini"), j("majority3")
    ag = j("judge_agreement")
    per_arm = {}
    for pair, ref, oth in ((lt, "luna", "terra"), (lg, "luna", "gemini"),
                           (tg, "terra", "gemini")):
        if not pair:
            continue
        for arm, d in pair["arms"].items():
            per_arm.setdefault(arm, {})
            for who in (ref, oth):
                if who in d:
                    per_arm[arm][who] = d[who]
    if m3:
        for arm, d in m3["arms"].items():
            per_arm.setdefault(arm, {})["majority"] = d
    return {
        "what": ("2026-09-11: the SAME 200 questions x 33 arms graded by three "
                 "judges on the SAME answers. gpt-5.6-luna (effort medium), "
                 "gpt-5.6-terra (low), gemini-3.8-flash (thinkingLevel low, "
                 "temp 0). Terra $7.61, Gemini $5.24; Luna replayed free from "
                 "the 09-10 cache."),
        "n_arms": 33, "n_questions": 200,
        "per_arm": per_arm,
        "pairs": {"luna-terra": lt, "luna-gemini": lg, "terra-gemini": tg},
        "majority3": {k: v for k, v in (m3 or {}).items() if k != "arms"},
        "agreement": ag,
    }


# --------------------------------------------------------------------------- #
def main() -> None:
    t0 = time.time()
    subs = []
    for fam_dir in sorted(RUNS.iterdir()):
        if not fam_dir.is_dir() or fam_dir.name in SKIP_FAMILIES \
                or fam_dir.name in MERGE_INTO:
            continue
        for d in sorted(fam_dir.iterdir()):
            sub = f"{fam_dir.name}/{d.name}"
            if (d / "answers.jsonl").exists() and sub not in CONTINUES:
                subs.append(sub)
    print(f"{len(subs)} arms on disk")

    print("lexical proxy ...", flush=True)
    # single-file arms fill the cache in parallel; merged arms are scored on
    # their materialised file when the arm is built
    M.precompute_lexical([sub for sub in subs if len(arm_files(sub)) == 1],
                         workers=min(10, os.cpu_count() or 1))
    corpus = L.load_core_claims(L.DEFAULT_CLAIMS)
    gold = L.gold_row(corpus)

    print("judge replay ...", flush=True)
    perq = {}
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 1)) as pool_:
        for sub, rows in zip(subs, pool_.map(perq_for, subs)):
            perq[sub] = rows
            print(f"  {sub}: {len(rows)} q, {sum(r['g'] for r in rows)} graded",
                  flush=True)

    # the common question set: every example_id graded on EVERY arm. Reported
    # beside each arm's own coverage so rows with different denominators still
    # compare.
    graded_sets = [set(r["eid"] for r in rows if r["g"]) for rows in perq.values()]
    common = set.intersection(*graded_sets) if graded_sets else set()
    print(f"common graded subset: {len(common)} questions")

    store = json.loads(CTX_CACHE.read_text()) if CTX_CACHE.exists() else {}
    arms = []
    for sub in subs:
        fam, name = sub.split("/", 1)
        rows = perq[sub]
        if not rows:
            continue
        first = json.loads((RUNS / sub / "answers.jsonl").read_text()
                           .splitlines()[0])
        a = parse_arm(fam, name, first)
        a["answerer_label"] = label(a["answerer"])
        a["captioner_label"] = label(a.get("captioner"))
        a["self_paired"] = (a.get("captioner") in (None, a["answerer"]))
        a["fixed_reader"] = (a["answerer"] == READER)
        extra = [str(f.relative_to(RUNS)) for f in arm_files(sub)[1:]]
        if extra:
            a["continued_by"] = extra
            if any("0.15fps" in e for e in extra):
                a["reel"] = (a.get("reel") or "") + " · 3 longest films at 0.15 fps"
        a["n_answers"] = len(rows)
        a["n_films"] = len({r["film"] for r in rows})
        a["n_empty"] = sum(r["empty"] for r in rows)
        a["words"] = statistics.mean([r["words"] for r in rows])
        a.update(ctx_tokens(a, rows, store))
        a["lexical"] = lexical_merged(sub, corpus)
        a["lexical"]["ci"] = lexical_ci(sub, corpus)
        a["judge"] = pool(rows)
        a["judge"]["ci"] = boot_ci(rows)
        # The same verdicts averaged per question instead of per claim. Kept
        # beside `judge`, never instead of it: the paper reports both tables and
        # the point is that they agree on the ordering.
        a["judge_q"] = pool_q(rows)
        a["judge_q"]["ci"] = boot_ci_q(rows)
        a["judge_common"] = pool([r for r in rows if r["eid"] in common])
        a["by_qtype"] = {}
        byq = defaultdict(list)
        for r in rows:
            byq[r["qt"]].append(r)
        for qt, rr in sorted(byq.items()):
            if qt:
                a["by_qtype"][qt] = pool(rr)
                # Per-type intervals are what make the type matrix readable: on
                # 66-1,463 questions a 3-point gap between two arms often is not
                # one, and only the interval says so.
                a["by_qtype"][qt]["ci"] = boot_ci(rr)
                a["by_qtype"][qt]["q"] = pool_q(rr)
                a["by_qtype"][qt]["q"]["ci"] = boot_ci_q(rr)
        st = agent_stats(rows)
        if st:
            a["agent"] = st
        arms.append(a)
        print(f"  built {sub}", flush=True)

    CTX_CACHE.parent.mkdir(parents=True, exist_ok=True)
    CTX_CACHE.write_text(json.dumps(store))

    arms.sort(key=lambda a: -(a["judge"].get("f1") or -1))
    claims_rows = C.load_claims()
    live = [c for c in claims_rows if not c["retired"]]
    qtype_extras = per_type_extras(live)
    bundle = {
        "meta": {
            "built": time.strftime("%Y-%m-%d %H:%M"),
            "judge": LUNA,
            "judge_effort": "medium",
            "n_live_questions": len(live),
            "n_films": len({c["film_id"] for c in live}),
            "n_core_claims": sum(len(C.core_ids(c)) for c in live),
            "n_kept_claims": sum(len(C.kept_claims(c)) for c in live),
            "n_common_graded": len(common),
            "qtype_names": QT_NAME,
            "qtype_extras": qtype_extras,
            "qtype_n": dict(Counter(c.get("q_type") for c in live
                                    if c.get("q_type"))),
            "qtype_core": {
                qt: sum(len(C.core_ids(c)) for c in live if c.get("q_type") == qt)
                for qt in QT_NAME},
            "model_names": MODEL_NAMES,
            "fixed_reader": READER,
            "note": ("arms[].judge is micro-pooled over CLAIMS: recall / "
                     "precision / F1 over CORE claims, contradiction over ALL "
                     "kept claims. arms[].judge_q is the same verdicts "
                     "macro-averaged over QUESTIONS -- every question counts "
                     "once, whatever its claim count; its precision is 0 on a "
                     "question the answer took no position on, so read it as "
                     "an answering rate, not as judge.precision's twin. "
                     "Lexical columns cover every answer the arm produced; "
                     "judge columns cover judge.n of them. Both CIs resample "
                     "whole films. Both blocks also carry precision_all / "
                     "f1_all: the same recall, but precision over EVERY kept "
                     "claim (core and context) rather than the core alone, so "
                     "a context claim stated correctly counts and one stated "
                     "wrongly is charged."),
            "seconds": round(time.time() - t0, 1),
        },
        "gold": gold,
        "arms": arms,
        "judges": judge_bundle(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(bundle, indent=1))
    mb = OUT.stat().st_size / 1e6
    print(f"\n{OUT.relative_to(REPO)}  {len(arms)} arms  {mb:.1f} MB  "
          f"{bundle['meta']['seconds']}s")
    for a in arms[:12]:
        j = a["judge"]
        print(f"  {100 * j['f1']:5.1f} F1  {100 * j['recall']:5.1f} R  "
              f"{100 * j['precision']:5.1f} P  n={j['n']:5d}  {a['run_dir']}")


if __name__ == "__main__":
    main()
