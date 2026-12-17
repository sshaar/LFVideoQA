"""Build every prompt offline (no model): leak check, scene resolution, input stats.

    python experiments/evidence_given/prep.py

Writes inputs/input_stats.jsonl (one row per question x setting, plus the
Screenplay arm's per-film context size) and inputs/prep_report.json. Exits
non-zero if any prompt leaks rubric / reference-answer text or any evidence
scene id does not resolve to screenplay text.

Also re-derives the verifier's full-text scene list for the smoke questions with
scriptgate.scene_ids_for + render_evidence and compares it with the stored
script_gate.scenes, to confirm the stored list is that function's output.
"""
from __future__ import annotations

import glob
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence as E                                        # noqa: E402

from lfvqa.baselines.textqa import transcript                  # noqa: E402
from lfvqa.common.openai.batch import count_tokens            # noqa: E402
from lfvqa.dataset.qa import scriptgate as G                  # noqa: E402

OUT = E.HERE / "inputs"


def verifier_recheck(recs, ids):
    """Stored script_gate.scenes vs a fresh scene_ids_for + render_evidence."""
    from lfvqa.dataset.qa.rubric import basis_for
    drafts = {}
    files = sorted(glob.glob(str(E.REPO / "data/qa/drafts/curated*.jsonl"))
                   + glob.glob(str(E.REPO / "data/qa/_archive/**/curated*.jsonl"),
                               recursive=True))
    for f in files:
        for l in open(f):
            d = json.loads(l)
            drafts.setdefault(d["example_id"], d)
    out = []
    for r in recs:
        if r["example_id"] not in ids:
            continue
        film = G._film(r["film_id"])
        anchor = r["anchor"]["scene_id"]
        basis = None
        if r["q_type"] in ("Q2", "N3", "Q3"):
            try:
                basis = basis_for(r["film_id"], r["q_type"], r.get("holder"), anchor)
            except Exception:
                basis = None
        sids, why = G.scene_ids_for(r, drafts.get(r["example_id"]), film, basis)
        _, _, shown = G.render_evidence(r["film_id"], sids, why, anchor)
        out.append({"example_id": r["example_id"], "match": shown == E.evidence_scenes(r),
                    "stored": E.evidence_scenes(r), "recomputed": shown})
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    recs = E.load_records()
    smoke = E.smoke_ids(recs)
    (OUT / "smoke_ids.json").write_text(json.dumps(smoke, indent=1))

    rows, leaks, unresolved, in_source = [], [], [], []
    for r in recs:
        for s in E.SETTINGS:
            try:
                system, user, stt = E.build_prompt(r, s)
            except KeyError as exc:
                unresolved.append(str(exc))
                continue
            hit = E.leak_check(r, system + "\n" + user)
            if hit:
                leaks.append({"example_id": r["example_id"], "setting": s, "hits": hit})
            raw = E.leak_check(r, system + "\n" + user, allow_source=False)
            if raw:
                in_source.append({"example_id": r["example_id"], "setting": s, "hits": raw})
            doc = user.split("\n\nQUESTION:\n")[0]
            rows.append({"example_id": r["example_id"], "film_id": r["film_id"],
                         "q_type": r["q_type"], "setting": s,
                         "ctx_tokens": count_tokens(doc), "prompt_tokens":
                         count_tokens(system) + count_tokens(user),
                         "n_full": stt["n_full"], "n_summary": stt["n_summary"],
                         "anchor_in_full": stt["anchor_in_full"],
                         "full_scenes": stt["full_scenes"]})
    # the Screenplay arm's context, per film (same counter as the bundle's ctx_tokens)
    film_tok = {}
    for f in sorted({r["film_id"] for r in recs}):
        film_tok[f] = count_tokens(transcript.render_script(f))
    for r in recs:
        rows.append({"example_id": r["example_id"], "film_id": r["film_id"],
                     "q_type": r["q_type"], "setting": "screenplay",
                     "ctx_tokens": film_tok[r["film_id"]], "anchor_in_full": True})
    with open(OUT / "input_stats.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")

    rep = {"n_questions": len(recs), "n_leaks": len(leaks), "leaks": leaks[:50],
           "n_unresolved": len(unresolved),
           "n_rubric_strings_found_verbatim_in_screenplay_text": len(in_source),
           "rubric_strings_found_verbatim_in_screenplay_text": in_source, "unresolved": unresolved[:50],
           "settings": {}}
    for s in ("screenplay",) + E.SETTINGS:
        xs = [x for x in rows if x["setting"] == s]
        t = [x["ctx_tokens"] for x in xs]
        rep["settings"][s] = {
            "n": len(xs), "ctx_tokens_mean": st.mean(t), "ctx_tokens_median": st.median(t),
            "ctx_tokens_max": max(t),
            "anchor_in_full_share": sum(x["anchor_in_full"] for x in xs) / len(xs)}
        if s != "screenplay":
            rep["settings"][s]["n_full_mean"] = st.mean(x["n_full"] for x in xs)
            rep["settings"][s]["n_summary_mean"] = st.mean(x["n_summary"] for x in xs)
    # share of questions whose evidence set is only the anchor +-1 window
    win_only = 0
    for r in recs:
        k = int(r["anchor"]["scene_id"][2:])
        win = {f"s_{j:03d}" for j in (k - 1, k, k + 1)}
        win_only += set(E.evidence_scenes(r)) <= win
    rep["evidence_is_anchor_window_only_share"] = win_only / len(recs)
    rc = verifier_recheck(recs, set(smoke))
    rep["verifier_recheck"] = {"n": len(rc), "match": sum(x["match"] for x in rc),
                               "mismatches": [x for x in rc if not x["match"]]}
    (OUT / "prep_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("leaks", "unresolved", "rubric_strings_found_verbatim_in_screenplay_text", "verifier_recheck")},
                     indent=1)[:4000])
    return 1 if (leaks or unresolved) else 0


if __name__ == "__main__":
    sys.exit(main())
