"""Render the self-paired results tables for the ICLR paper from the bundle.

    python tools/build_results_table.py

Reads  paper_data/results/results_bundle.json  (tools/build_results_bundle.py)
Writes iclr2027/tables/A.self-paired.tex            claim-level averaging
       iclr2027/tables/A.self-paired-question.tex   question-level averaging

Rows: every self-paired arm — the answerer is the model that produced its own
context (textqa-self, filmqa, agent-zeroshot). Sections: text-based (screenplay,
its summary, subtitles), video-based (self-written captions, the whole film),
agentic (the three tiers). Columns: ROUGE-L vs the gold prose, per-claim
ROUGE-L, Cov@.5, and the judge's recall / precision / F1 / contradiction.
Every cell is a fraction printed to three decimals with no leading zero.
Numbers come from the bundle only; never edit the .tex by hand.

Two tables, one set of verdicts
-------------------------------
The judge's verdicts are per CLAIM. The two tables differ only in how those
verdicts are averaged up, and the lexical block is identical in both:

``A.self-paired.tex``           every claim in the corpus pooled into one
                                fraction (``arms[].judge``), so a six-claim
                                question weighs six times a one-claim one
``A.self-paired-question.tex``  each answer scored on its own claim set, then
                                the unweighted mean over questions
                                (``arms[].judge_q``)

They agree on the ordering — Spearman rho >= .997 on recall and F1, largest
rank shift 3 of 52 — which is the point of printing both. What they do not
agree on is the level, and the question-level PRECISION column is not the
claim-level one's twin: a question the answer took no position on scores 0,
and that happens on 20-99% of questions depending on the arm, so read that
column as an answering rate. The caption says so.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUNDLE = REPO / "paper_data" / "results" / "results_bundle.json"
OUT = REPO / "iclr2027" / "tables" / "A.self-paired.tex"

SELF_FAMILIES = ("textqa-self", "filmqa", "agent-zeroshot")
MODEL_ORDER = ["qwen3.6-35b-a3b", "qwen3.8-27b", "gemma-4-26b-a4b-it",
               "keye-vl-1-5-8b", "internvl3-5-8b"]
IDENT_ORDER = {"-": 0, "none": 1, "faces": 2}
GRAN_ORDER = {"gold": 0, "fast": 1, "regular": 2}
GRAN_LABEL = {"gold": "oracle", "fast": "fast", "regular": "regular"}

#: (section title, [(source, row label)])
SECTIONS = [
    ("Text-based", [("script", "Screenplay"),
                    ("srt", "Subtitles"),
                    ("vlm", "Video Captioning"),
                    # a newline in a label is a line break in the rendered
                    # cell: the Source column is an `l` column, so it has
                    # natural width and never wraps on its own
                    ("vlm+srt", "Video Captioning\n+ Subtitles")]),
    ("Video-based", [("video", "Video w/o Audio"),
                     ("video+srt", "Video w/o Audio + Subtitles")]),
    ("Agentic", [("agent", None)]),
]
NCOL = 10
#: the row colour for each section's best-F1 arm (open-color blue-1)
#: cell heat: in every column only the TOP_K rows are shaded, on a linear ramp
#: from the k-th best (HEAT_MIN %) to the best (HEAT_MAX % of the heat colour);
#: contradiction ranks the other way
HEAT = "tabblue"
HEAT_HEX = "4C8BF5"
#: the "offence" columns (hedging, contradiction) shade their WORST rows in red
BAD = "tabred"
BAD_HEX = "E8453C"
TOP_K = 5
#: shade by RANK, not by value: the ramp steps are fixed so first, second and
#: third stay distinguishable even when their values are close
STEPS = [70, 50, 34, 21, 10]     # first ... fifth, % of the colour
#: maker logo macro per model; the macros are defined at the top of the .tex
#: from iclr2027/figures/logos/*.png, the makers' Hugging Face avatars
LOGO = {"qwen3.6-35b-a3b": "qwen", "qwen3.8-27b": "qwen",
        "gemma-4-26b-a4b-it": "google", "keye-vl-1-5-8b": "kwai",
        "internvl3-5-8b": "opengvlab"}
COLW = "1.05cm"                # every metric column the same width
#: model name and parameter count, set apart: total/active for a mixture of
#: experts ("35B/A3B"), one number for a dense model
SHORT = {"qwen3.6-35b-a3b": "Qwen3.6", "qwen3.8-27b": "Qwen3.8",
         "gemma-4-26b-a4b-it": "Gemma4", "keye-vl-1-5-8b": "Keye-VL-1.5",
         "internvl3-5-8b": "InternVL3.5"}
SIZE = {"qwen3.6-35b-a3b": "35B/A3B", "qwen3.8-27b": "27B",
        "gemma-4-26b-a4b-it": "26B/A4B", "keye-vl-1-5-8b": "8B",
        "internvl3-5-8b": "8B"}
SECTION_BAND = "gray!12"       # the band behind each section title row


def model_label(m: str) -> str:
    return f"{SHORT[m]}\\,{{\\footnotesize\\color{{gray}}{SIZE[m]}}}"
#: every column, in cell order, with where its value lives and its direction
#: (block, key, higher-is-better). An offence column (not higher-is-better) is
#: shaded red on its worst rows and its section maximum is bolded.
LEX_COLUMNS = [("lexical", "rougeL", True), ("lexical", "claim_rougeL", True),
               ("lexical", "coverage@0.5", True), ("lexical", "hedge_rate", False)]
LEX_HEADERS = ["RL", "ClmRL", "Cov@.5", "Hedge$\\downarrow$"]

#: The judge block's four columns, per PRECISION SCOPE. Recall and contradiction
#: are the same in both: recall is over core claims because a context claim is
#: not content the question requires, contradiction is over all kept claims
#: because inverting any of them is an error.
#:
#: "core"  precision = core asserted / (core asserted + core contradicted)
#: "all"   precision = asserted / (asserted + contradicted) over EVERY kept
#:         claim, context included -- so a context claim stated correctly earns
#:         credit and one stated wrongly is charged. F1 pairs that precision
#:         with the same core recall.
JUDGE_SETS = {
    "core": [("recall", True, "Rec"), ("precision", True, "Prec"),
             ("f1", True, "F1"), ("contradiction", False, "Contra$\\downarrow$")],
    "all": [("recall", True, "Rec"),
            ("precision_all", True, "Prec"),
            ("f1_all", True, "F1"),
            ("contradiction", False, "Contra$\\downarrow$")],
}


def columns(block: str, prec: str) -> list:
    """The eight cells of a row: four lexical, then the four judge columns read
    out of ``block`` -- "judge" for claim-level, "judge_q" for question-level --
    at precision scope ``prec``. The lexical four are the same numbers in every
    table; only the judge block moves."""
    return LEX_COLUMNS + [(block, key, hib) for key, hib, _ in JUDGE_SETS[prec]]


def headers(prec: str) -> list:
    return LEX_HEADERS + [h for _, _, h in JUDGE_SETS[prec]]


#: The tables this script writes. Two axes: how the verdicts are averaged
#: (block) and which claims the precision covers (prec). The fourth cell of the
#: 2x2 -- claim-level averaging with all-claim precision -- is one line here if
#: it is ever wanted; it is left out to keep the paper at three tables.
VARIANTS = [
    {"block": "judge", "prec": "core", "kind": "claim",
     "out": "A.self-paired.tex", "label": "tab:results"},
    {"block": "judge_q", "prec": "core", "kind": "question",
     "out": "A.self-paired-question.tex", "label": "tab:results-q"},
    {"block": "judge_q", "prec": "all", "kind": "question",
     "out": "A.self-paired-question-allclaims.tex", "label": "tab:results-allp"},
    # The ablation: same columns, same source names, but the answerer is held
    # fixed and the captioner varies. It reports the headline measure so its
    # numbers sit beside table 1's; `rows` is the axis, so any (block, prec)
    # pairing is one edit away.
    {"block": "judge", "prec": "core", "kind": "claim", "rows": "fixed",
     "out": "F.ablation-captioner.tex", "label": "tab:ablation"},
]


def fmt(v) -> str:
    if v is None:
        return "--"
    s = f"{v:.3f}"
    return s[1:] if s.startswith("0.") else s


def cells(a: dict, cols: list) -> list[str]:
    return [fmt((a.get(block) or {}).get(key)) for block, key, _ in cols]


def gold_cells(g: dict, cols: list) -> list[str]:
    return [fmt(g.get(key)) if block == "lexical" else "--"
            for block, key, _ in cols]


def sort_key(a: dict):
    return (MODEL_ORDER.index(a["answerer"]) if a["answerer"] in MODEL_ORDER else 99,
            IDENT_ORDER.get(a.get("identity") or "-", 9),
            GRAN_ORDER.get(a.get("granularity") or "", 9))


def select_arms(b: dict):
    """The rows both tables show, and the per-class question counts."""
    arms = [a for a in b["arms"] if a["family"] in SELF_FAMILIES]
    # whole-film arms at a non-default frame rate are the few overflow films of
    # the same arm, not a separate condition; the paper table shows one row.
    arms = [a for a in arms if not (a["family"] == "filmqa" and a.get("fps") != 0.2)]
    # captions without character names are the ablation, not the arm; the
    # paper table shows the face-spine captions only.
    arms = [a for a in arms if (a.get("identity") or "-") != "none"]
    # only the sources the table lists (script-summary is out), so the F1
    # ranking below is over the rows actually shown
    shown = {src for _, srcs in SECTIONS for src, _ in srcs}
    arms = [a for a in arms if a["source"] in shown]
    names = b["meta"]["model_names"]

    # A text-only arm sees every live question; an arm that needs the film sees
    # the questions of the films that have one. An arm judged on fewer than its
    # class's maximum gets a dagger and its count in the caption.
    def needs_video(a):
        return a["source"] in ("vlm", "vlm+srt", "video", "video+srt") \
            or a.get("granularity") in ("fast", "regular")
    full = {False: max(a["judge"]["n"] for a in arms if not needs_video(a)),
            True: max(a["judge"]["n"] for a in arms if needs_video(a))}
    return arms, full


def table_model(b: dict, arms: list, full: dict, block: str, prec: str,
                label: str, kind: str, rows_mode: str = "self") -> dict:
    """The table as data, before it is any one format.

    ``block`` picks which averaging of the judge's verdicts fills the last four
    columns ("judge" for claim-level, "judge_q" for question-level) and
    ``prec`` which claims the precision covers ("core" or "all"). Everything
    else -- rows, ordering, lexical columns, heat, bolding -- is shared, so any
    two tables differ only where their judge block differs.

    :func:`emit_tex` renders this to booktabs and
    ``tools/viewers/build_table_preview.py`` renders it to HTML. Neither reads
    the other's output, so the preview cannot drift from the .tex.
    """
    cols = columns(block, prec)
    f1_key = "f1_all" if prec == "all" else "f1"
    # "self": every arm answers its own context, so a row group is one context
    # read by different models. "fixed": one reader answers them all, so a row
    # group is one context CAPTIONED by different models -- the ablation.
    fixed = rows_mode == "fixed"
    by_src = {}
    if fixed:
        for src, cell, a in fixed_reader_rows(b):
            by_src.setdefault(src, []).append((cell, a))
        arms = [a for rs in by_src.values() for _, a in rs]

    heat = {}                       # (run_dir, cell index) -> (colour, percent)
    for ci, (blk, key, hib) in enumerate(cols):
        vals = [(a["run_dir"], (a.get(blk) or {}).get(key)) for a in arms]
        vals = [(r, v) for r, v in vals if v is not None]
        # good columns: the TOP_K best, blue; offence columns: the TOP_K worst, red
        top = sorted(vals, key=lambda rv: -rv[1])[:TOP_K]
        for rank, (r, v) in enumerate(top):
            heat[(r, ci)] = (HEAT if hib else BAD, STEPS[rank])
    # the best family per source group: highest F1 among the models on that source
    star = set()
    for _, sources in SECTIONS:
        for src, _ in sources:
            rows = [a for a in arms if a["source"] == src
                    and (a.get(block) or {}).get(f1_key) is not None]
            if len(rows) > 1:
                star.add(max(rows, key=lambda a: a[block][f1_key])["run_dir"])

    def col_best(group: list) -> dict:
        """Column index -> the run_dir holding that column's MAXIMUM in this
        group. Note it is the maximum in every column, offence columns
        included, so \\bf on Hedge and Contra marks the group's worst offender
        rather than its best row -- which is what the caption says.

        A group of one has nothing to compare, and bolding its every cell would
        say "best" where no comparison was made, so it gets no bold at all.
        Only the ablation has such groups: the contexts with no captioner."""
        if len(group) < 2:
            return {}
        best = {}
        for ci, (blk, key, hib) in enumerate(cols):
            vals = [(a["run_dir"], (a.get(blk) or {}).get(key)) for a in group]
            vals = [(r, v) for r, v in vals if v is not None]
            if vals:
                best[ci] = max(vals, key=lambda rv: rv[1])[0]
        return best

    sections = []
    for title, sources in SECTIONS:
        if fixed:
            groups = [(src, lab, [a for _, a in by_src.get(src, [])])
                      for src, lab in sources]
            cells_of = {id(a): cell for rs in by_src.values() for cell, a in rs}
        else:
            groups = [(src, lab, sorted((a for a in arms if a["source"] == src),
                                        key=sort_key))
                      for src, lab in sources]
            cells_of = {}
        groups = [g for g in groups if g[2]]
        gout = []
        for src, lab, rows in groups:
            # bold within each SOURCE, not across the section: a row group is
            # the same context read by different models, which is the
            # comparison a reader makes down the column
            grp_best = col_best(rows)
            rout = []
            for a in rows:
                m = a["answerer"]
                cellv = cells(a, cols)
                cs = [{"v": cellv[ci],
                       "bold": grp_best.get(ci) == a["run_dir"],
                       "heat": heat.get((a["run_dir"], ci))}
                      for ci in range(len(cellv))]
                # In the ablation the label is the CAPTIONER (or a dash, or a
                # tier), already chosen by the row selection. In the self-paired
                # tables it is the answerer, and an agentic row names its tool
                # budget instead -- the model is in the group cell there.
                row = dict(cells_of[id(a)]) if fixed else {
                    "text": GRAN_LABEL[a["granularity"]].capitalize()
                            if src == "agent" else None,
                    "logo": None if src == "agent" else LOGO[m],
                    "name": None if src == "agent" else SHORT[m],
                    "size": None if src == "agent" else SIZE[m],
                }
                row.update({"star": a["run_dir"] in star, "cells": cs})
                rout.append(row)
            # the agentic group has no "source" of its own -- the agent goes and
            # gets one -- so its group cell names the model driving it
            head_cell = ({"text": lab} if lab else
                         {"logo": LOGO[rows[0]["answerer"]],
                          "name": SHORT[rows[0]["answerer"]],
                          "size": SIZE[rows[0]["answerer"]]})
            if fixed and not lab:
                # every agent row is the same model at a different tool budget,
                # so the group cell names it once, as in the self-paired tables
                head_cell = {"logo": LOGO[READER], "name": SHORT[READER],
                             "size": SIZE[READER]}
            gout.append({"label": head_cell, "rows": rout})
        sections.append({"title": title, "groups": gout})

    return {"kind": kind, "label": label, "block": block, "prec": prec,
            "rows_mode": rows_mode,
            "col2": "Captioner / tier" if fixed else "Model",
            "headers": headers(prec), "n_judge_cols": len(JUDGE_SETS[prec]),
            "n_lex_cols": len(LEX_COLUMNS),
            "gold": gold_cells(b["gold"], cols),
            "sections": sections,
            "caption": caption(b, full, kind, prec, rows_mode),
            "built": b["meta"]["built"], "judge": b["meta"]["judge"]}


def caption(b: dict, full: dict, kind: str, prec: str,
            rows_mode: str = "self") -> str:
    # Short on purpose: the metric definitions live in the paper (Eq. metrics),
    # not in every caption.
    lead = ("\\textbf{Results.} Each model answers from the context it produced "
            "itself; the agent is Qwen3.6 throughout. " if rows_mode == "self" else
            "\\textbf{Captioner ablation.} Qwen3.6 (35B/A3B) answers from every "
            "context; only the captioner varies. ")
    avg = "questions" if kind == "question" else "claims"
    return (lead + "Lexical: ROUGE-L to the gold answer (RL), per-claim ROUGE-L to "
            "the core claims (ClmRL), share of core claims covered by one answer "
            "sentence (Cov@.5), share of hedged answers (Hedge). LLM judge: recall, "
            "precision, F1, and contradiction rate (Eq.~\\ref{eq:metrics}), averaged "
            f"over {avg}. Blue: five best per column; red: five worst on Hedge and "
            "Contra; \\textbf{bold}: column maximum within a source; $\\star$: best "
            "model family per source.")


#: the one model that reads every context in the ablation and the question-type
#: tables; holding it fixed is what makes those tables about the CONTEXT
READER = "qwen3.6-35b-a3b"
#: sources with no second model in the loop: the context is the script, the
#: cues or the film itself, so there is no captioner to vary
NO_CAPTIONER = ("script", "srt", "video", "video+srt")


def fixed_reader_rows(b: dict, reader: str = READER) -> list:
    """(source, cell, arm) with the ANSWERER held fixed at ``reader``.

    The self-paired tables vary the answerer and let it read its own context;
    this varies the CAPTIONER and holds the reader still, which is the only way
    to attribute a difference to the captions rather than to the reader. Sources
    with no captioner contribute one row each, the agent contributes its three
    tiers, and the captioned sources contribute one row per captioner.

    ``cell`` is the structured label the renderers turn into TeX or HTML, so
    this selection is shared: ``build_qtype_table.select_rows`` formats the same
    rows, and the two families cannot drift apart in which arms they show.
    """
    rows = []
    for src, _ in [(s, l) for _, srcs in SECTIONS for s, l in srcs]:
        mine = [a for a in b["arms"]
                if a["answerer"] == reader and a["source"] == src
                and not (src.startswith("video") and a.get("fps") != 0.2)]
        if src in NO_CAPTIONER:
            a = next((x for x in mine if x["family"] != "textqa-answerer"), None)
            if a:
                rows.append((src, {"text": "--", "italic": True}, a))
        elif src == "agent":
            for g in ("gold", "fast", "regular"):
                a = next((x for x in mine if x.get("granularity") == g), None)
                if a:
                    rows.append((src, {"text": GRAN_LABEL[g].capitalize()}, a))
        else:
            seen = {}
            for a in mine:
                if (a.get("identity") or "-") == "faces":
                    seen.setdefault(a["captioner"], a)
            for m in MODEL_ORDER:
                if m in seen:
                    rows.append((src, {"logo": LOGO[m], "name": SHORT[m],
                                       "size": SIZE[m]}, seen[m]))
    return rows


def tex_wrap(text: str) -> str:
    """A label with a newline becomes a left-aligned multi-line cell.

    ``\\shortstack`` rather than ``makecell``'s ``\\makecell`` because it is
    plain LaTeX -- these tables already ask the preamble for booktabs, multirow,
    array, graphicx and xcolor, and a line break is not worth a sixth package.
    It nests inside ``\\multirow{n}{*}{...}`` fine: multirow measures the widest
    line."""
    if "\n" not in text:
        return text
    return "\\shortstack[l]{" + "\\\\".join(text.split("\n")) + "}"


def tex_model_label(r: dict) -> str:
    """A model cell (or agentic group cell) in TeX: logo, name, grey size."""
    if r.get("text"):
        t = tex_wrap(r["text"])
        return f"\\textit{{{t}}}" if r.get("italic") else t
    return (f"\\logo{r['logo']}\\,{r['name']}"
            f"\\,{{\\footnotesize\\color{{gray}}{r['size']}}}")


def emit_tex(m: dict, out_name: str) -> Path:
    """Render the model as the booktabs table* the paper includes."""
    OUT = REPO / "iclr2027" / "tables" / out_name
    ncell = m["n_lex_cols"] + m["n_judge_cols"]
    L = []
    L.append("% Generated by tools/build_results_table.py from "
             "paper_data/results/results_bundle.json -- do not edit by hand.")
    L.append(f"% Bundle built {m['built']}; judge {m['judge']}; "
             f"{m['kind']}-level averaging ({m['block']}); "
             f"{m['prec']}-claim precision; {m['rows_mode']}-answerer rows.")
    L.append("% Needs booktabs, multirow, array, graphicx and \\usepackage[table]{xcolor}.")
    L.append(f"\\definecolor{{{HEAT}}}{{HTML}}{{{HEAT_HEX}}}")
    L.append(f"\\definecolor{{{BAD}}}{{HTML}}{{{BAD_HEX}}}")
    # both tables carry a standalone preamble, so the column type is defined
    # twice when the paper includes both; array warns rather than errors, but
    # the guard keeps the log clean.
    L.append("\\makeatletter\\@ifundefined{NC@find@Z}{\\newcolumntype{Z}"
             "{>{\\centering\\arraybackslash}p{" + COLW + "}}}{}\\makeatother")
    for x in sorted(set(LOGO.values())):
        L.append(f"\\providecommand{{\\logo{x}}}{{\\raisebox{{-0.2\\height}}"
                 f"{{\\includegraphics[height=1em]{{iclr2027/figures/logos/{x}.png}}}}}}")
    L.append("\\begin{table*}[t]")
    L.append("\\centering")
    L.append("\\small")
    L.append("\\setlength{\\tabcolsep}{5pt}")
    L.append("\\renewcommand{\\arraystretch}{1.08}")
    L.append("\\resizebox{\\linewidth}{!}{%")
    L.append("\\begin{tabular}{@{}ll" + "Z" * ncell + "@{}}")
    L.append("\\toprule")
    L.append(f" & & \\multicolumn{{{m['n_lex_cols']}}}{{c}}{{Lexical}} & "
             f"\\multicolumn{{{m['n_judge_cols']}}}{{c}}{{LLM judge}} \\\\")
    L.append(f"\\cmidrule(lr){{3-{2 + m['n_lex_cols']}}}"
             f"\\cmidrule(l){{{3 + m['n_lex_cols']}-{2 + ncell}}}")
    L.append(f"Source & {m['col2']} & " + " & ".join(m["headers"]) + " \\\\")
    L.append("\\midrule")
    L.append("\\multicolumn{2}{@{}l}{\\textit{Gold answer}} & "
             + " & ".join(m["gold"]) + " \\\\")

    for sec in m["sections"]:
        L.append("\\midrule")
        L.append(f"\\rowcolor{{{SECTION_BAND}}}"
                 f"\\multicolumn{{{NCOL}}}{{@{{}}l}}{{\\textsc{{{sec['title']}}}}} \\\\")
        L.append("\\addlinespace[1pt]")
        for gi, g in enumerate(sec["groups"]):
            if gi:
                L.append(f"\\cmidrule(lr){{2-{2 + ncell}}}")
            for ri, r in enumerate(g["rows"]):
                model = tex_model_label(r)
                if r["star"]:
                    model += "$^{\\star}$"
                c = []
                for cell in r["cells"]:
                    v = ("\\bf " + cell["v"]) if cell["bold"] else cell["v"]
                    if cell["heat"]:
                        col, pct = cell["heat"]
                        v = f"\\cellcolor{{{col}!{pct}!white}}" + v
                    c.append(v)
                first = ""
                if ri == 0:
                    glab = tex_model_label(g["label"])
                    first = (f"\\multirow{{{len(g['rows'])}}}{{*}}{{{glab}}}"
                             if len(g["rows"]) > 1 else glab)
                L.append(f"{first} & {model} & " + " & ".join(c) + " \\\\")

    L.append("\\bottomrule")
    L.append("\\end{tabular}}")
    L.append("\\caption{" + m["caption"] + "}")
    L.append("\\label{" + m["label"] + "}")
    L.append("\\end{table*}")
    OUT.write_text("\n".join(L) + "\n")
    return OUT


def models(b: dict = None) -> list:
    """Every table as data -- what the HTML preview imports."""
    b = b if b is not None else json.loads(BUNDLE.read_text())
    arms, full = select_arms(b)
    return [(table_model(b, arms, full, v["block"], v["prec"],
                         v["label"], v["kind"], v.get("rows", "self")), v["out"])
            for v in VARIANTS]


def main() -> None:
    b = json.loads(BUNDLE.read_text())
    print(f"bundle built {b['meta']['built']}")
    for m, out_name in models(b):
        out = emit_tex(m, out_name)
        n = sum(len(g["rows"]) for s in m["sections"] for g in s["groups"])
        print(f"  {out.relative_to(REPO)}: {n} rows, "
              f"{m['kind']}-level averaging, {m['prec']}-claim precision, "
              f"{m['rows_mode']}-answerer")


if __name__ == "__main__":
    main()
