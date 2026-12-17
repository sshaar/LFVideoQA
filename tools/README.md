# tools: paper tables and judge agreement

Scripts that turn finished runs into the numbers reported in the paper. None of
them calls a model or an API. Run them from the repo root; each adds `src/` to
`sys.path` itself, so the package does not need to be installed.

| File | What it does |
|---|---|
| `tools/build_results_bundle.py` | Collects every arm under data/runs/&lt;family&gt;/&lt;arm&gt;/answers.jsonl into one JSON with every number the results tables use: lexical columns (ROUGE-L, claim ROUGE-L, coverage, from `lfvqa.dataset.qa.lexical`), the judge's recall / precision / F1 / contradiction both claim-pooled and question-averaged, per-question-type numbers, film-clustered bootstrap intervals, and agent rollout statistics. |
| `tools/build_results_table.py` | Renders the LaTeX results tables from that bundle. |
| `tools/judge_human_agreement.py` | Agreement between human annotators and the LLM judges on claim labels (paper §3.3, §3.5). |
| `tools/results_lib.py` | Shared helpers for the two builders: the judge cache key, the cached lexical proxy, model display names. Not run on its own. |
| `tools/film_titles.py` | Film slug to display title (and release year from the slug). Imported, not run. |

## Results tables

```bash
python tools/build_results_bundle.py      # -> paper_data/results/results_bundle.json
mkdir -p iclr2027/tables
python tools/build_results_table.py       # -> iclr2027/tables/*.tex
```

The bundle builder does not re-grade anything: it replays the judge's verdicts
from the LLM response cache (`LFVQA_CACHE_DIR`, default .cache/ in the repo)
that `lfvqa qa.claims --grade` filled. An answer with no cached verdict is left
out, and the bundle reports how many were counted. It also writes two caches
under paper_data/results/ (lexical scores and per-question verdicts) keyed on
each answers file's size and modification time, so re-running is cheap.

The table builder writes A.self-paired.tex (claim-level averaging),
A.self-paired-question.tex (question-level averaging),
A.self-paired-question-allclaims.tex and F.ablation-captioner.tex. It does
not create the output directory, hence the `mkdir`. Rows are the self-paired
arms (the answerer is the model that produced its own context: text, whole-film
video, and the three agent tiers). `tests/test_metric.py` checks that the
released metric in `src/lfvqa/metric/scores.py` matches the bundle builder's arithmetic.

## Judge–human agreement

```bash
python tools/judge_human_agreement.py LABELS [LABELS ...] [--dir DIR] [--json OUT.json]
```

The unit is one (answer, claim) pair labelled asserted, contradicted or
omitted. For every human–judge, human–human and judge–judge pair the script
prints raw agreement, Cohen's kappa and nominal Krippendorff's alpha, each with
a 95% bootstrap interval that resamples questions. It then prints alpha across
groups of raters.

- `LABELS`: one or more human label files, either the annotation page's JSON
  export (`{"annotator": ..., "labels": {...}}`) or a directory of per-question
  files laid out as &lt;dir&gt;/&lt;annotator&gt;/q/&lt;qid&gt;.json.
- `--dir`: folder with items.json (the annotated answers and their claims) and
  key.json (the three LLM judges' verdicts). Defaults to
  paper_data/judge_annotation/, which is not part of this repository.
- `--json`: also write all numbers to this file.
