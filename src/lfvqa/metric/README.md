# `lfvqa.metric`: the LF-VideoQA evaluation metric

The metric of paper §3.3. Every question carries a rubric K of claims, of which
the core claims C ⊆ K are what a complete answer must state (the remaining
context claims may be omitted but must not be contradicted). An LLM judge reads
a model's answer and labels each claim of K *asserted*, *contradicted* or
*omitted*. With A the asserted and X the contradicted claims:

```
recall        R = |A ∩ C| / |C|
precision     P = |A| / (|A| + |X|)     (0 when the answer asserts and contradicts nothing)
F1              = 2PR / (P + R)
contradiction   = |X| / |K|
```

Each score is averaged over questions. A claim the judge leaves unlabelled
counts as omitted.

## Inputs and outputs

- `--dataset`: the released `questions/test.jsonl`, one JSON object per question
  with `example_id` and `claims` (`[{id, claim, role}]`, role `core` or `context`).
- `--predictions`: one `{"example_id": ..., "answer": ...}` per line
  (`question_id` is accepted as the key too). A question with no prediction is
  graded as an empty answer unless `--only-answered` is passed.
- Output: per-question verdicts and scores to `<predictions>.grades.jsonl`
  (or `--out`), and the question-averaged summary on stdout.

The judge prompt and call are those of the paper (`grade_answer` in
[`../dataset/qa/claims.py`](../dataset/qa/claims.py)); judge calls are cached under
`.cache/` like every other LLM call. Needs `OPENAI_API_KEY`.

## Command

`lfvqa evaluate` (module `lfvqa.metric.evaluate`):

```bash
lfvqa evaluate --dataset questions/test.jsonl --predictions answers.jsonl
lfvqa evaluate --dataset questions/test.jsonl --predictions answers.jsonl \
    --judge gpt-5.6-luna --effort medium --workers 16 --out grades.jsonl
```

| Flag | Default | Meaning |
|---|---|---|
| `--judge` | `gpt-5.6-luna` | judge model (the paper's judge) |
| `--effort` | `medium` | judge reasoning effort |
| `--workers` | 8 | judge calls in flight |
| `--only-answered` | off | score only the questions that have a prediction (report this if you use it) |
| `--out` | beside `--predictions` | where to write per-question grades |

## Modules

| File | Description |
|---|---|
| [`scores.py`](scores.py) | the formulas: `score_question` (one answer's verdicts → R, P, F1, contradiction) and `aggregate` (question means). Pure functions, no model calls, usable with any judge's verdicts |
| [`evaluate.py`](evaluate.py) | the `lfvqa evaluate` command: reads the dataset and predictions, runs the judge per question, writes grades and prints the summary |
