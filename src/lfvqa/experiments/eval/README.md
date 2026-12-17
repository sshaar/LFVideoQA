# `lfvqa.experiments.eval`: answer judge and tool-trail metrics

A development evaluation for the agent, run by `lfvqa eval`. For every question
it runs the agent, grades the answer with a lightweight LLM judge, and compares
the agent's tool trail with a reference trail for the same question.

This is **not** the paper's metric. The agent numbers in paper §4.3 are claim
recall / precision / F1 / contradiction from the rubric judge
([`../../metric/`](../../metric/README.md)), produced by `lfvqa zeroshot.score`
(see [the experiments README](../README.md)).

## What it measures

- **Answer judge** ([`judge.py`](judge.py)): a model compares the agent's answer
  with the reference answer and returns `correctness` and `coverage` in [0, 1]
  and a `pass` verdict (pass needs correctness ≥ 0.7 and coverage ≥ 0.6). It uses
  the agent's endpoint unless `LFVQA_JUDGE_BASE_URL` / `LFVQA_JUDGE_MODEL` are set.
- **Trail metrics** ([`metrics.py`](metrics.py)): `tool_call_f1`, the overlap of
  (tool, key arguments) pairs between the agent's trail and the reference trail,
  ignoring order; and `sequence_match`, the normalized longest common subsequence
  of the two tool-name sequences.
- Rollouts that used `gold`-tier (screenplay) observations are refused, since
  they would measure the annotation rather than the film; `--allow-gold` lifts
  this for pipeline checks only.

## Inputs and outputs

- Reads: the question/answer/reference-trail records `data/qa/*_qa_examples.json`
  (via [`../data/dataset.py`](../data/dataset.py)), split by film; and the run
  config [`configs/eval.yaml`](../../../../configs/eval.yaml) (`split`,
  `val_films`, `test_films`, `max_steps`, `out_dir`).
- Writes to `out_dir` (default `data/runs/eval/`): `rows.jsonl` (one row per
  question), `summary.json` (means), `provenance.json` (tier, source and model
  behind every tool) and `rollouts.json`.

## Command

`lfvqa eval` (module `lfvqa.experiments.run_eval`); flags from its argparse:

```bash
lfvqa eval --config eval --limit 5          # first 5 questions of the configured split
lfvqa eval --config configs/eval.yaml
```

`--config` takes a name under `configs/` or a path (default `eval`), `--limit N`
caps the number of questions (0 = all), and `--allow-gold` permits `gold`-tier trails.

## Modules

| File | Description |
|---|---|
| [`runner.py`](runner.py) | `evaluate`: rollout per question, judge, trail metrics, refusal of `gold` trails, writes rows / summary / provenance / rollouts |
| [`judge.py`](judge.py) | `AnswerJudge`: correctness / coverage / pass against the reference answer |
| [`metrics.py`](metrics.py) | `tool_call_f1`, `sequence_match` and `aggregate` over per-question rows |
