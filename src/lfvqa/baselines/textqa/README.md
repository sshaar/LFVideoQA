# `lfvqa.baselines.textqa`: text baselines

The text baselines of LF-VideoQA (paper §4.1). Each arm turns a film into one
time-ordered text document, and a text model answers every question from that
document alone: no tools, no retrieval, no video at answer time. A document too long
for the answerer's context is split into chunks; the model takes notes from each
chunk and then writes the answer from its notes.

`--source` sets what the document is made of:

| Paper arm | `--source` | Document |
|---|---|---|
| Screenplay (oracle) | `script` | The parsed screenplay: every scene in order, with action and attributed dialogue |
| Subtitles | `srt` | The film's subtitle lines, one per cue, with timecodes |
| Captions | `vlm` | The VLM segment captions (paper: `--identity drawn`) |
| Captions + subtitles | `vlm+srt` | Each caption with the segment's subtitle lines quoted verbatim beneath it |
| Closed-book | `title` | Only the film's title and release year; the model may use what it knows |
| Closed-book + own summary | `title-summary` | A plot summary the same model first writes from the title alone |

Further sources: `srt-speaker` and `vlm+srt-speaker` (subtitles with speakers resolved
from the screenplay, an upper bound), `script-summary` (one paragraph per screenplay
scene) and `question` (the question alone, with no title: a guessing floor for
`title`). The closed-book sources need `--answerer local`.

## Inputs and outputs

| | Path |
|---|---|
| Reads | Questions: `data/qa/answers/answers.jsonl` (or `--questions <file>`) |
| Reads, per source | `script`: `data/scripts/<film-slug>/<model>/screenplay_resolved.json`; `srt*`: `data/index/<film-slug>/cues.json` (from `lfvqa align.build`); `vlm*`: `data/captions/<film-slug>/captions.<strategy>.<mode>.<model>[.<identity>].jsonl` (from [captions/](../captions/README.md)); closed-book: the title table in `tools/film_titles.py` |
| Writes | `data/runs/baseline-textqa/<arm>/answers.jsonl` (`--run-name` changes `baseline-textqa`) |
| Writes | `title-summary` only: the generated summaries under `data/runs/<run-name>/<arm>/` |
| Writes | `textqa.transcript --out auto`: `data/captions/<film-slug>/transcript.<arm>.txt` |

`textqa.run` builds the document itself; `textqa.transcript` is for reading or saving
it. `<arm>` spells out every axis (source, identity tier, segmentation, mode,
captioner, answerer); see `src/lfvqa/baselines/arms.py`. Answers are graded with the
LF-VideoQA metric:

```bash
lfvqa qa.claims --grade data/runs/baseline-textqa/<arm>/answers.jsonl
```

## Commands

Local answerers are served with vLLM (`--base-url` or `VLLM_BASE_URL`); `openai`
answerers are called through the OpenAI API.

```bash
# Screenplay oracle and subtitles
lfvqa textqa.run --source script --answerer local --answer-model qwen3.6-27b
lfvqa textqa.run --source srt    --answerer local --answer-model qwen3.6-27b

# Captions, and captions + subtitles, from the name-annotated captions
lfvqa textqa.transcript --film sinners-2025 --source vlm+srt --identity drawn --out auto
lfvqa textqa.run --source vlm+srt --identity drawn --caption-model qwen3.6-27b --answerer local

# Closed-book
lfvqa textqa.run --source title-summary --answerer local --answer-model qwen3.6-27b

# A hosted answerer through the OpenAI Batch API (half price), then replay from cache
lfvqa textqa.batch create --source srt
lfvqa textqa.batch check --wait
lfvqa textqa.batch download && lfvqa textqa.batch process
lfvqa textqa.run --source srt
```

Use `--limit N` for a smoke test and `--max-context TOKENS` to force the chunked path.
Slurm templates: `slurm/baselines/textqa.sbatch` and
`slurm/baselines/textqa-closedbook.sbatch`.

## Files

| File | Description |
|---|---|
| `transcript.py` | `lfvqa textqa.transcript`: render one film as a single time-ordered document for a given source |
| `run.py` | `lfvqa textqa.run`: answer each question from one arm's document, with a local (vLLM) or OpenAI answerer |
| `batch.py` | `lfvqa textqa.batch`: send the same prompts through the OpenAI Batch API and write results into the response cache |
| `prompts.py` | Answer prompts, cache keys, and the context plan (whole document or chunked notes then synthesis) |
| `closedbook.py` | The `title`, `title-summary` and `question` arms: prompts and the title-only plot summaries |
| `score.py` | An earlier rubric-based scorer (`python -m lfvqa.baselines.textqa.score`); the paper's numbers use `lfvqa qa.claims --grade` |
