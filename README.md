# LF-VideoQA

Code for **LF-VideoQA: Evaluating Long-Video Understanding with Long-Form
Theory-of-Mind Questions** (ICLR 2027).

Shaden Shaar, Bradon Michael Thymes, Majd Aldaye, Claire Cardie, Bharath Hariharan (Cornell University, University College London).

LF-VideoQA asks open-ended questions about what characters in a feature film
believe, including what they believe about each other's beliefs, at a given
moment of the film. Answering needs evidence spread across many scenes, and a
good answer is a paragraph, not a word. Answers are graded claim by claim
against a verified rubric.

This repository has three parts:

| Part | What it does | Where |
|---|---|---|
| **Dataset generation** | Parse screenplays into scenes, align them to subtitles for timestamps, extract every character's beliefs and meta-beliefs scene by scene, then write, verify and filter the question, reference answer and rubric. | `src/lfvqa/dataset/` |
| **Evaluation metric** | An LLM judge labels each rubric claim *asserted*, *contradicted* or *omitted*; recall, precision, F1 and contradiction rate follow. | `src/lfvqa/metric/` |
| **Experiments** | Text baselines (screenplay oracle, subtitles, captions, captions + subtitles, closed-book), whole-film video baselines, and a tool-using agent at three tiers (regular, fast, oracle). | `src/lfvqa/baselines/`, `src/lfvqa/experiments/`, `experiments/` |

> **Data.** The questions, reference answers, rubrics, timestamps and the
> belief-record events behind each question are released on the Hugging Face Hub
> (link below). We do **not** release or redistribute the films, screenplays,
> subtitles or cast photos. The dataset lists where each one can be obtained, and
> this repository contains code only.

- Paper: [arXiv](https://arxiv.org/abs/2611.00383) · [OpenReview](https://openreview.net/forum?id=aUynhtf6Gk)
- Dataset: [Hugging Face](https://huggingface.co/datasets/sshaar/LFVideoQA)
- Project page: https://sshaar.github.io/LFVideoQA/

## Install

```bash
git clone <this repo> && cd LFVideoQA
pip install -e .                 # evaluation + dataset/text pipeline
pip install -e ".[parsing]"      # + screenplay PDF rendering
pip install -e ".[video,identity]"  # + segmenting, character ID, captioning (needs ffmpeg)
pip install -e ".[dev]" && pytest -q
cp .env.example .env             # add OPENAI_API_KEY and any other keys you need
```

Python 3.10 or newer. Running open models (captioners, answerers, the agent)
needs a [vLLM](https://github.com/vllm-project/vllm) server; the GPU-heavy stages
also come with example Slurm jobs under `slurm/`.

`lfvqa` with no arguments lists every stage. `lfvqa <stage> --help` describes one,
and `lfvqa <stage>` is the same as `python -m <module>`.

## Evaluate your model

1. Download `questions/test.jsonl` from the Hub: one JSON object per question,
   with `example_id`, `film_id`, `question`, its time `anchor` and its rubric
   `claims`.
2. Answer each question with your system and write one line per question:

   ```json
   {"example_id": "sinners-2025_q1_0001", "answer": "Annie reads the figure as ..."}
   ```

3. Grade:

   ```bash
   lfvqa evaluate --dataset questions/test.jsonl --predictions answers.jsonl
   ```

   This prints question-averaged recall, precision, F1 and contradiction rate,
   and writes per-question verdicts beside your predictions. Questions you did
   not answer count as empty answers. The default judge is `gpt-5.6-luna`, the
   judge used in the paper; `--judge` selects another one.

## The metric

For a question with rubric claims K and core claims C ⊆ K, the judge labels each
claim of K against the answer's text only. With A the asserted claims and X the
contradicted ones:

```
recall        R = |A ∩ C| / |C|
precision     P = |A| / (|A| + |X|)        (0 when the answer takes no position)
F1              = 2PR / (P + R)
contradiction   = |X| / |K|
```

Each is averaged over questions. Core claims are what a complete answer must
state; context claims are setup that an answer may omit but must not contradict.
The formulas are in `src/lfvqa/metric/scores.py`, and the judge prompt is
`PJ_SYSTEM` in `src/lfvqa/dataset/qa/claims.py`. `lfvqa qa.lexical` computes the
lexical columns of the results table (ROUGE-L, claim ROUGE-L, coverage, hedging)
with no model call.

## Reproducing the paper

[MANUAL.md](MANUAL.md) gives every stage in order, with its command and its
output. In short:

| Paper | Command |
|---|---|
| §3.1 Screenplay parsing | `lfvqa parse.submit` (or `parse.pages` → `parse.combine` → `parse.summarize` → `parse.resolve`) |
| §3.1 Subtitles and alignment | `lfvqa subtitles.download`, `lfvqa align.build` |
| §3.1 Belief annotation | `lfvqa beliefs.run` / `lfvqa beliefs.corpus` |
| §3.2 Question, answer and rubric generation | `lfvqa qa.pack` → `qa.packgate` → `qa.draft` → `qa.curate` → `qa.answer` → `qa.claims` → `qa.scriptgate` |
| §3.3 Metric | `lfvqa evaluate` (or `lfvqa qa.claims --grade` on a run directory) |
| §4.1 Text baselines | `lfvqa textqa.run --source {script,srt,vlm,vlm+srt,title,title-summary}` |
| §4.1 Video captions | `lfvqa segments.detect`, `lfvqa identity`, `lfvqa annotate`, `lfvqa caption` |
| §4.2 Video baselines | `lfvqa filmqa.reel`, `lfvqa filmqa.run [--no-subtitles]` |
| §4.3 Agent (regular / fast / oracle) | `lfvqa zeroshot --gran {regular,fast,gold}`, `lfvqa zeroshot.score` |
| §5 Oracle evidence | `experiments/evidence_given/` |
| Tables | `tools/build_results_bundle.py`, `tools/build_results_table.py` |

You need your own copies of the films, screenplays and subtitles to rebuild the
dataset or run the video baselines. Put films in `data/video/<film-slug>.mp4`.
Every stage writes under `data/` (or `$LFVQA_DATA_ROOT`) and resumes from what
is already there.

## Layout

```
src/lfvqa/
  paths.py       every filesystem location, overridable by environment variable
  cli.py         the `lfvqa` dispatcher
  common/        LLM clients (OpenAI, vLLM), prompt rendering, response cache, Slurm
  dataset/       script_parsing, subtitles, align, characters, beliefs, qa
  metric/        the evaluation metric and `lfvqa evaluate`
  identity/      face detection, tracking, clustering and naming (character IDs)
  baselines/     segments, captions, annotated clips, textqa, filmqa
  experiments/   the agent: tools at three granularities, loop, zero-shot runs
experiments/     the oracle-evidence experiment
configs/         model and run configurations
slurm/           example batch jobs for a Slurm cluster
tools/           paper table builders and small utilities
tests/           pytest suite (no network or GPU needed)
```

Each directory has its own README with its inputs, outputs, commands and files:
[package](src/lfvqa/README.md) ·
[common](src/lfvqa/common/README.md) ·
[dataset](src/lfvqa/dataset/README.md)
([script_parsing](src/lfvqa/dataset/script_parsing/README.md),
[subtitles](src/lfvqa/dataset/subtitles/README.md),
[align](src/lfvqa/dataset/align/README.md),
[characters](src/lfvqa/dataset/characters/README.md),
[beliefs](src/lfvqa/dataset/beliefs/README.md),
[qa](src/lfvqa/dataset/qa/README.md)) ·
[metric](src/lfvqa/metric/README.md) ·
[identity](src/lfvqa/identity/README.md) ·
[baselines](src/lfvqa/baselines/README.md)
([segments](src/lfvqa/baselines/segments/README.md),
[captions](src/lfvqa/baselines/captions/README.md),
[annotated](src/lfvqa/baselines/annotated/README.md),
[textqa](src/lfvqa/baselines/textqa/README.md),
[filmqa](src/lfvqa/baselines/filmqa/README.md)) ·
[experiments](src/lfvqa/experiments/README.md)
([tools](src/lfvqa/experiments/tools/README.md),
[agent](src/lfvqa/experiments/agent/README.md),
[eval](src/lfvqa/experiments/eval/README.md)) ·
[oracle evidence](experiments/evidence_given/README.md) ·
[configs](configs/README.md) ·
[slurm](slurm/README.md) ·
[tools](tools/README.md) ·
[scripts](scripts/README.md) ·
[tests](tests/README.md)

## Citation

```bibtex
@inproceedings{shaar2027lfvideoqa,
  title     = {{LF-VideoQA}: Evaluating Long-Video Understanding with Long-Form Theory-of-Mind Questions},
  author    = {Shaar, Shaden and Thymes, Bradon Michael and Aldaye, Majd and Cardie, Claire and Hariharan, Bharath},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

Code: MIT (see `LICENSE`). The films, screenplays and subtitles belong to their
rights holders and are not part of this repository.
