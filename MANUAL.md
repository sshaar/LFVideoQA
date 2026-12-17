# Running manual

Every command runs **from the repo root**. `lfvqa <stage>` is identical to
`python -m <module>`; run `lfvqa` with no arguments for the full stage list.
Every stage writes under `data/` (override with `LFVQA_DATA_ROOT`), and every
stage resumes: re-running one costs only the work that was missing.

- [Setup](#setup)
- [Part 1: dataset generation](#part-1-dataset-generation)
- [Part 2: baselines](#part-2-baselines)
- [Part 3: the tool-using agent](#part-3-the-tool-using-agent)
- [Grading and tables](#grading-and-tables)
- [Slurm](#slurm)
- [Environment variables](#environment-variables)
- [Troubleshooting](#troubleshooting)

---

## Setup

```bash
pip install -e ".[parsing,video,identity,embed,dev]"
cp .env.example .env
python scripts/check_repo.py     # imports every module and runs every CLI's --help
```

Keys in .env (see `.env.example`):

```
OPENAI_API_KEY=...          # question generation, verification, the judge
OPENSUBTITLES_API_KEY=...   # subtitle download
TMDB_API_KEY=...            # character rosters
```

Open models are served with vLLM; `environment.yml` is the environment the paper's
runs used.

---

## Part 1: dataset generation

Input: screenplay PDFs and a film catalog that you collect yourself
(`LFVQA_CATALOG_DIR`). The paper used 94 films released in 2023 or later.

### 1. Screenplay parsing

PDF pages to structured scenes, then summaries and a coreference-resolved cast.
Output: `data/scripts/<film>/<model>/`.

```bash
lfvqa parse.submit --backend qwen --serve --order desc        # whole corpus on Slurm
lfvqa parse.submit --backend qwen --serve --no-submit         # write the job, don't submit

# one film, stage by stage, on a node with a vLLM server:
lfvqa parse.pages     --backend qwen --pdfs <file.pdf>
lfvqa parse.combine   data/scripts/<film>/<model>/parsed_image.json
lfvqa parse.summarize --backend qwen data/scripts/<film>/<model>/screenplay.json
lfvqa parse.resolve   --backend qwen data/scripts/<film>/<model>/screenplay_summarized.json
```

### 2. Character rosters and subtitles

```bash
lfvqa characters.fetch                      # TMDB cast per film -> data/characters/
lfvqa rosters                               # cast headshots, for character identification
lfvqa subtitles.download                    # verified against the requested title
lfvqa subtitles.verify                      # offline audit of what is on disk
lfvqa align.build --all                     # subtitle <-> screenplay alignment -> data/index/
```

Subtitles carry timestamps but no speakers; screenplays carry speakers but no
timestamps. The alignment gives every scene a time span in the film. Check each
index manifest's `alignment` statistics before trusting a film: near-zero
alignment means the subtitle file is for a different cut or a different film.

### 3. Belief annotation

Per scene: atomic events, then each character's first-order beliefs, then their
meta-beliefs (beliefs about another character's beliefs). Output:
`data/beliefs/<film>/<model>/`.

```bash
lfvqa beliefs.run data/scripts/<film>/<model>/screenplay_resolved.json --backend qwen
lfvqa beliefs.corpus --help                 # many films, phase by phase
lfvqa beliefs.submit --serve --shards 6     # the corpus on Slurm
```

Passes: roster (0), scene events (1), first-order beliefs (2a), meta-beliefs (2b).
`--through` stops early.

### 4. Questions, reference answers and rubrics

Every paid call can go through the OpenAI Batch API (`lfvqa qa.batch`), and every
free filter runs before the paid stage it protects.

```bash
lfvqa qa.gate                    # which films are good enough to build questions from    free
lfvqa qa.pack                    # assemble context-sets from the belief records          free
lfvqa qa.packgate                # drop context-sets no viewer could answer               free
lfvqa qa.draft --sample 400 --max-calls 400                # P1: question + answer outline + distractor   paid
lfvqa qa.lints --path data/qa/drafts/drafts.jsonl          # mechanical shape checks on the questions     free
lfvqa qa.curate --drafts data/qa/drafts/drafts.jsonl \
                --max-per-scene 5 --drop-linted            # near-duplicates, per-scene caps              free
lfvqa qa.answer --all --drafts data/qa/drafts/curated.jsonl  # P2: reference answer + claim rubric       paid
lfvqa qa.claims --all            # verify and role-tag claims (core / context)            paid
lfvqa qa.claims --all --selftest # the reference answer must assert every core claim      paid
lfvqa qa.scriptgate --all        # P3: verify every kept claim against the screenplay     paid
```

Batch form of any paid stage:

```bash
lfvqa qa.batch create --stage s1 --sample 400 && lfvqa qa.batch check
lfvqa qa.batch download && lfvqa qa.batch process
lfvqa qa.draft --sample 400 --max-calls 400   # replays from the cache, no new spend
```

`qa.draft` refuses context-sets with no real gap in what characters know
(`verdict="thin"`), and `qa.claims` retires a question whose reference answer
cannot assert its own core claims. Both write down the reason.

Output: `data/qa/drafts/`, `data/qa/answers/`, `data/qa/claims/`. The prompts
for every stage are under `src/lfvqa/dataset/qa/` and in the paper's appendix.

---

## Part 2: baselines

The repo ships no video. Put each film at `data/video/<film-slug>.mp4`, using the
slug from the dataset.

```bash
lfvqa baselines status     # what exists on disk, per film and stage
lfvqa baselines plan       # the arms, and which are missing
lfvqa baselines submit --dry-run
```

### Text baselines (paper §4.1)

```bash
# Screenplay (oracle), subtitles, closed-book:
lfvqa textqa.transcript --film <film> --source script
lfvqa textqa.transcript --film <film> --source srt
lfvqa textqa.run --source script --answerer local --answer-model <model>
lfvqa textqa.run --source srt    --answerer local --answer-model <model>
lfvqa textqa.run --source title         --answerer local --answer-model <model>   # closed-book
lfvqa textqa.run --source title-summary --answerer local --answer-model <model>   # closed-book + own summary
```

### Video captions (paper §4.1, Appendix on character identification)

Cut each film into 10-second segments, identify who is on screen, draw their
names onto the clip, and caption each clip with a VLM.

```bash
lfvqa segments.detect --film <film> --strategy uniform --window 10
lfvqa segments.media  --film <film> --mode video
lfvqa identity --film <film>                 # detect -> track -> cluster -> name faces
lfvqa annotate --film <film>                 # draw names onto each clip
lfvqa caption  --film <film> --identity drawn --model <captioner>
lfvqa textqa.transcript --film <film> --source vlm     --identity drawn
lfvqa textqa.transcript --film <film> --source vlm+srt --identity drawn
lfvqa textqa.run --source vlm     --identity drawn --answerer local --caption-model <captioner>
lfvqa textqa.run --source vlm+srt --identity drawn --answerer local --caption-model <captioner>
```

`identity` reads the source video at 3 fps and matches face clusters against the
TMDB headshots from `lfvqa rosters`. A film with no roster finds faces and names
none of them.

### Video baselines (paper §4.2)

The whole film, downsampled, in one context window; no audio.

```bash
lfvqa filmqa.reel                            # transcode each film (ffmpeg, CPU)
lfvqa filmqa.run --print-serve-plan          # the vLLM flags the arm needs
lfvqa filmqa.run --no-subtitles              # video w/o audio
lfvqa filmqa.run                             # video w/o audio + subtitles
sbatch slurm/baselines/filmqa.sbatch         # the same, on Slurm
```

The serve plan and the run are computed from one object
(`lfvqa.baselines.filmqa.arms`), and the run refuses a server whose flags it did
not choose: a mis-set pixel limit makes the model see tiny frames and still
answer fluently.

---

## Part 3: the tool-using agent

Paper §4.3. Qwen3.6 35B/A3B orchestrates the tools registered in
`src/lfvqa/experiments/tools/inventory.py`: `browse_timeline`, `find_clips`,
`subtitle_search`, `transcribe`, `character_presence` and `vqa`
(`lfvqa zeroshot --drop-tool ...` removes some). Every tool exists at three
granularities with the same contract:

| Tier | Paper name | Source |
|---|---|---|
| `regular` | Regular | a VLM over a clip cut from the film at call time |
| `fast` | Fast | precomputed 10-second captions, subtitle BM25, face tracks |
| `gold` | Oracle | the time-stamped screenplay |

```bash
sbatch slurm/serve/policy-vllm.sbatch                # the policy, tool calling on
export LFVQA_MAIN_BASE_URL=http://<node>:<port>/v1   # port is printed in the job log
sbatch slurm/serve/caption-vlm.sbatch                # the tool VLM (regular tier)
export LFVQA_TOOL_BASE_URL=http://<node>:8857/v1

lfvqa embed.clips --film <film>                      # find_clips index (regular tier)
lfvqa zeroshot --dry-run
lfvqa zeroshot --gran regular
lfvqa zeroshot --gran fast
lfvqa zeroshot --gran gold
lfvqa zeroshot.score --all-arms --diagnostics-only   # free checks first
lfvqa zeroshot.score --all-arms --judge gpt-5.6-luna # grade, as in the paper
lfvqa agent --film <film> --question "..."           # one question, for inspection
```

The paper's agent numbers were graded with `lfvqa zeroshot.score --judge
gpt-5.6-luna` (needs `OPENAI_API_KEY`; leave `LFVQA_JUDGE_BASE_URL` unset so the
call goes to the hosted model). Without `--judge`, `zeroshot.score` uses a local
Qwen judge (`Qwen/Qwen3.5-27B`, served with `slurm/serve/judge-vllm.sbatch`),
whose scores are not comparable to the paper's.

`policy-vllm.sbatch` serves the policy with `--enable-auto-tool-choice
--tool-call-parser qwen3_xml` and **without** `--reasoning-parser`; see
[Troubleshooting](#troubleshooting).

### Oracle evidence (paper §5)

`experiments/evidence_given/` gives the answerer the scenes each question's
rubric cites, as screenplay text or as video. `prep.py` builds and leak-checks
every prompt offline; `run.sbatch` / `run_video.sbatch` answer; `judge.sh` and
`score.py` grade.

---

## Grading and tables

```bash
lfvqa evaluate --dataset <questions.jsonl> --predictions <answers.jsonl>
lfvqa qa.claims --grade data/runs/<run>/<arm>/answers.jsonl     # same judge, on a run dir
lfvqa qa.lexical --run-dir data/runs/<run>                     # lexical columns, no model
python tools/build_results_bundle.py && python tools/build_results_table.py
```

Grading keeps the judge separate from the answerer; the judge in the paper is
`gpt-5.6-luna`. `tools/judge_human_agreement.py` computes the judge's agreement
with the human annotations.

---

## Slurm

The `slurm/` jobs are written for a Slurm cluster with conda; adjust the
partition (`-p`, or `LFVQA_PARTITION` for generated jobs) and environment names to
yours. Every job sources `slurm/_lib.sh`, which runs from the repo root, puts
`src/` on `PYTHONPATH` and creates `logs/`. See [slurm/README.md](slurm/README.md).

---

## Environment variables

Defaults are in `src/lfvqa/paths.py`.

| Variable | Default | What it sets |
|---|---|---|
| `LFVQA_DATA_ROOT` | `<repo>/data` | the whole output tree |
| `LFVQA_CACHE_DIR` | `<repo>/.cache` | the LLM response cache |
| `LFVQA_CATALOG_DIR` | `../LFVideoQA-Data/data` | film catalog and screenplay PDFs |
| `LFVQA_SCRATCH` | `/scratch/$USER` | large regenerable files (model weights) |
| `LFVQA_LOGS_DIR` | `<repo>/logs` | Slurm and stage logs |
| `LFVQA_MAIN_BASE_URL` | none | the agent policy endpoint |
| `LFVQA_TOOL_BASE_URL`, `LFVQA_TOOL_MODEL` | none | the tool VLM (regular tier) |
| `LFVQA_JUDGE_BASE_URL`, `LFVQA_JUDGE_MODEL` | none | a local judge, for agent eval |
| `VLLM_BASE_URL`, `VLLM_API_KEY` | `http://localhost:8000/v1`, `EMPTY` | a local vLLM server |
| `LFVQA_LOG_LEVEL` | `INFO` | `DEBUG` for per-unit tracing |

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'lfvqa'`**: `pip install -e .` in the
active environment, or run from the repo root with `PYTHONPATH=src`.

**A stage recomputes work it already did**: check which cache it resolved with
`python -c "from lfvqa import paths; print(paths.CACHE_DIR)"`.

**vLLM answers 401**: the server's `--api-key` and the client's `VLLM_API_KEY`
differ.

**Every tool call comes back empty or as plain text**: the policy server needs
`--tool-call-parser qwen3_xml` (Qwen emits XML tool calls), and must not also run
a reasoning parser, which swallows the tool call on long trails.

**A `fast`-tier search finds nothing for an obvious topic**: fast-tier retrieval
is BM25 over subtitles and captions, so it matches words, not meaning.
