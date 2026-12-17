# Dataset generation (Part 1)

This package builds LF-VideoQA from screenplays and subtitles (paper §3.1–§3.2).
It turns each film's screenplay into structured scenes, gives those scenes
timestamps in the film, records what every character believes (and believes
about other characters' beliefs) scene by scene, and then writes, verifies and
filters the questions, reference answers and claim rubrics.

You do not need to run this to evaluate a model: the released questions and
rubrics are on the Hugging Face Hub (see the [top-level README](../../../README.md)).
Rebuilding the dataset needs your own screenplay PDFs, subtitles and API keys.

## Pipeline

| Step | Directory | Paper | What it produces |
|---|---|---|---|
| 1 | [`script_parsing/`](script_parsing/README.md) | §3.1 | Screenplay PDF to scenes, summaries and a coreference-resolved cast, in `data/scripts/<film>/<model>/` |
| 2 | [`characters/`](characters/README.md) | §4.1 | TMDB cast lists (`data/characters/`) and cast photographs (`data/rosters/`), used for character identification in the video baselines |
| 3 | [`subtitles/`](subtitles/README.md) | §3.1 | English subtitles, checked against the requested title, in `data/subtitles/<film>/` |
| 4 | [`beliefs/`](beliefs/README.md) | §3.1 | Per-scene events, first-order beliefs and meta-beliefs, in `data/beliefs/<film>/<model>/` |
| 5 | [`align/`](align/README.md) | §3.1 | Subtitle-to-screenplay alignment: a time span for each scene, in `data/index/<film>/` |
| 6 | [`qa/`](qa/README.md) | §3.2 | Questions, reference answers and verified claim rubrics, in `data/qa/` |

Steps 2 and 3 are independent of step 1, and step 2 is only needed for the
video baselines. The alignment (step 5) needs the parsed
screenplay and subtitles, and uses belief pass 1 scene summaries when they exist.
Question generation (step 6) needs the belief records and the alignment.

## Running it

Every stage is a `lfvqa <stage>` command (run `lfvqa` with no arguments for the
full list; `lfvqa <stage>` is the same as `python -m <module>`). The order, with
example commands, is in [MANUAL.md](../../../MANUAL.md#part-1-dataset-generation).
In short:

```bash
lfvqa parse.submit --backend qwen --serve        # 1. parse every screenplay (Slurm)
lfvqa characters.fetch && lfvqa rosters          # 2. cast lists and photos
lfvqa subtitles.download && lfvqa subtitles.verify   # 3. subtitles
lfvqa beliefs.submit --serve --shards 6          # 4. belief annotation (Slurm)
lfvqa align.build --all                          # 5. scene timestamps
lfvqa qa.gate && lfvqa qa.pack                   # 6. questions, answers, rubrics ...
```

All output goes under `data/` (or `$LFVQA_DATA_ROOT`); locations are defined in
`src/lfvqa/paths.py`. Every LLM call is cached in `.cache/` (or
`$LFVQA_CACHE_DIR`), so an interrupted stage resumes where it stopped.

## Model backends

`script_parsing` and `beliefs` support two interchangeable backends, selected
with `--backend`: `openai` (structured JSON output through the OpenAI API) and
`qwen` (natural-language prompts to a local vLLM server, parsed back into the
same schemas). Both write identical file formats. The `qa` stages use the OpenAI
API, optionally through the Batch API (`lfvqa qa.batch`).

## Keys

Set in `.env` at the repo root (see `.env.example`): `OPENAI_API_KEY`,
`OPENSUBTITLES_API_KEY` (plus `OPENSUBTITLES_USERNAME` / `OPENSUBTITLES_PASSWORD`)
for subtitles, and `TMDB_API_KEY` for cast lists.
