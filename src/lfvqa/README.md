# `lfvqa`: the LF-VideoQA package

All code for LF-VideoQA lives in this package: building the dataset, the
evaluation metric (paper §3.3), the text and video baselines (§4.1–4.2), and the
tool-using agent (§4.3). The oracle-evidence experiment (§5) is a set of scripts
outside the package, in [`experiments/evidence_given/`](../../experiments/evidence_given/README.md).

## Entry point

Installing the package (`pip install -e .`) provides one command, `lfvqa`.
Running it with no arguments lists every stage in pipeline order, and
`lfvqa <stage> <args...>` is exactly `python -m <module> <args...>`:

```bash
lfvqa                                   # list every stage
lfvqa evaluate --help                   # one stage's own options
lfvqa zeroshot --gran fast --limit 5    # same as python -m lfvqa.experiments.zeroshot ...
```

The stage → module map is the `STAGES` table in [`cli.py`](cli.py).

## Where files go

[`paths.py`](paths.py) is the only module that knows filesystem locations.
Every stage writes under one `data/` tree at the repo root (override with
`LFVQA_DATA_ROOT`); the LLM response cache is `.cache/` (`LFVQA_CACHE_DIR`).
Each sub-tree also has its own override (`LFVQA_BELIEFS_DIR`,
`LFVQA_CAPTIONS_DIR`, ...). The main locations:

| Path | Written by |
|---|---|
| `data/scripts/`, `data/beliefs/`, `data/characters/`, `data/subtitles/`, `data/index/` | dataset: parsing, beliefs, cast lists, subtitles, alignment |
| `data/qa/` | dataset: context packs, drafted questions, reference answers, verified rubrics (`data/qa/claims/`) |
| `data/video/` | you: one `<film>.mp4` per film (not distributed) |
| `data/segments/`, `data/media/`, `data/captions/`, `data/identity/`, `data/faces/`, `data/rosters/`, `data/filmreel/` | baselines and character identity |
| `data/embeddings/`, `data/runs/` | the agent: clip index and run outputs |

## Layout

| Path | What it holds |
|---|---|
| [`cli.py`](cli.py) | the `lfvqa` dispatcher (stage name → module) |
| [`paths.py`](paths.py) | every filesystem location, each overridable by an environment variable |
| [`common/`](common/README.md) | shared machinery: OpenAI and vLLM clients, Batch API helpers, response cache, prompt rendering, logging, Slurm job generation |
| [`dataset/`](dataset/README.md) | dataset construction (§3.1–3.2): screenplay parsing, subtitles and alignment, belief extraction, question/answer/rubric generation |
| [`metric/`](metric/README.md) | the evaluation metric (§3.3) and `lfvqa evaluate` |
| [`identity/`](identity/README.md) | who is on screen: face detection, tracking, clustering and naming |
| [`baselines/`](baselines/README.md) | text baselines (screenplay, subtitles, captions, closed-book) and whole-film video baselines (§4.1–4.2) |
| [`experiments/`](experiments/README.md) | the tool-using agent at three tool tiers (§4.3) |

See [MANUAL.md](../../MANUAL.md) for every stage in order, with its command and output.
