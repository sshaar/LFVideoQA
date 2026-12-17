# `lfvqa.baselines`: text and video baselines (Part 2)

This package holds the non-agentic baselines of LF-VideoQA. Each one answers the
belief questions from a fixed input, with no tools and no retrieval at answer time:

- **Text baselines (paper §4.1).** The film becomes one time-ordered text document
  (the screenplay as an oracle, the subtitles, VLM captions, or captions with
  subtitles), and a text model answers from that document alone. The closed-book
  arms give the model only the film's title, or nothing at all.
- **Video captions (paper §4.1; character identification in the appendix).** The
  film is cut into 10-second segments, the characters on screen are identified and
  their names drawn onto each clip, and a VLM captions every clip.
- **Whole-film video baselines (paper §4.2).** A long-context VLM watches the whole
  film, downsampled and without audio, and answers each question, with or without
  the subtitles as text.

All arms write answers in one format under `data/runs/<run-name>/<arm>/answers.jsonl`,
so they are graded by the same metric as every other system (`lfvqa qa.claims --grade`
or `lfvqa evaluate`; see [`src/lfvqa/metric/`](../metric/)).

## Pipeline

```
data/video/<film-slug>.mp4
  ├─ segments.detect ─► segments.media ─┐
  │        └─ identity ─► annotate ─────┴─► caption ─► textqa.transcript ─► textqa.run
  │                                                    (also: srt, script, closed-book)
  └─ filmqa.reel ─► filmqa.run
```

The repository ships no video. Put each film at `data/video/<film-slug>.mp4` (or set
`$LFVQA_VIDEO_DIR`). Every location is defined in `src/lfvqa/paths.py`.

## Commands

| Command | What it does |
|---|---|
| `lfvqa baselines {status,plan,results,submit}` | Report what exists per film and stage, list the arm matrix, and queue missing arms on Slurm |
| `lfvqa baselines.prefetch` | Download captioner weights without holding a GPU |
| `lfvqa segments.detect`, `lfvqa segments.media` | See [segments/](segments/README.md) |
| `lfvqa identity` | See [`src/lfvqa/identity/`](../identity/README.md) |
| `lfvqa annotate` | See [annotated/](annotated/README.md) |
| `lfvqa caption` | See [captions/](captions/README.md) |
| `lfvqa textqa.transcript`, `textqa.run`, `textqa.batch` | See [textqa/](textqa/README.md) |
| `lfvqa filmqa.reel`, `filmqa.run` | See [filmqa/](filmqa/README.md) |

```bash
lfvqa baselines status                      # what exists on disk, per film and stage
lfvqa baselines plan --films sinners-2025   # the arms, and which are missing
lfvqa baselines submit --dry-run            # print the sbatch lines without submitting
lfvqa baselines.prefetch --dry-run          # sizes, and which weights are already local
```

The Slurm jobs that `lfvqa baselines submit` queues are in `slurm/baselines/`.

## Files

| File | Description |
|---|---|
| `arms.py` | Defines an *arm* of the text baseline (transcript source, identity tier, segmentation, input mode, captioner, answerer) and its id, and the slices of the arm matrix |
| `models.py` | Registry of the open VLMs and answerers: Hugging Face id, video support, context length, GPU count and vLLM serve flags |
| `sweep.py` | `lfvqa baselines`: status, plan, results inventory and Slurm submission for the whole matrix |
| `prefetch.py` | `lfvqa baselines.prefetch`: download model weights ahead of the GPU job |
| `schemas.py` | Record types passed between stages (`Segment`, `Caption`, `TranscriptSegment`, `BaselineAnswer`); timestamps are seconds from the start of the film |
| [`segments/`](segments/README.md) | Cut a film into segments and extract each segment's clip or stills |
| [`annotated/`](annotated/README.md) | Draw recognised characters' names onto each segment's clip |
| [`captions/`](captions/README.md) | Caption each segment with a VLM |
| [`textqa/`](textqa/README.md) | Build the text document for each arm and answer the questions from it |
| [`filmqa/`](filmqa/README.md) | Whole-film video baseline |

Character identification lives in a sibling package, [`src/lfvqa/identity/`](../identity/README.md),
because the agent's tools use it too.
