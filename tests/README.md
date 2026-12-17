# tests

The pytest suite. It needs no network access, no GPU and no model server:
model calls are replaced by canned responses or fakes (for example the
`FakeHost` tool host in `tests/experiments/conftest.py`), and the inputs are
small synthetic records or the fixture in `tests/fixtures/qa_v2/`.

```bash
pip install -e ".[dev]"
pytest -q                 # or: make test
pytest -q tests/qa        # one group
```

`pyproject.toml` sets `testpaths = ["tests"]` and puts `src/` on the path, so
run it from the repo root.

## Groups

| Path | What it covers |
|---|---|
| `tests/qa/` | Question, answer and rubric generation (paper §3.2) and the claim metric: context packs and the pack gate, drafting prompts, question lints, curation, example ids, rubric scoping, claim verification and grading, the screenplay and summary gates, lexical and text-similarity proxies. |
| `tests/test_metric.py` | The released metric (`src/lfvqa/metric/scores.py`) against the paper's formulas and the results-table builder. |
| `tests/test_qa_factuality.py` | Factuality scoring of answers. |
| `tests/test_align.py`, `tests/test_subtitles.py` | Subtitle title matching and verification, and the subtitle–screenplay alignment index. |
| `tests/test_baselines.py`, `tests/test_baselines_video.py` | Segmentation, sampling, transcripts and context planning; end-to-end video handling on a synthetic film built with ffmpeg. |
| `tests/test_identity_spine.py`, `tests/test_annotated.py` | Character identification (face tracks to the identity table) and drawing names onto clips. |
| `tests/test_baseline_arms.py`, `tests/test_textqa_arm_merge.py`, `tests/test_textqa_closedbook.py`, `tests/test_model_registry_sweep.py` | Text-baseline arms, their ids and caching, closed-book arms, and the model registry. |
| `tests/test_filmqa.py` | The whole-film video baseline: frame and pixel arithmetic, arm ids, and the server settings the run checks. |
| `tests/test_llm_transport.py` | Which LLM transport a pass uses. |
| `tests/experiments/` | The tool-using agent (paper §4.3): each tool (`subtitle_search`, `find_clips`, `vqa`, `character_presence`, `browse_timeline`, `transcribe`) at its tiers and their agreement, the router, the environment and budget rules, the agent loop, clip cutting, schemas, the eval runner and zero-shot runs. |
| `tests/test_evidence_given.py` | The oracle-evidence experiment in `experiments/evidence_given/` (paper §5). |
| `tests/common/` | The tool-result cache. |
| `tests/test_docs_refs.py` | Every file path and `lfvqa` module named in `README.md`, `MANUAL.md` and `slurm/README.md` exists. |
| `tests/fixtures/` | Test data: a small hand-written set of agent examples. |

## Tests that skip

Some tests need things a fresh clone does not have, and skip rather than fail
without them:

- `tests/test_baselines_video.py` needs `ffmpeg` on `PATH` and the `scenedetect`
  and `av` packages (`pip install -e ".[video]"`).
- `tests/test_evidence_given.py`, parts of `tests/experiments/test_zeroshot.py`,
  `tests/test_textqa_closedbook.py` and `tests/test_baseline_arms.py` need the
  dataset or run outputs under data/ (or `LFVQA_DATA_ROOT`).
- One test in `tests/test_metric.py` skips if the table builder in `tools/`
  cannot be imported.
