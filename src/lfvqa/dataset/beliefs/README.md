# Belief annotation

Reads a parsed screenplay and records, scene by scene, what happens and what
each character believes, including what they believe about other characters'
beliefs (paper §3.1). These belief records are the source of every question,
reference answer and rubric claim in LF-VideoQA.

The annotation runs in passes:

| Pass | Output | What it records |
|---|---|---|
| 0 roster | `roster.json`, `roster_review.json` | Which characters get a belief timeline (drops crowds and non-agents) and merges aliases that coreference missed. Low-confidence merges are listed for review. |
| 1 events | `canonical.json` | Per scene: a summary and the atomic events, with who took part and who witnessed each one. |
| 2a first-order | `first_order.json` | Per (character, scene): presence, what they were told and inferred, false beliefs held, revisions, emotional state. |
| 2b meta-beliefs | `meta_beliefs.json` | Per (character, scene): beliefs about another character's beliefs, each with its source and the events it rests on. |
| V verify (optional) | `meta_beliefs.verified.json`, `meta_beliefs.rejects.json` | Drops meta-beliefs that their cited events do not support; the original file is kept. |

Pass 1 scenes are independent and run in parallel. Passes 2a and 2b are
sequential across scenes (each scene's prompt includes the character's belief
state so far) and parallel across characters within a scene. Pass 0 uses the
`qwen` backend; with `openai`, or with `--no-pass0`, the full resolved cast is used.

## Inputs and outputs

- Reads: `data/scripts/<film>/<model>/screenplay_resolved.json`, plus the
  `characters_resolved.json` and `characters_described.json` beside it (Pass 0),
  from [script parsing](../script_parsing/README.md).
- Writes: `data/beliefs/<film>/<model>/`, the files in the table above, and
  `rationale.json` (the model's reasoning traces, `qwen` backend).

## Commands

| Command | Module |
|---|---|
| `lfvqa beliefs.run` | `run.py`: all passes for one film |
| `lfvqa beliefs.corpus` | `run_corpus.py`: many films at once against one server (by default all films' Pass 1, then all Pass 2a, then all Pass 2b) |
| `lfvqa beliefs.submit` | `submit_jobs.py`: write and submit a Slurm job running `beliefs.corpus`, optionally split into shards |

```bash
# One film against a local vLLM server (VLLM_BASE_URL), or the OpenAI API by default
lfvqa beliefs.run data/scripts/<film>/<model>/screenplay_resolved.json --backend qwen
lfvqa beliefs.run data/scripts/<film>/<model>/screenplay_resolved.json --from pass2a --through pass2a

# Every resolved screenplay under data/scripts
lfvqa beliefs.corpus data/scripts --backend qwen --max-inflight 64

# On Slurm: serve Qwen inside each job, split the corpus over 6 GPUs, verify meta-beliefs
lfvqa beliefs.submit --serve --shards 6 --verify
```

Every model call is cached, so re-running resumes; films whose output already
exists are skipped unless `--force` is given. `--limit-scenes` and
`--limit-chars` make small test runs.

## Files

| File | Description |
|---|---|
| `run.py` | Entry point for one film: Pass 0, 1, 2a, 2b (and V with `--verify`). |
| `run_corpus.py` | Entry point for many films with a shared client and a global request cap. |
| `submit_jobs.py` | Slurm launcher; release-year ordering, sharding balanced by estimated work, optional in-job vLLM server. |
| `passes.py` | The pass runners: scene ordering, per-character fan-out, history threading. |
| `roster.py` | Pass 0: salience filtering and identity repair of the resolved cast. |
| `verify.py` | Pass V: semantic check that each meta-belief is supported by the events it cites. |
| `schemas.py` | Pydantic schemas for events, first-order updates and meta-beliefs (shared by both backends). |
| `screenplay.py` | Load the parsed screenplay and render scenes and rosters as prompt text. |
| `rendering.py` | Render belief objects as text for the `qwen` backend's prompts. |
| `qwen_parsers.py` | Parse the `qwen` backend's plain-text output into the schemas; drops meta-beliefs citing unknown events. |
| `belief_io.py` | Load and save the per-pass artifacts. |
| `layout.py` | Run-folder layout and artifact filenames. |
| `cli.py` | Shared command-line arguments for the entry points. |
| `backend/` | The two model backends (`openai_backend.py`, `qwen_backend.py`) behind one interface (`base.py`). |
| `prompts/` | Jinja prompt templates for each pass, one set per backend (`openai/`, `qwen/`). |
