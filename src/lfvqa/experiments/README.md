# `lfvqa.experiments`: the tool-using agent

The agent of paper §4.3. A language model answers each LF-VideoQA question by
calling video tools under a fixed budget (16 tool calls by default), then writes
a short answer that is graded on the same rubrics as every other system. At inference the agent sees only the film id, the question and the tool
list: no screenplay or other metadata.

There are six tools: `browse_timeline`, `find_clips`, `subtitle_search`,
`transcribe`, `character_presence` and `vqa` ([tools/](tools/README.md)). Each has
one contract (arguments, observation shape, limits) and up to three
realizations, chosen per tool by a granularity (`--gran`). The tiers are:

| `--gran` | Paper | Tools are answered from |
|---|---|---|
| `regular` | Regular | the film itself: a VLM over a clip cut at call time, SigLIP-2 clip embeddings, the subtitle track, face tracks |
| `fast` | Fast | artifacts precomputed once per film: 10-second captions, subtitle text on a 10 s grid, face tracks (`browse_timeline` and `vqa` have a text model read the captions) |
| `gold` | Oracle | the time-stamped screenplay (scene text, direction lines, scene casts) aligned to the film |

`--gran-override TOOL=GRAN` moves a single tool to another tier, and
`--drop-tool` removes tools.

## Inputs and outputs

Read (all under `data/`, see [`../paths.py`](../paths.py)):
- questions: `data/qa/claims/dataset.jsonl` by default (`--questions` for any JSONL with `film_id` and `question`);
- every tier: the per-film alignment index `data/index/<film>/` (subtitle cues, scene windows);
- `fast`: `data/captions/<film>/`, `data/identity/<film>/`, `data/characters/<film>_characters.json`;
- `regular`: `data/video/<film>.mp4`, the clip index `data/embeddings/<film>/` (built by `lfvqa embed.clips`), and the face-identity table also used by `fast`; cut clips are cached under `data/media/env/<film>/`;
- `gold`: the alignment index and the parsed screenplay in `data/scripts/<film>/`.

Written: `lfvqa zeroshot` writes one directory per configuration ("arm") under
`data/runs/agent-zeroshot/<arm>/` with `answers.jsonl` (one answer per question),
`rollouts.jsonl` (the full tool trail per question) and `provenance.json` (models,
tiers, tool inventory); `lfvqa zeroshot.score` adds `grades.jsonl` beside them.

Models are served with vLLM: the agent's model at `LFVQA_MAIN_BASE_URL`
(`slurm/serve/policy-vllm.sbatch`), and the tool VLM at `LFVQA_TOOL_BASE_URL` /
`LFVQA_TOOL_MODEL` (`slurm/serve/caption-vlm.sbatch`). Serve the agent with
`--enable-auto-tool-choice --tool-call-parser qwen3_xml` and without
`--reasoning-parser` (see [MANUAL.md](../../../MANUAL.md)).

## Commands

Stages `embed.clips`, `zeroshot`, `zeroshot.score`, `agent` and `eval` (modules below):

```bash
lfvqa embed.clips --all
lfvqa zeroshot --dry-run                                   # list films, questions and the arm id; calls nothing
lfvqa zeroshot --gran regular --concurrency 8
lfvqa zeroshot --gran fast --gran-override vqa=regular --budget 16
lfvqa zeroshot.score --all-arms --diagnostics-only
lfvqa zeroshot.score --all-arms --judge gpt-5.6-luna      # the paper's judge (hosted; needs OPENAI_API_KEY)
lfvqa zeroshot.score --arm <arm-id> --judge <judge-model> --judge-base-url http://<host>:<port>/v1
lfvqa agent --film sinners-2025 --question "..." --gran fast --out rollout.json
```

The paper's agent numbers were graded with `lfvqa zeroshot.score --judge
gpt-5.6-luna`, with `LFVQA_JUDGE_BASE_URL` unset so the call goes to the hosted
model. `zeroshot.score`'s default judge is a local `Qwen/Qwen3.5-27B` (served by
[`slurm/serve/judge-vllm.sbatch`](../../../slurm/serve/judge-vllm.sbatch)); its
scores are not comparable to the paper's.

## Modules

| Path | Description |
|---|---|
| [`env.py`](env.py) | `VideoQAEnv`: one film, one question, the tool budget and the trail; `reset` / `step(action)` / `rollout_record`. `make_router` builds the tool set for a tier map |
| [`zeroshot.py`](zeroshot.py) | `lfvqa zeroshot`: builds the arm (tier, models, budget, tools), runs every question, writes answers, rollouts and provenance; resumes by default |
| [`zeroshot_score.py`](zeroshot_score.py) | `lfvqa zeroshot.score`: answer diagnostics (premise denial, answer length vs. the reference, answers given with zero tool calls), then rubric grading |
| [`run_agent.py`](run_agent.py) | `lfvqa agent`: one question, for inspection |
| [`run_eval.py`](run_eval.py) | `lfvqa eval`: rollouts over a split from `configs/eval.yaml`, judged and compared to reference trails |
| [`embeddings.py`](embeddings.py) | `lfvqa embed.clips`: SigLIP-2 embeddings of every 10 s clip, one `.npz` per film |
| [`film.py`](film.py) | read-only view of one film's precomputed sources (captions, identity table, subtitle cues, cast list) for the `fast` tier |
| [`video.py`](video.py) | the `regular` tier's shared step: cut a span of the film (re-encoded, cached) and ask the tool VLM about it under a frame budget |
| [`schemas.py`](schemas.py) | typed tool arguments/observations and the trail records (`Step`, `QAExample`, `Rollout`) |
| [`tools/`](tools/README.md) | the six tools, each with its three realizations, plus the host, registry and router |
| [`agent/`](agent/README.md) | the agent loop, the model client and the chat-message builder |
| [`eval/`](eval/README.md) | answer judge and tool-trail metrics for `lfvqa eval` |
| [`data/`](data/) | loaders for the question / answer / reference-trail records read by `lfvqa agent --example` and `lfvqa eval` |
