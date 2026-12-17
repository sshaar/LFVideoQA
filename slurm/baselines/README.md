# slurm/baselines: baseline jobs

Batch jobs for the text and video baselines (paper §4.1, §4.2): cutting films
into segments, identifying characters, captioning, building transcripts,
answering, and the whole-film video arms. Every script sources
[`slurm/_lib.sh`](../_lib.sh) (except `judge-and-score.sbatch`, which activates
conda itself). Submit from the repo root, for example
`sbatch slurm/baselines/filmqa.sbatch --film sinners-2025`. Arguments after the
script name go to the stage unless the table says otherwise. Films must already
be at data/video/&lt;film-slug&gt;.mp4.

"GPUs" is what the `#SBATCH` header asks for. "none (submit-time)" means the
header asks for no GPU on purpose, and you add `--gres` when you submit, sized
to the model. Jobs that start their own vLLM server pick a port from the job id
(override with `LFVQA_PORT`), keep weights under `HF_HOME` (default
/scratch/$USER/huggingface), and stop the server when they exit.

| Script | What it runs | GPUs | Key env vars / arguments |
|---|---|---|---|
| `segments.sbatch` | `lfvqa segments.detect` then `lfvqa segments.media` for the films given | none | `MODE` (`video` or `keyframes`); args such as `--film <slug>` |
| `segments-array.sbatch` | the same two stages as a job array, one film per task | none | `FILMS_FILE` (one slug per line, required), `STRATEGY`, `MODE`; submit with `--array=0-N%8` |
| `prefetch-weights.sbatch` | `lfvqa baselines.prefetch`: download model weights without holding a GPU | none | registry keys as args (default: every model needing at most 2 GPUs) |
| `identity.sbatch` | `lfvqa identity` (`lfvqa.identity.run`): detect, track, cluster and name faces | none (submit-time, optional) | `--all` or `--films <slug>...`; `INSIGHTFACE_HOME`, `ORT_GPU_VERSION`. Runs on CPU too, more slowly. |
| `annotate.sbatch` | `lfvqa annotate` (`lfvqa.baselines.annotated.run`): draw character names onto each clip | none (submit-time, optional) | `--all` or `--films <slug>...`; `INSIGHTFACE_HOME`, `ORT_GPU_VERSION` |
| `cluster-films.sbatch` | `lfvqa cluster`: whole-film face clustering for the agent's `cluster` identity tier | none | film slugs as args (default: every film with video and questions). See note below. |
| `caption.sbatch` | `lfvqa caption` (`lfvqa.baselines.captions.caption`) against a server you started separately | none | `VLLM_BASE_URL` (required; a [`slurm/serve/caption-vlm.sbatch`](../serve/caption-vlm.sbatch) server) |
| `fast-precompute.sbatch` | serves Qwen3.6-35B-A3B and runs `lfvqa caption --identity none` per film (the captions the agent's fast tier reads) | 2 × A100 80GB | `FILMS` (required), `MODEL`, `TP`, `MAX_LEN` |
| `caption-gemma4.sbatch` | serves a Gemma 4 captioner and runs `lfvqa caption` per film and identity tier | 1 × A100 80GB | `FILMS` or `FILMS_FILE`, `MODEL`, `TIERS`, `STRATEGY`, `MODE`, `CONCURRENCY`, `NUM_FRAMES`, `CAPTION_EXTRA`. Needs a newer vLLM environment (registry default `vllm019`). |
| `ladder.sbatch` | serves one VLM, captions at each identity tier, then answers `lfvqa textqa.run` from its own transcripts and from subtitles | none (submit-time) | `<registry-key> --films ... [--tiers ...] [--rounds N] [--limit N]`. Normally submitted by `lfvqa baselines submit`. See note below. |
| `textqa.sbatch` | `lfvqa textqa.run` then `lfvqa.baselines.textqa.score --all-arms` | none | `ANSWERER` (`openai`, the default, replays Batch API results from cache; or `local` with `VLLM_BASE_URL`) |
| `textqa-self.sbatch` | one model answers from its own captions, subtitles, the screenplay and the screenplay summary | 1 × A100 80GB | `MODEL` (required), `SOURCES`, `FILMS` or `FILMS_FILE`, `QUESTIONS`, `RUN_NAME`, `TP`, `MAX_LEN`, `MAX_CONTEXT` |
| `textqa-answerer.sbatch` | one fixed reader answers from every captioner's transcripts | 2 × A100 80GB | `ANSWERER` (required), `CAPTIONERS`, `SHAPES`, `ARMS`, `FILMS` or `FILMS_FILE`, `QUESTIONS`, `RUN_NAME` |
| `textqa-slate.sbatch` | one model captions every film and answers on `srt`, `vlm` and `vlm+srt` | 2 × A100 80GB | `MODEL_KEY`, `SOURCES`, `TIERS`, `VLM_FILMS`, `QUESTIONS`, `RUN_NAME` |
| `textqa-closedbook.sbatch` | the closed-book arms `--source title` and `title-summary` (optionally `question`) | 1 × A100 80GB | `MODEL` (required), `ARMS`, `FILMS`, `QUESTIONS`, `RUN_NAME`; ask for 2 GPUs for `qwen3.6-35b-a3b` |
| `answer-sweep.sbatch` | holds transcripts fixed and serves several readers in turn, each running `lfvqa textqa.run` | none (submit-time, 1 GPU) | `--films <slug>...` (required), `READERS`, `LFVQA_SWEEP_SCOPE` (`primary` or `all`), `LFVQA_PRIMARY` |
| `filmqa.sbatch` | builds reels, starts vLLM with the flags from `lfvqa filmqa.run --print-serve-plan`, then runs `lfvqa filmqa.run` (one arm) | 2 GPUs | arm flags as args (`--film`, `--fps`, `--no-subtitles`, `--model`, ...); `GPU_MEM_UTIL`, `MM_CACHE_GB`, `VLLM_PORT`, `LFVQA_SCRATCH` |
| `filmqa-both.sbatch` | the same, but runs the arm without and with subtitles against one server | 2 GPUs | as `filmqa.sbatch`; do not pass `--no-subtitles` |
| `judge-and-score.sbatch` | serves a local judge, then calibrates rubrics and scores every text arm | 1 GPU | `LFVQA_JUDGE_MODEL`, `LFVQA_JUDGE_PORT`, `LFVQA_FILMS`, `LFVQA_CALIBRATE`. See note below. |

All paths in the first column are under `slurm/baselines/`. `filmqa.sbatch` and
`filmqa-both.sbatch` start the server through [`slurm/serve/vllm.sh`](../serve/vllm.sh).
Grade any run with `lfvqa qa.claims --grade <run-dir>/answers.jsonl`.

**Note.** A few jobs call stages through `python -m lfvqa.cli <name>` that this
release's `lfvqa` dispatcher does not register: `cluster` (`cluster-films.sbatch`),
`identify` and `exemplars` (`ladder.sbatch`, only with the `identify` tiers), and
`qa.selftest` and `textqa.score` (`judge-and-score.sbatch`). Those steps fail as
written. `textqa.score` and `qa.selftest` can be run as
`python -m lfvqa.baselines.textqa.score` and `python -m lfvqa.dataset.qa.selftest`.

## Adapting to your cluster

These scripts are examples from the cluster the paper was run on. The partition
(none is set; pass `sbatch -p <partition>`), the conda environment names
(`vllm017`, and `vllm019` for Gemma 4), the GPU type in `--gres`
(`nvidia_a100-sxm4-80gb`), memory, time limits and scratch paths are all
specific to it. Change them to match yours.
