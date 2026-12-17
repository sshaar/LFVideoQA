# slurm/serve — local vLLM server launchers

Start a local [vLLM](https://docs.vllm.ai) OpenAI-compatible server that the
pipeline's Qwen client (`src/lfvqa/common/qwen/client.py`) talks to. The client connects
via `VLLM_BASE_URL` (default `http://localhost:8000/v1`).

Submit the `.sbatch` files from the repo root (`sbatch slurm/serve/judge-vllm.sbatch`);
run the `.sh` files on a node that already has GPUs (inside `salloc`, or from
another job).

## Files

| File | What it serves | GPUs | Port | Key env vars |
| --- | --- | --- | --- | --- |
| `policy-vllm.sbatch` | the agent policy, served exactly as [`slurm/experiments/zeroshot-gran.sbatch`](../experiments/zeroshot-gran.sbatch) serves it (`--tool-call-parser qwen3_xml`, no reasoning parser, prefix caching), with no sweep attached | 2 × A100 80GB | job-derived | `POLICY` (default `Qwen/Qwen3.6-35B-A3B`), `TP`, `MAX_LEN`, `MM=1` for the regular tier (multimodal), `LFVQA_PORT` |
| `caption-vlm.sbatch` | the captioner, also the regular tier's tool VLM | 1 GPU | 8857 | `MODEL` (default `Qwen/Qwen3.6-27B`), `TP`, `MAX_LEN`, `MAX_SEQS` |
| `judge-vllm.sbatch` | a local judge (`Qwen/Qwen3.5-27B`) for agent eval, on its own endpoint | 1 GPU | 8856 | none; then set `LFVQA_JUDGE_BASE_URL` and `LFVQA_JUDGE_MODEL` |
| `asr-vllm.sbatch` | an ASR model for the speech tools | 1 GPU | 8858 | `MODEL` (default `Qwen/Qwen3-ASR`); then set `LFVQA_ASR_BASE_URL` |
| `agent-vllm.sbatch` | a 1-GPU tool-calling server; it calls a scripts/serve_qwen.sh wrapper that is not in this release, so use `policy-vllm.sbatch` or run `agent-vllm.sh` directly | 1 GPU | 8000 | `MODEL` |
| `agent-vllm.sh` | wraps `vllm.sh` with `GPUS=1`, `PORT=8000` and tool calling on (`qwen3_coder` parser) | 1 | 8000 | `LFVQA_MAIN_MODEL` or first argument (default `Qwen/Qwen3.5-4B`), `PORT`, `GPUS` |
| `vllm.sh` | dispatcher: forwards to `vllm_1gpu.sh` or `vllm_2gpu.sh` | `GPUS` (default 2) | `PORT` | see below |
| `vllm_1gpu.sh` | sized launcher for 1× A100 80GB, default `CUDA_VISIBLE_DEVICES=0`, default `TP_SIZE=1` | 1 | 8000 | see below |
| `vllm_2gpu.sh` | sized launcher for 2× A100 80GB, default `CUDA_VISIBLE_DEVICES=0,1`, default `TP_SIZE=2` | 2 | 8000 | see below |
| `pick_free_port.sh` | prints a TCP port nothing is listening on, scanning forward from a start port (`pick_free_port.sh [START] [RANGE]`) | — | — | — |

The ports of the long-running servers differ so that several can share a node.
[`slurm/baselines/filmqa.sbatch`](../baselines/filmqa.sbatch) starts its own
server through `vllm.sh` and `pick_free_port.sh`.

## Usage

```bash
# 2 GPUs (default)
slurm/serve/vllm.sh Qwen/Qwen3.5-27B
# 1 GPU
GPUS=1 slurm/serve/vllm.sh Qwen/Qwen3.5-27B-GPTQ-Int4
# or call a sized script directly
slurm/serve/vllm_1gpu.sh Qwen/Qwen3.5-9B
```

Both sized scripts auto-select per-variant presets (tensor-parallel size,
dtype, quantization, `max-model-len`, gpu-mem-util) for Qwen3.5 models, tuned
for A100 80GB. Any env var overrides a preset.

## Env overrides (all optional)

`MODEL`, `PORT` (8000), `HOST` (0.0.0.0), `TP_SIZE`, `GPU_MEM_UTIL`,
`MAX_MODEL_LEN`, `MAX_NUM_SEQS` (256), `DTYPE`, `QUANT`, `API_KEY` (`EMPTY`),
`CUDA_VISIBLE_DEVICES`, `EXTRA_ARGS`, `ALLOW_OVERSIZE=1`,
`LANGUAGE_MODEL_ONLY` (Qwen3.5: `1` default = text-only; `0` keeps the vision
encoder so one server handles image + text). `vllm_2gpu.sh` also reads
`ALLOWED_LOCAL_MEDIA_PATH`, `MM_CACHE_GB`, `ENABLE_PREFIX_CACHING=1` and
`EXTRA_ARGS_FILE` (one extra flag per line).

HuggingFace / vLLM caches default under `/scratch/$USER/` (`LFVQA_SCRATCH`
overrides it; see the scripts).

To enable tool calling:

```bash
EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser qwen3_xml" \
    slurm/serve/vllm.sh Qwen/Qwen3.5-27B
```

For the agent policy the parser must be `qwen3_xml` and no `--reasoning-parser`
may be set; see [MANUAL.md](../../MANUAL.md#troubleshooting). The Qwen3.5
presets in the sized scripts add `--reasoning-parser qwen3`, so serve the policy
with `policy-vllm.sbatch` rather than through `vllm.sh`.

## Adapting to your cluster

These scripts are examples from the cluster the paper was run on. The partition
(none is set; pass `sbatch -p <partition>`), the conda environment name
(`vllm017`), the GPU requests (`--gres`, including the A100 type in
`policy-vllm.sbatch`), the presets sized for A100 80GB, and the `/scratch`
cache paths are all specific to it. Change them to match yours.
