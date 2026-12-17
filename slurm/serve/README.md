# slurm/serve — local vLLM server launchers

Start a local [vLLM](https://docs.vllm.ai) OpenAI-compatible server that the
pipeline's Qwen client (`src/lfvqa/common/qwen/client.py`) talks to. The client connects
via `VLLM_BASE_URL` (default `http://localhost:8000/v1`).

| Script | GPUs | Default `CUDA_VISIBLE_DEVICES` | Default `TP_SIZE` |
| --- | --- | --- | --- |
| `vllm_1gpu.sh` | 1× A100 80GB | `0` | `1` |
| `vllm_2gpu.sh` | 2× A100 80GB | `0,1` | `2` |
| `start_server.sh` | dispatcher → 1 or 2 | (forwards) | (forwards) |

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
encoder so one server handles image + text).

HuggingFace / vLLM caches default under `/scratch/$USER/` (see the scripts).

To enable tool calling:

```bash
EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser qwen3_coder" \
    slurm/serve/vllm.sh Qwen/Qwen3.5-27B
```
