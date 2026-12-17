#!/usr/bin/env bash
# Launch a vLLM OpenAI-compatible server on the local node using a SINGLE A100 80GB.
#
# Usage:
#   ./vllm_1gpu.sh [MODEL]
#
# For Qwen3.5 models, per-variant presets (TP, dtype, quantization, max-model-len)
# are auto-selected for 1× A100 80GB. Any env override below wins over a preset.
#
# Env overrides (all optional):
#   MODEL                 HF id or local path                 (default: Qwen/Qwen2.5-7B-Instruct)
#   PORT                  server port                         (default: 8000)
#   HOST                  server bind host                    (default: 0.0.0.0)
#   TP_SIZE               tensor-parallel size                (preset or 1)
#   GPU_MEM_UTIL          fraction of VRAM per GPU            (preset or 0.90)
#   MAX_MODEL_LEN         max sequence length                 (preset or 32768)
#   MAX_NUM_SEQS          max concurrent sequences            (default: 256)
#   DTYPE                 model dtype                         (preset or bfloat16)
#   QUANT                 --quantization value (moe_wna16, fp8, ...)    (preset or none)
#   API_KEY               require this bearer token           (default: "EMPTY")
#   CUDA_VISIBLE_DEVICES  which GPU to expose to vLLM         (default: 0)
#   EXTRA_ARGS            anything else forwarded to vllm (e.g. tool-call flags)
#   ALLOW_OVERSIZE=1      skip the fits-on-1xA100 sanity check
#   LANGUAGE_MODEL_ONLY   for Qwen3.5: 1 (default) serves text-only; 0 keeps vision
#
# Qwen3.5 presets follow the official model-card vLLM commands:
#   --reasoning-parser qwen3   (thinking mode)
#   --language-model-only      (skip vision encoder — text-only)
#   --quantization moe_wna16   (all GPTQ-Int4 variants, dense or MoE)
# To enable tool calling, add via EXTRA_ARGS:
#   EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser qwen3_coder"
#
# All HuggingFace / vLLM caches live under ${LFVQA_SCRATCH:-/scratch/$USER}/.

set -euo pipefail

export PYTHONNOUSERSITE=1

SCRATCH=${LFVQA_SCRATCH:-/scratch/$USER}
export HF_HOME="${HF_HOME:-$SCRATCH/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$SCRATCH/lfvqa/vllm_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SCRATCH/.cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SCRATCH/.cache/triton}"
export TORCH_HOME="${TORCH_HOME:-$SCRATCH/.cache/torch}"
mkdir -p "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" "$VLLM_CACHE_ROOT" \
         "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCH_HOME"

MODEL="${1:-${MODEL:-Qwen/Qwen2.5-7B-Instruct}}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
API_KEY="${API_KEY:-EMPTY}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Qwen3.5 presets for 1× A100 80GB (80 GB total VRAM), text-only mode.
# BF16 weight sizing: 397B≈800G, 122B≈244G, 35B≈70G, 27B≈54G, 9B≈18G, 4B≈8G, 2B≈4G, 0.8B≈1.6G.
# GPTQ-Int4 ≈ 1/4 of BF16. FP8 ≈ 1/2 but A100 (Ampere) has no native FP8 tensor cores —
#   vLLM dequants FP8 → BF16 at load, so FP8 ≈ BF16 in memory on A100.
# Native context is 262144; reduced below to leave room for KV cache.
# With a single 80GB card, max-model-len is trimmed harder than the 2-GPU presets
# to leave headroom for the KV cache after weights load.
preset_tp=""
preset_max_len=""
preset_dtype=""
preset_quant=""
preset_gpu_mem=""
preset_is_qwen35=0

case "$MODEL" in
    # --- 397B: nowhere close to fitting on 1× A100 80GB ---
    *Qwen3.5-397B-A17B*)
        echo "ERROR: $MODEL does not fit on 1× A100 80GB (need ≥4× H100 80GB or 8× A100 80GB)." >&2
        echo "       Use Qwen3.5-35B-A3B-GPTQ-Int4 or smaller." >&2
        exit 1
        ;;

    # --- 122B-A10B: even GPTQ-Int4 (~61 GB weights) is too tight on one card ---
    *Qwen3.5-122B-A10B-GPTQ-Int4*)
        if [[ "${ALLOW_OVERSIZE:-0}" != "1" ]]; then
            echo "ERROR: $MODEL is too tight on 1× A100 80GB." >&2
            echo "       GPTQ-Int4 weights ~61 GB leave little room for the KV cache on one card." >&2
            echo "       Use Qwen3.5-35B-A3B-GPTQ-Int4 or smaller, or ALLOW_OVERSIZE=1 to try anyway." >&2
            exit 1
        fi
        preset_tp=1; preset_max_len=8192; preset_dtype=bfloat16; preset_gpu_mem=0.95
        preset_quant=moe_wna16
        preset_is_qwen35=1
        ;;
    *Qwen3.5-122B-A10B-FP8*|*Qwen3.5-122B-A10B*)
        echo "ERROR: $MODEL won't fit on 1× A100 80GB." >&2
        echo "       BF16 weights ~244 GB; FP8 on A100 dequants to BF16 (~244 GB)." >&2
        echo "       Use Qwen3.5-122B-A10B-GPTQ-Int4 with ALLOW_OVERSIZE=1, or a smaller model." >&2
        exit 1
        ;;

    # --- 35B-A3B (MoE) ---
    *Qwen3.5-35B-A3B-GPTQ-Int4*)
        # ~17.5 GB weights — fits comfortably on one card.
        preset_tp=1; preset_max_len=131072; preset_dtype=bfloat16
        preset_quant=moe_wna16
        preset_is_qwen35=1
        ;;
    *Qwen3.5-35B-A3B-FP8*|*Qwen3.5-35B-A3B*)
        # BF16/FP8-dequant weights ~70 GB — won't fit cleanly with a KV cache on one card.
        if [[ "${ALLOW_OVERSIZE:-0}" != "1" ]]; then
            echo "ERROR: $MODEL won't fit cleanly on 1× A100 80GB (~70 GB weights)." >&2
            echo "       Use Qwen3.5-35B-A3B-GPTQ-Int4, or ALLOW_OVERSIZE=1 to try anyway." >&2
            exit 1
        fi
        echo "WARNING: $MODEL is extremely tight on one card; KV cache will be minimal." >&2
        case "$MODEL" in
            *FP8*)
                echo "WARNING: FP8 has no native A100 compute; vLLM dequants to BF16 (slower, ~2× memory)." >&2
                preset_dtype=auto; preset_quant=fp8 ;;
            *) preset_dtype=bfloat16 ;;
        esac
        preset_tp=1; preset_max_len=4096; preset_gpu_mem=0.97
        preset_is_qwen35=1
        ;;

    # --- 27B (dense) ---
    *Qwen3.5-27B-GPTQ-Int4*)
        # ~13.5 GB weights — fits comfortably on one card. DENSE gptq checkpoint:
        # use the gptq/marlin kernel, NOT moe_wna16 — the MoE weight-only kernel loads
        # this dense checkpoint's weights wrong and the model emits pure garbage
        # ("!!!!"). moe_wna16 stays correct for the MoE variants (35B-A3B, 122B-A10B).
        preset_tp=1; preset_max_len=131072; preset_dtype=bfloat16
        preset_quant=gptq_marlin
        preset_is_qwen35=1
        ;;
    *Qwen3.5-27B-FP8*)
        # FP8 dequants to BF16 (~54 GB) on A100 — same footprint/KV pool as the BF16
        # preset below, so the same 40960 window applies (16384 was too small for the
        # coref + describe stages; see the BF16 27B case for the token math).
        echo "WARNING: FP8 has no native A100 compute; vLLM dequants to BF16 (slower, ~2× memory)." >&2
        preset_tp=1; preset_max_len=22000; preset_dtype=auto; preset_gpu_mem=0.95
        preset_quant=fp8
        preset_is_qwen35=1
        ;;
    *Qwen3.5-27B*)
        # ~54 GB BF16 weights leave a ~22 GiB / ~90k-token KV pool at gpu_mem=0.95
        # (measured). max-model-len only caps PER-REQUEST length, not the pool, so
        # 40960 is safe (~2.2 full-length requests fit) and clears the script-parsing
        # stages that 16384 wasn't big enough for: coreference reserves 12288 output
        # tokens, and a lead character's describe prompt packs ~15k input tokens —
        # either + the other side blew past a 16384 window. Native context is 262144.
        preset_tp=1; preset_max_len=22000; preset_dtype=bfloat16; preset_gpu_mem=0.95
        preset_is_qwen35=1
        ;;

    # --- Small dense models (fit easily, TP=1) ---
    *Qwen3.5-9B-FP8*)
        echo "WARNING: FP8 has no native A100 compute; vLLM dequants to BF16." >&2
        preset_tp=1; preset_max_len=131072; preset_dtype=auto
        preset_quant=fp8
        preset_is_qwen35=1
        ;;
    *Qwen3.5-9B*)
        preset_tp=1; preset_max_len=131072; preset_dtype=bfloat16
        preset_is_qwen35=1
        ;;
    *Qwen3.5-4B*|*Qwen3.5-2B*|*Qwen3.5-0.8B*)
        preset_tp=1; preset_max_len=131072; preset_dtype=bfloat16
        preset_is_qwen35=1
        ;;
esac

TP_SIZE="${TP_SIZE:-${preset_tp:-1}}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-${preset_gpu_mem:-0.90}}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-${preset_max_len:-32768}}"
DTYPE="${DTYPE:-${preset_dtype:-bfloat16}}"
QUANT="${QUANT:-${preset_quant:-}}"

echo "==[ vLLM server (1× A100 80GB) ]=="
echo "  model:         $MODEL"
echo "  host:port:     $HOST:$PORT"
echo "  TP size:       $TP_SIZE  (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
echo "  dtype:         $DTYPE"
echo "  quantization:  ${QUANT:-<none>}"
echo "  max-model-len: $MAX_MODEL_LEN"
echo "  max-num-seqs:  $MAX_NUM_SEQS"
echo "  gpu-mem-util:  $GPU_MEM_UTIL"
echo "  HF_HOME:       $HF_HOME"
echo "  VLLM_CACHE:    $VLLM_CACHE_ROOT"
echo "=================================="

ARGS=(
    --host "$HOST"
    --port "$PORT"
    --tensor-parallel-size "$TP_SIZE"
    --dtype "$DTYPE"
    --max-model-len "$MAX_MODEL_LEN"
    --max-num-seqs "$MAX_NUM_SEQS"
    --gpu-memory-utilization "$GPU_MEM_UTIL"
    --api-key "$API_KEY"
    --download-dir "$HUGGINGFACE_HUB_CACHE"
)
[[ -n "$QUANT" ]] && ARGS+=(--quantization "$QUANT")
# Serve the loaded weights under a DIFFERENT public model id (e.g. serve a GPTQ-Int4
# checkpoint as "Qwen/Qwen3.5-27B") so clients and the response cache keep the original
# model's namespace and reuse its already-cached calls. Set via SERVED_MODEL_NAME.
[[ -n "${SERVED_MODEL_NAME:-}" ]] && ARGS+=(--served-model-name "$SERVED_MODEL_NAME")
# Qwen3.5 model-card flags: thinking-mode parser, plus (by default) skip the
# vision encoder for a text-only server. Qwen3.5 is multimodal, so set
# LANGUAGE_MODEL_ONLY=0 to keep vision and serve image + text from one server.
if [[ "$preset_is_qwen35" == "1" ]]; then
    ARGS+=(--reasoning-parser qwen3)
    [[ "${LANGUAGE_MODEL_ONLY:-1}" == "1" ]] && ARGS+=(--language-model-only)
fi

echo "Running ..."
echo "    vllm serve $MODEL ${ARGS[@]} ${EXTRA_ARGS:-}"

exec vllm serve "$MODEL" "${ARGS[@]}" ${EXTRA_ARGS:-}
