#!/usr/bin/env bash
# Launch a vLLM OpenAI-compatible server on the local node.
#
# Usage:
#   ./start_server.sh [MODEL]
#
# For Qwen3.5 models, per-variant presets (TP, dtype, quantization, max-model-len)
# are auto-selected for 2× A100 80GB. Any env override below wins over a preset.
#
# Env overrides (all optional):
#   MODEL                 HF id or local path                 (default: Qwen/Qwen2.5-7B-Instruct)
#   PORT                  server port                         (default: 8000)
#   HOST                  server bind host                    (default: 0.0.0.0)
#   TP_SIZE               tensor-parallel size                (preset or 2)
#   GPU_MEM_UTIL          fraction of VRAM per GPU            (preset or 0.90)
#   MAX_MODEL_LEN         max sequence length                 (preset or 32768)
#   MAX_NUM_SEQS          max concurrent sequences            (default: 256)
#   DTYPE                 model dtype                         (preset or bfloat16)
#   QUANT                 --quantization value (moe_wna16, fp8, ...)    (preset or none)
#   API_KEY               require this bearer token           (default: "EMPTY")
#   CUDA_VISIBLE_DEVICES  which GPUs to expose to vLLM        (default: 0,1)
#   EXTRA_ARGS            anything else forwarded to vllm (e.g. tool-call flags)
#   ALLOW_OVERSIZE=1      skip the fits-on-2xA100 sanity check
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
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

# Qwen3.5 presets for 2× A100 80GB (160 GB total VRAM), text-only mode.
# BF16 weight sizing: 397B≈800G, 122B≈244G, 35B≈70G, 27B≈54G, 9B≈18G, 4B≈8G, 2B≈4G, 0.8B≈1.6G.
# GPTQ-Int4 ≈ 1/4 of BF16. FP8 ≈ 1/2 but A100 (Ampere) has no native FP8 tensor cores —
#   vLLM dequants FP8 → BF16 at load, so FP8 ≈ BF16 in memory on A100.
# Native context is 262144; reduced below to leave room for KV cache.
preset_tp=""
preset_max_len=""
preset_dtype=""
preset_quant=""
preset_gpu_mem=""
preset_is_qwen35=0
preset_is_qwen3vl=0

case "$MODEL" in
    # --- Qwen3-VL (the VL line, distinct from the Qwen3.5/3.6 omni checkpoints) ---
    # These are what the FULL-FILM baseline serves: only their vLLM modules
    # (qwen3_vl.py / qwen3_vl_moe.py) implement EVS video-token pruning, which is
    # what makes a two-hour reel fit at 1 fps. Vision stays loaded — no
    # --language-model-only — because watching the film is the whole arm.
    *Qwen3-VL-30B-A3B*)
        # 31B MoE, 3B active. Weights ~61 GB bf16 across TP 2; KV is 96 KB/token,
        # so the full 262144 window costs 25 GB and still leaves ~58 GB free.
        preset_tp=2; preset_max_len=262144; preset_dtype=bfloat16
        preset_is_qwen3vl=1
        ;;
    *Qwen3-VL-235B-A22B*)
        if [[ "${ALLOW_OVERSIZE:-0}" != "1" ]]; then
            echo "ERROR: $MODEL needs TP 8 (~470 GB bf16); 2× A100 80GB cannot hold it." >&2
            echo "       Use Qwen3-VL-30B-A3B (MoE, 3B active) or Qwen3-VL-32B." >&2
            exit 1
        fi
        preset_tp=2; preset_max_len=32768; preset_dtype=bfloat16
        preset_is_qwen3vl=1
        ;;
    *Qwen3-VL-32B*)
        # Dense. Same window costs 256 KB/token — 67 GB of KV at 262144, which
        # does not fit beside 65 GB of weights. Hence the lower ceiling.
        preset_tp=2; preset_max_len=131072; preset_dtype=bfloat16
        preset_is_qwen3vl=1
        ;;
    *Qwen3-VL-8B*|*Qwen3-VL-4B*|*Qwen3-VL-2B*)
        preset_tp=1; preset_max_len=262144; preset_dtype=bfloat16
        preset_is_qwen3vl=1
        ;;

    # --- Qwen3.6 (hybrid: mostly linear attention, 1 full-attention layer in 4) ---
    # Only the full-attention layers hold a KV cache, so the full 262144 window is
    # cheap: 20 KB/token on the 35B-A3B (10 of 40 layers), 64 KB on the 27B
    # (16 of 64). Vision stays loaded — LANGUAGE_MODEL_ONLY=0 — for the full-film
    # baseline; the caption stages pass 1 and get a text-only server.
    *Qwen3.6-35B-A3B*)
        preset_tp=2; preset_max_len=262144; preset_dtype=bfloat16
        preset_is_qwen35=1
        ;;
    *Qwen3.6-27B-FP8*)
        echo "WARNING: FP8 has no native A100 compute; vLLM dequants to BF16." >&2
        preset_tp=2; preset_max_len=131072; preset_dtype=auto; preset_quant=fp8
        preset_is_qwen35=1
        ;;
    *Qwen3.6-27B*)
        preset_tp=2; preset_max_len=262144; preset_dtype=bfloat16
        preset_is_qwen35=1
        ;;

    # --- 397B: doesn't fit any variant on 2× A100 80GB ---
    *Qwen3.5-397B-A17B*)
        if [[ "${ALLOW_OVERSIZE:-0}" != "1" ]]; then
            echo "ERROR: $MODEL does not fit on 2× A100 80GB (need ≥4× H100 80GB or 8× A100 80GB)." >&2
            echo "       Use Qwen3.5-122B-A10B-GPTQ-Int4 or smaller, or ALLOW_OVERSIZE=1 to bypass." >&2
            exit 1
        fi
        preset_is_qwen35=1
        ;;

    # --- 122B-A10B: only the Int4 variant fits ---
    *Qwen3.5-122B-A10B-GPTQ-Int4*)
        preset_tp=2; preset_max_len=32768; preset_dtype=bfloat16
        preset_quant=moe_wna16
        preset_is_qwen35=1
        ;;
    *Qwen3.5-122B-A10B-FP8*|*Qwen3.5-122B-A10B*)
        if [[ "${ALLOW_OVERSIZE:-0}" != "1" ]]; then
            echo "ERROR: $MODEL won't fit cleanly on 2× A100 80GB." >&2
            echo "       BF16 weights ~244 GB; FP8 on A100 dequants to BF16 (~244 GB)." >&2
            echo "       Use Qwen3.5-122B-A10B-GPTQ-Int4, or ALLOW_OVERSIZE=1 to try anyway." >&2
            exit 1
        fi
        preset_tp=2; preset_max_len=16384; preset_dtype=bfloat16; preset_gpu_mem=0.95
        preset_is_qwen35=1
        ;;

    # --- 35B-A3B (MoE) ---
    *Qwen3.5-35B-A3B-GPTQ-Int4*)
        preset_tp=2; preset_max_len=131072; preset_dtype=bfloat16
        preset_quant=moe_wna16
        preset_is_qwen35=1
        ;;
    *Qwen3.5-35B-A3B-FP8*)
        echo "WARNING: FP8 has no native A100 compute; vLLM dequants to BF16 (slower, ~2× memory)." >&2
        preset_tp=2; preset_max_len=32768; preset_dtype=auto
        preset_quant=fp8
        preset_is_qwen35=1
        ;;
    *Qwen3.5-35B-A3B*)
        preset_tp=2; preset_max_len=32768; preset_dtype=bfloat16
        preset_is_qwen35=1
        ;;

    # --- 27B (dense) ---
    *Qwen3.5-27B-GPTQ-Int4*)
        # DENSE gptq checkpoint: use the gptq/marlin kernel, NOT moe_wna16 (the MoE
        # weight-only kernel loads this dense checkpoint wrong -> "!!!!" garbage).
        # moe_wna16 stays correct for the MoE variants (35B-A3B, 122B-A10B).
        preset_tp=2; preset_max_len=131072; preset_dtype=bfloat16
        preset_quant=gptq_marlin
        preset_is_qwen35=1
        ;;
    *Qwen3.5-27B-FP8*)
        echo "WARNING: FP8 has no native A100 compute; vLLM dequants to BF16 (slower, ~2× memory)." >&2
        preset_tp=2; preset_max_len=32768; preset_dtype=auto
        preset_quant=fp8
        preset_is_qwen35=1
        ;;
    *Qwen3.5-27B*)
        preset_tp=2; preset_max_len=65536; preset_dtype=bfloat16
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

TP_SIZE="${TP_SIZE:-${preset_tp:-2}}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-${preset_gpu_mem:-0.90}}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-${preset_max_len:-32768}}"
DTYPE="${DTYPE:-${preset_dtype:-bfloat16}}"
QUANT="${QUANT:-${preset_quant:-}}"

echo "==[ vLLM server ]=="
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
echo "===================="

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
# The flags that turn ~70 questions about one film from ~70 two-hour prefills
# into one. Driven by what the CALLER asked for, not by a model-name preset: the
# full-film baseline needs these for every video-capable checkpoint it serves,
# and a preset list is always one model behind. (Qwen3.6-35B-A3B matched no
# pattern here at all until it was added above, which would have started it with
# no prefix cache and no file:// media path — the reel would simply be refused.)
#
#   --allowed-local-media-path  accept file:// reels, so a 2h video is not
#                               base64'd into every request body
#   --mm-processor-cache-gb     keep the DECODED reel, so the two-hour decode and
#                               the vision tower do not re-run per question
#   --enable-prefix-caching     reuse the film's KV across every question on it
if [[ -n "${ALLOWED_LOCAL_MEDIA_PATH:-}" ]]; then
    ARGS+=(--allowed-local-media-path "$ALLOWED_LOCAL_MEDIA_PATH")
fi
if [[ -n "${MM_CACHE_GB:-}" ]]; then
    ARGS+=(--mm-processor-cache-gb "$MM_CACHE_GB")
    # image:0 matters as much as video:1. Naming only video leaves image at
    # vLLM's default of 999, and `size`'s pixel ceiling is read by the image
    # processor too — where, with no two-frame temporal merge, it is worth
    # twice the tokens a video is. vLLM then profiles the vision tower against
    # that phantom image. See the Qwen branch of FilmArm.serve_flags.
    ARGS+=(--limit-mm-per-prompt '{"image":0,"video":1}')
fi
if [[ "${ENABLE_PREFIX_CACHING:-0}" == "1" || "$preset_is_qwen3vl" == "1" ]]; then
    ARGS+=(--enable-prefix-caching)
fi

if [[ "$preset_is_qwen35" == "1" ]]; then
    ARGS+=(--reasoning-parser qwen3)
    [[ "${LANGUAGE_MODEL_ONLY:-1}" == "1" ]] && ARGS+=(--language-model-only)
fi

# EXTRA_ARGS_FILE: one flag per line. Needed because EXTRA_ARGS is expanded
# unquoted below, so any value containing a comma inside braces — JSON, which is
# what --mm-processor-kwargs takes — would be brace-expanded into several words.
EXTRA_FILE_ARGS=()
if [[ -n "${EXTRA_ARGS_FILE:-}" ]]; then
    [[ -r "$EXTRA_ARGS_FILE" ]] || { echo "EXTRA_ARGS_FILE not readable: $EXTRA_ARGS_FILE" >&2; exit 1; }
    while IFS= read -r _line; do
        [[ -n "$_line" ]] && EXTRA_FILE_ARGS+=("$_line")
    done < "$EXTRA_ARGS_FILE"
    echo "  extra args:    ${EXTRA_FILE_ARGS[*]}"
fi

echo "Running ..."
echo "    vllm serve $MODEL ${ARGS[@]} ${EXTRA_FILE_ARGS[*]:-} ${EXTRA_ARGS:-}"

exec vllm serve "$MODEL" "${ARGS[@]}" ${EXTRA_FILE_ARGS[@]+"${EXTRA_FILE_ARGS[@]}"} ${EXTRA_ARGS:-}
