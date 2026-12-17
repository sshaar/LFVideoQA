"""Which open-source models the baseline can caption or answer with.

A model is not just an id string: whether it accepts video, how long a context it
has, and what to serve it with all differ, and every one of those changes what
the baseline can do. Recording them here means ``caption --model X`` fails at
startup with a readable reason instead of at call 4,000 with a 400.

Adding a model is one entry. Nothing else in the baseline knows any model name::

    "my-model": ModelSpec(
        hf_id="org/My-Model-8B",
        video=False,              # image-only -> forces --mode keyframes
        context=32_000,
        serve_extra=["--limit-mm-per-prompt", "image=8"],
    ),

Anything not listed still works — ``--model org/Whatever`` is accepted and
treated as text-only with an unknown context. The registry buys you the checks,
not permission.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ModelSpec:
    hf_id: str
    #: Accepts ``video_url`` content parts. False means image-only, and the
    #: captioner will refuse ``--mode video`` rather than silently sending
    #: something the server drops.
    video: bool = False
    #: Accepts ``image_url`` content parts.
    images: bool = True
    #: Does *this vLLM* prune video tokens for this architecture (EVS)?
    #:
    #: Not a property of the checkpoint — a property of the module that serves
    #: it. Only qwen3_vl / qwen3_vl_moe / qwen2_5_vl / interns1_pro /
    #: nano_nemotron_vl implement it; ``Qwen3_5ForConditionalGeneration`` sets
    #: ``supports_multimodal_pruning = False`` outright, and the Qwen3.5/3.6
    #: checkpoints inherit that.
    #:
    #: It has to be recorded because vLLM does not complain: passing
    #: ``--video-pruning-rate`` to a model that refuses pruning is silently
    #: ignored (``gpu_model_runner`` ANDs the flag with the model's own
    #: capability), so the server prunes nothing while the arm id says it pruned
    #: 85%. The full-film baseline reads this to refuse that arm up front.
    evs: bool = False
    #: Usable context in tokens. The transcript stage reads this to decide
    #: whether a film fits in one call or has to be chunked — the single most
    #: consequential number here, because silent truncation looks like a weak
    #: baseline rather than a broken one.
    context: int = 32_000
    #: Extra flags this model's vLLM server needs.
    serve_extra: List[str] = field(default_factory=list)
    #: Smallest tensor-parallel degree that holds the weights at bf16 on an 80GB
    #: card, with room left for the KV cache and the vision tower. This is a
    #: *serving* fact, not a preference: getting it wrong means the job dies
    #: partway through loading, after the queue wait and the weight download.
    #: The sweep job reads it to size its own --gres request, so a model is
    #: never submitted to an allocation that cannot hold it.
    min_gpus: int = 1
    #: ``--max-model-len`` to serve with, when the checkpoint's advertised
    #: window will not fit alongside its own weights. Qwen3.5/3.6 advertise
    #: 256k; at bf16 on one 80GB card the weights leave nowhere near enough for
    #: that KV cache, and vLLM refuses to start. None means "serve what the
    #: model claims".
    #:
    #: Not just a memory knob: the answer stage map-reduces any transcript that
    #: does not fit, so a value below the longest film quietly changes the arm
    #: from full-context to chunked. The longest transcript here is challengers
    #: at ~57k tokens, so 65536 keeps every film on the single-call path.
    serve_max_len: Optional[int] = None
    #: The window the FULL-FILM baseline serves this checkpoint at.
    #:
    #: Separate from ``serve_max_len`` on purpose. That field is the window the
    #: captioning and text-QA stages serve with, and ``context_window`` returns
    #: it precisely so those stages do not label an over-long transcript "full".
    #: But ``lfvqa filmqa`` brings up its OWN server, always on two GPUs, so it can
    #: serve the same checkpoint far longer — and raising ``serve_max_len`` to
    #: say so would silently change how the text baseline chunks every film it
    #: has already measured.
    #:
    #: Set it only where the arithmetic has been done: weights plus KV at this
    #: window must fit two A100-80GB at 0.90 utilisation. The per-token KV cost
    #: is in each model's notes, and for the Qwen3.5/3.6 hybrids it is far lower
    #: than the layer count suggests, because only the full-attention layers
    #: hold a cache at all.
    filmqa_max_len: Optional[int] = None
    #: GPUs the FULL-FILM server needs, when that is more than ``min_gpus``.
    #:
    #: ``min_gpus`` is sized for the caption and text stages' windows. The film
    #: stage serves ``filmqa_max_len``, and on the dense 27Bs the KV for 262144
    #: positions (64 KB/token = 17 GB) does not fit beside 56 GB of weights and
    #: the vision-tower profile on one 80GB card — the server dies at startup,
    #: after the queue wait. None means "same as min_gpus".
    filmqa_gpus: Optional[int] = None
    #: How this checkpoint turns a video into prompt tokens — the full-film
    #: baseline budgets and serves by it.
    #:
    #: ``"qwen3vl"``: a real video tower. Tokens follow the pixel grid
    #: (``W/32 * H/32`` per frame, two frames per temporal slot, a ``<t seconds>``
    #: marker per slot), the processor honours ``size`` and
    #: ``do_sample_frames``, and EVS may apply. Every Qwen3-VL / 3.5 / 3.6 / 3.8
    #: checkpoint here.
    #:
    #: ``"gemma4"``: no video tower. vLLM's ``gemma4_mm`` runs each decoded
    #: frame through the image tower at 70 soft tokens and writes an ``mm:ss``
    #: stamp before it — a flat ~75 tokens per frame whatever the frame's size,
    #: so the reel's resolution buys nothing and its frame count is the whole
    #: budget. The per-item encoder budget vLLM sizes from
    #: ``_VIDEO_MAX_FRAMES = 32`` has to be raised by hand, or a 2,000-frame reel
    #: can never be scheduled. See ``filmqa.arms.FilmArm.serve_flags``.
    video_family: str = "qwen3vl"
    #: The conda env that can serve this checkpoint, when it is not the default.
    #:
    #: For nearly everything here the answer is `vllm017` and this stays None.
    #: Gemma 4 is the exception and the reason the field exists: its architecture
    #: arrived in vLLM 0.19.0, so vllm017 cannot serve it at all. Without this,
    #: picking a gemma arm in a vllm017 job dies at server startup with
    #: "Model architectures ['Gemma4ForConditionalGeneration'] failed to be
    #: inspected" — after the queue wait, and blaming the checkpoint rather than
    #: the env. `require_env` turns that into a sentence at submit time.
    conda_env: Optional[str] = None
    notes: str = ""


#: Verified against the HF model card and the installed vLLM (0.17.0) on
#: 2026-07-28. `Qwen3_5ForConditionalGeneration` is in vLLM's supported archs and
#: carries the video path (`video_grid_thw`), and both Qwen3.6 checkpoints ship a
#: `Qwen3VLVideoProcessor` — so `--mode video` is real, not aspirational.
REGISTRY: Dict[str, ModelSpec] = {
    "qwen3.6-27b": ModelSpec(
        hf_id="Qwen/Qwen3.6-27B",
        video=True, images=True, context=256_000,
        serve_extra=["--reasoning-parser", "qwen3"],
        serve_max_len=65536,
        filmqa_max_len=262_144,
        filmqa_gpus=2,
        notes="The captioner default. Called dense, but its LANGUAGE model is a "
              "hybrid: layer_types is 48 linear_attention to 16 full_attention, "
              "and only those 16 hold a KV cache — 16 x 4 KV heads x 256 dim = "
              "64 KB/token, not the 256 KB a 64-layer full-attention model would "
              "cost. The full 262144 window is therefore 17 GB, and with 56 GB of "
              "weights it fits TP 2 comfortably; serve_max_len stays 65536 because "
              "that is what the CAPTION and TEXT stages serve it at, and their "
              "chunking decisions are calibrated to it. Not in the local HF cache "
              "as of 2026-07-28, so the first serve downloads it.",
    ),
    "qwen3.6-27b-fp8": ModelSpec(
        hf_id="Qwen/Qwen3.6-27B-FP8",
        video=True, images=True, context=256_000,
        serve_extra=["--reasoning-parser", "qwen3"],
        serve_max_len=131072,
        notes="FP8 of the above: ~half the weights memory, same inputs.",
    ),
    "qwen3.6-35b-a3b": ModelSpec(
        hf_id="Qwen/Qwen3.6-35B-A3B",
        video=True, images=True, context=262_144,
        serve_extra=["--reasoning-parser", "qwen3"],
        min_gpus=2,
        serve_max_len=262_144,
        filmqa_max_len=262_144,
        notes="MoE, 3B active — and a HYBRID: layer_types is 30 linear_attention "
              "(GatedDeltaNet, constant-size recurrent state) to 10 "
              "full_attention. Only those 10 hold a KV cache, so KV is 10 x 2 KV "
              "heads x 256 dim = 20 KB/token — a fifth of Qwen3-VL-30B-A3B's 96 "
              "and a thirteenth of the dense 27B's 256. The whole 262144 window "
              "costs 5.4 GB, which is why serve_max_len is the full window here "
              "and 65536 on the dense checkpoints. Weights 72 GB bf16 -> TP 2.\n"
              "No EVS: vLLM's Qwen3_5ForConditionalGeneration sets "
              "supports_multimodal_pruning = False, so the full-film baseline "
              "runs it unpruned and pays for it in frames.",
    ),
    "qwen3.8-27b": ModelSpec(
        hf_id="Qwen/Qwen3.8-27B",
        video=True, images=True, context=262_144,
        serve_extra=["--reasoning-parser", "qwen3"],
        serve_max_len=65536,
        filmqa_max_len=262_144,
        filmqa_gpus=2,
        notes="Released 2026-08-05, and the reason it is cheap to try: its config "
              "declares Qwen3_5ForConditionalGeneration, the SAME architecture "
              "vLLM already serves for qwen3.6-35b-a3b, so 0.17.0 runs it with no "
              "upgrade. (Its sibling Qwen3.8-Flash-Next declares qwen4_exp, which "
              "0.17.0 does not have at all and whose recipe wants vLLM 0.29+.)\n"
              "Dense, and a hybrid like the other 27Bs: 64 layers on a 3 "
              "linear_attention : 1 full_attention cycle, so 16 layers hold KV at "
              "4 KV heads x 256 dim = 64 KB/token. Weights are 55.6 GB over 18 "
              "shards — it fits ONE 80GB A100, which is the whole point: four "
              "single-card lanes instead of two TP-2 ones. Against 35b-a3b it is "
              "27B active to 3B, so budget ~9x the compute per token and expect "
              "the extra lanes to give only half of that back.\n"
              "262144 native positions (1M via YaRN); serve_max_len stays 65536 "
              "for the same reason the other dense checkpoints do — that is what "
              "the caption and text stages are calibrated to.",
    ),
    "qwen3.5-27b": ModelSpec(
        hf_id="Qwen/Qwen3.5-27B",
        video=True, images=True, context=256_000,
        serve_extra=["--reasoning-parser", "qwen3"],
        serve_max_len=65536,
        notes="Video-capable (ships video_preprocessor_config.json), and its "
              "weights are already in the local HF cache — the cheapest real "
              "captioner to start with. bf16 is ~52GB, so on an 80GB card keep "
              "--max-model-len and --max-num-seqs modest.",
    ),
    "qwen3.5-4b": ModelSpec(
        hf_id="Qwen/Qwen3.5-4B",
        video=True, images=True, context=256_000,
        serve_extra=["--reasoning-parser", "qwen3"],
        notes="Video-capable, ~8GB. The fast option for end-to-end runs, and the "
              "model lfvqa.experiments.videoqa trains.",
    ),

    # ---- other families ---------------------------------------------------- #
    # Verified 2026-07-29 against the HF API and the INSTALLED vLLM (0.17.0):
    # every `hf_id` below resolves, and every architecture is in
    # `ModelRegistry.get_supported_archs()`. `video=True` is not taken from the
    # model card — it means vLLM's own module for that architecture registers a
    # video modality, which is what decides whether `--mode video` sends
    # something the server actually consumes.
    #
    # Still absent, still deliberately: openbmb/MiniCPM-V-4.6
    # (`MiniCPMV4_6ForConditionalGeneration`) and DAMO's VideoLLaMA3 are in
    # NEITHER installed vLLM. Adding them would buy a readable failure at call
    # 4,000 instead of at startup, which is the opposite of what this registry
    # is for.
    #
    # Gemma 4 used to be on that list and no longer is — see the block below.

    "qwen3-vl-32b": ModelSpec(
        hf_id="Qwen/Qwen3-VL-32B-Instruct",
        evs=True, video=True, images=True, context=256_000,
        min_gpus=2,
        serve_max_len=65536,
        notes="33B dense, Qwen3VL arch (the widely-used VL line, distinct from "
              "the Qwen3.5/3.6 line). Neither line is *omni*, despite the name "
              "this note used to use: Qwen3.5-27B/4B and Qwen3.6-27B/35B-A3B all "
              "ship text_config + vision_config and no audio_config, and vLLM's "
              "qwen3_5 module registers no audio modality. The only Qwen that "
              "hears is Qwen3-Omni (thinker.audio_config), and its window is "
              "65536 — its audio encoder alone bills 25 tokens/second, so a 2h "
              "film is 180k audio tokens against a 64k window. bf16 ~67GB: fits one 80GB card "
              "only with a modest --max-model-len; TP 2 is the comfortable setup.",
    ),
    "qwen3-vl-30b-a3b": ModelSpec(
        hf_id="Qwen/Qwen3-VL-30B-A3B-Instruct",
        evs=True, video=True, images=True, context=262_144,
        min_gpus=2,
        serve_max_len=262_144,
        filmqa_max_len=262_144,
        notes="31B MoE, 3B active — the full-film baseline's model. Three "
              "properties have to hold at once and only this checkpoint has all "
              "three on 2x A100-80GB: (1) Qwen3VLMoe is one of the five vLLM "
              "modules that implement EVS video-token pruning (qwen3_5.py, which "
              "serves this repo's default captioner, does NOT), (2) 262144 native "
              "positions, so a 2h reel needs no RoPE extension, and (3) 48 layers "
              "x 4 KV heads x 128 dim = 96 KB of KV per token, so the whole window "
              "costs 25 GB against the dense 32B's 67. bf16 weights ~61GB -> TP 2. "
              "An FP8 build exists but A100 is Ampere: vLLM dequantises it to bf16 "
              "at load, so it buys nothing here.",
    ),
    "qwen3-vl-235b-a22b": ModelSpec(
        hf_id="Qwen/Qwen3-VL-235B-A22B-Instruct",
        evs=True, video=True, images=True, context=256_000,
        min_gpus=8,
        notes="236B MoE, 22B active. bf16 ~470GB -> TP 8 on 80GB cards. The "
              "largest video-capable model here.",
    ),
    "internvl3.5-8b": ModelSpec(
        hf_id="OpenGVLab/InternVL3_5-8B",
        video=True, images=True, context=32_000,
        serve_extra=["--trust-remote-code"],
        notes="8.5B. InternVL3.5 is the current generation of the line.",
    ),
    "internvl3.5-38b": ModelSpec(
        hf_id="OpenGVLab/InternVL3_5-38B",
        video=True, images=True, context=32_000,
        serve_extra=["--trust-remote-code"],
        min_gpus=2,
        notes="38B dense. bf16 ~77GB -> TP 2.",
    ),
    "internvl3.5-241b-a28b": ModelSpec(
        hf_id="OpenGVLab/InternVL3_5-241B-A28B",
        video=True, images=True, context=32_000,
        serve_extra=["--trust-remote-code"],
        min_gpus=8,
        notes="241B MoE, 28B active. bf16 ~482GB -> TP 8.",
    ),
    "internvl3-78b": ModelSpec(
        hf_id="OpenGVLab/InternVL3-78B",
        video=True, images=True, context=32_000,
        serve_extra=["--trust-remote-code"],
        min_gpus=4,
        serve_max_len=32768,
        notes="78B dense, previous generation. bf16 ~157GB -> TP 4. An AWQ "
              "build exists (OpenGVLab/InternVL3-78B-AWQ) that fits TP 2.",
    ),
    "glm-4.6v": ModelSpec(
        hf_id="zai-org/GLM-4.6V",
        video=True, images=True, context=64_000,
        min_gpus=4,
        serve_max_len=65536,
        notes="108B MoE. bf16 ~215GB -> TP 4. zai-org/GLM-4.6V-FP8 halves that.",
    ),
    "molmo2-8b": ModelSpec(
        hf_id="allenai/Molmo2-8B",
        video=True, images=True, context=32_000,
        serve_extra=["--trust-remote-code"],
        notes="8.7B, fully open (data + weights) — the only one here whose "
              "training corpus is public, which makes film contamination "
              "checkable rather than assumed.",
    ),
    "keye-vl-1.5-8b": ModelSpec(
        hf_id="Kwai-Keye/Keye-VL-1_5-8B",
        video=True, images=True, context=128_000,
        # vLLM implements KeyeVL1_5 natively, but the checkpoint's *config* and
        # processor classes are custom, so transformers refuses to load it
        # without this. Being in vLLM's arch registry is not sufficient.
        serve_extra=["--trust-remote-code"],
        notes="8.7B, video-first: the most-downloaded model under the Hub's "
              "video-text-to-text tag. Keye-VL-2.0-30B-A3B is newer but its "
              "architecture (KeyeVL2Moe) is NOT in vLLM 0.17.0.",
    ),

    # Image-only: vLLM supports the architecture but registers no video
    # modality, so these run --mode keyframes. Kept because the keyframe axis is
    # exactly what they are for.
    "llama4-scout-17b-16e": ModelSpec(
        hf_id="meta-llama/Llama-4-Scout-17B-16E-Instruct",
        video=False, images=True, context=128_000,
        min_gpus=4,
        notes="109B MoE, 17B active. Gated on HF (needs an accepted licence). "
              "vLLM's mllama4 module has no video path -> keyframes only.",
    ),
    "kimi-vl-a3b": ModelSpec(
        hf_id="moonshotai/Kimi-VL-A3B-Instruct",
        video=False, images=True, context=128_000,
        serve_extra=["--trust-remote-code"],
        min_gpus=2,
        notes="16B MoE, 3B active. Image-only under vLLM.",
    ),
    "step3-vl-10b": ModelSpec(
        hf_id="stepfun-ai/Step3-VL-10B",
        video=False, images=True, context=64_000,
        serve_extra=["--trust-remote-code"],
        notes="10B. Image-only under vLLM.",
    ),
    "skywork-r1v3-38b": ModelSpec(
        hf_id="Skywork/Skywork-R1V3-38B",
        video=False, images=True, context=32_000,
        serve_extra=["--trust-remote-code"],
        min_gpus=2,
        serve_max_len=32768,
        notes="38B reasoning VLM. Image-only under vLLM. bf16 ~77GB -> TP 2.",
    ),

    # ---- Gemma 4 (needs the vllm019 env) ----------------------------------- #
    # Added 2026-09-08, verified against each checkpoint's config.json and vLLM
    # 0.19.1's `gemma4_mm.py`. Every one of these carries conda_env="vllm019";
    # see that field's note for why, and slurm/setup_vllm_gemma4.sh for the
    # driver arithmetic that pins the env to vLLM 0.19.1.
    #
    # Facts that hold for all three, so they are not repeated in each note:
    #
    #   * Video is REAL but it is not a video tower. vLLM's gemma4_mm does not
    #     call the HF video processor at all: it takes the frames vLLM already
    #     decoded, turns each into a PIL image, runs it through the vision tower
    #     at max_soft_tokens=70 (images get 280), and writes an `mm:ss` stamp
    #     between frames so the model can order them. Measured on one of our
    #     10s/2fps segment clips: 20 frames cost 1,499 prompt tokens, i.e. ~75
    #     per frame once the delimiters and the stamp are counted.
    #   * There is NO 32-frame cap at run time, and believing otherwise is the
    #     trap here. `_VIDEO_MAX_FRAMES = 32` in gemma4_mm only sizes the dummy
    #     input vLLM profiles memory against. The frame count actually sent is
    #     whatever vLLM's video loader produces, and every backend defaults to
    #     `num_frames=-1` — ALL of them. A ten-second segment is 20 frames and
    #     harmless; a full-film reel is not, and would sail past the profiled
    #     budget into an OOM. Bound it explicitly when serving anything longer
    #     than a segment:
    #         --media-io-kwargs '{"video": {"num_frames": 32}}'
    #     (Distinct from the transformers path, which does cap at 32 and simply
    #     RAISES on a shorter clip — "num_frames=32 exceeds total_num_frames=20".
    #     Nothing in this repo takes that path, but a notebook calling
    #     Gemma4Processor directly will, and needs do_sample_frames=False.)
    #   * No EVS. gemma4_mm does not implement multimodal pruning, so
    #     --video-pruning-rate is silently ignored exactly as it is for the
    #     Qwen3.5/3.6 line. evs stays False and the full-film baseline refuses
    #     the pruned arms.
    #   * Serve with `--limit-mm-per-prompt '{"image": 24, "video": 1, "audio": 0}'`,
    #     the repo's usual JSON form plus one addition. audio=0 is the addition
    #     and it matters: all four Gemma 4 checkpoints declare an audio_config,
    #     so vLLM's default limit of 1 makes it profile memory against a dummy
    #     audio clip we never send. It does NOT skip loading the audio tower —
    #     gemma4_mm builds that whenever audio_config is present, which is why
    #     the weight figures below are the full checkpoint's.
    #   * KV is much cheaper than the layer count suggests, for the same reason
    #     as the Qwen hybrids but by a different mechanism: these are 5:1
    #     sliding:full stacks with a 1024-token window (512 on E4B), and only
    #     the full_attention layers hold a growing cache. The sliding layers
    #     cost a fixed per-sequence amount, noted per model.
    "gemma4-31b": ModelSpec(
        hf_id="google/gemma-4-31B-it",
        video=True, images=True, context=262_144,
        serve_extra=["--reasoning-parser", "gemma4"],
        min_gpus=2,
        serve_max_len=65536,
        filmqa_max_len=131_072,
        video_family="gemma4",
        conda_env="vllm019",
        notes="31.3B dense — the like-for-like answer to qwen3-vl-32b, and the "
              "reason to run Gemma at all: it and the 26B MoE are the two "
              "most-downloaded image-text-to-text checkpoints on the Hub, so "
              "'the obvious open VLM' is a baseline this dataset should have.\n"
              "60 layers on a 5:1 cycle — 50 sliding_attention (window 1024) to "
              "10 full_attention. Only those 10 grow: 16 KV heads x 256 dim x "
              "(K+V) x bf16 = 16 KB per layer per token, so 160 KB/token. The 50 "
              "sliding layers add a FIXED 819 MB/sequence. That 160 is high — "
              "2.5x qwen3-vl-32b's per-token cost — which is what sets the "
              "numbers here: 65536 costs 11 GB/seq and 262144 would cost 42.\n"
              "bf16 weights are 62.5 GB. That is survivable on one 80GB card "
              "only at a short window with almost no KV left, so min_gpus=2 like "
              "qwen3-vl-32b; TP 2 leaves ~81 GB of pool. filmqa_max_len is "
              "131072 (22 GB/seq) rather than the full 262144, because the "
              "window past that buys nothing — the longest transcript here is "
              "challengers at ~57k — and 42 GB/seq would leave the full-film "
              "server unable to run two requests at once.",
    ),
    "gemma4-26b-a4b": ModelSpec(
        hf_id="google/gemma-4-26B-A4B-it",
        video=True, images=True, context=262_144,
        serve_extra=["--reasoning-parser", "gemma4"],
        serve_max_len=65536,
        filmqa_max_len=262_144,
        filmqa_gpus=2,
        video_family="gemma4",
        conda_env="vllm019",
        notes="25.8B MoE, 128 experts, ~4B active — the counterpart to "
              "qwen3.6-35b-a3b, and the cheapest large Gemma arm by a wide "
              "margin.\n"
              "30 layers, 25 sliding (window 1024) to 5 full_attention. 8 KV "
              "heads x 256 dim = 8 KB per layer per token over 5 layers = 40 "
              "KB/token, plus a fixed 205 MB/sequence for the sliding layers. "
              "That is a QUARTER of the 31B's KV and twice qwen3.6-35b-a3b's 20.\n"
              "bf16 weights are 51.6 GB, so unlike the 31B this fits ONE 80GB "
              "A100 with ~20 GB of pool left — min_gpus stays 1, which is the "
              "whole argument for preferring it: four single-card lanes instead "
              "of two TP-2 ones, at 4B active. filmqa_max_len is the full "
              "262144 because at 40 KB/token that is 10.5 GB, and filmqa brings "
              "up its own two-GPU server where the pool is ~92 GB "
              "(filmqa_gpus=2 says so explicitly: a 2,400-frame reel is a "
              "170k-token encoder item held in GPU memory beside the KV).",
    ),
    "gemma4-e4b": ModelSpec(
        hf_id="google/gemma-4-E4B-it",
        video=True, images=True, context=131_072,
        serve_extra=["--reasoning-parser", "gemma4"],
        filmqa_max_len=131_072,
        video_family="gemma4",
        conda_env="vllm019",
        notes="8.0B raw weights (Google markets it as 'effective 4B'), ~16 GB "
              "bf16. The fast end-to-end option and what the smoke test serves "
              "— it loads in a couple of minutes instead of twenty.\n"
              "42 layers, 35 sliding (window 512, tighter than the big two) to 7 "
              "full_attention, and only 2 KV heads: 2 KB per layer per token "
              "over 7 layers = 14 KB/token, with a fixed 36 MB/sequence for the "
              "sliding layers. The whole 131072 window is 1.8 GB, so no "
              "serve_max_len — this is one of the few checkpoints here that can "
              "simply be served at everything it advertises.\n"
              "Its window is 131072, not the 262144 the larger two carry.",
    ),
}


#: What `caption` uses when you do not say. The user asked for Qwen3.6.
DEFAULT_CAPTIONER = "qwen3.6-27b"

#: Hosted answering model for the text-QA stage (goes through the Batch API).
#: luna is the gpt-5.6 mini-class: 2M TPM / 20M TPD against terra's 500k/900k, so
#: a corpus-scale run is not rate-paced. (There is no "gpt-5.6-micro"; luna is the
#: small one in that family.) Note its E2 judge-validation failure was as a JUDGE
#: — untested as a generator, which is part of what this arm measures.
DEFAULT_OPENAI_ANSWERER = "gpt-5.6-luna"

#: Open-source answering model, for the same questions without a hosted model.
DEFAULT_LOCAL_ANSWERER = "qwen3.6-27b"

#: Context for hosted answerers, which are not in REGISTRY (they are not served
#: locally and have no serve flags). Only the number matters here: it decides
#: whether a film's transcript is answered in one call or map-reduced.
#:
#: These are estimates, and deliberately so. Getting one wrong is not a silent
#: corruption in either direction: too LOW only chunks a transcript that would
#: have fit (more calls, same answer), and too HIGH makes the API reject the
#: request with a length error — loud, at the first question, before any spend
#: that matters. Correct an entry here the moment a run 400s on length.
#:
#: The gpt-5.6 family (sol / terra flagship-class, luna mini-class) is assumed to
#: match the 5.x flagship tier, the same assumption the rate-limit table in
#: lfvqa.common.openai.batch makes.
OPENAI_CONTEXT = {
    "gpt-5.4": 400_000,
    "gpt-5.4-nano": 400_000,
    "gpt-5.6-sol": 400_000,
    "gpt-5.6-terra": 400_000,
    "gpt-5.6-luna": 400_000,
}


def slug(model_id: str) -> str:
    """Folder-safe id for filenames: ``Qwen/Qwen3.6-27B`` -> ``qwen3.6-27b``.

    Same rule as the dataset pipeline's ``model_slug``, so one film's artifacts
    are named consistently whichever part of the repo wrote them.
    """
    base = model_id.rsplit("/", 1)[-1].lower()
    return re.sub(r"[^a-z0-9.+-]+", "-", base).strip("-")


def artifact_slug(name: str) -> str:
    """The name a model's artifacts are filed under, from a key OR an hf id.

    ``slug()`` alone is not enough, because the two ends of the pipeline hold
    different strings for the same model: the captioner resolves a registry key
    to its checkpoint and slugs *that*, while the transcript and answer stages
    slug the key they were passed. For Qwen the two coincide
    (``qwen3.5-4b`` <- ``Qwen/Qwen3.5-4B``) and the split is invisible; for
    ``keye-vl-1.5-8b`` <- ``Kwai-Keye/Keye-VL-1_5-8B`` it is not, and the
    captions land at ``...keye-vl-1-5-8b.jsonl`` while the reader looks for
    ``...keye-vl-1.5-8b.jsonl``. That failure costs a full captioning pass and
    reports "no captions", as though the model had never run.

    Resolving first makes the checkpoint the identity, which is also the honest
    one: an alias is our shorthand, the hf id is what produced the text.
    """
    return slug(resolve(name).hf_id)


def resolve(name: str) -> ModelSpec:
    """A registry key, an HF id, or anything else -> a spec.

    An unknown name is not an error: you may well be serving something this
    registry has never heard of. It gets conservative defaults (text+images, no
    video, 32k context) so the checks stay meaningful instead of vacuous.
    """
    if name in REGISTRY:
        return REGISTRY[name]
    for spec in REGISTRY.values():
        if spec.hf_id == name or slug(spec.hf_id) == slug(name):
            return spec
    return ModelSpec(hf_id=name, video=False, images=True, context=32_000,
                     notes="not in the registry; conservative defaults assumed")


def filmqa_gpus(model_id: str) -> int:
    """GPUs the full-film server for ``model_id`` is brought up on."""
    spec = resolve(model_id)
    return spec.filmqa_gpus or spec.min_gpus


def filmqa_window(model_id: str) -> int:
    """Window the full-film baseline serves ``model_id`` at, on its own 2 GPUs.

    Falls back to ``context_window`` when a checkpoint has no measured value, so
    an unregistered model stays conservative rather than optimistic.
    """
    spec = resolve(model_id)
    return spec.filmqa_max_len or context_window(model_id)


def context_window(model_id: str) -> int:
    """Usable context for a captioner or an answerer, hosted or local.

    ``serve_max_len`` wins over ``context`` when it is set, because it is the
    window the model is actually *served* with — and a request is rejected
    against the served window, not the advertised one. Reading ``context`` alone
    is not a conservative error, it is the dangerous direction: Qwen3.6-27B
    advertises 256k and this repo serves it at 65536, so the answer stage
    labelled a 92k-token transcript "full", sent it in one call, and collected a
    400 per question:

        You passed 64513 input tokens ... the model's context length is only
        65536 tokens, resulting in a maximum input length of 64512

    Those answers were dropped, and an arm short by two films is indistinguishable
    on disk from a lane that was interrupted. The whole point of planning the
    context is to choose between one call and map-reduce; planning it against a
    window nobody is serving makes that choice on bad information.
    """
    if model_id in OPENAI_CONTEXT:
        return OPENAI_CONTEXT[model_id]
    spec = resolve(model_id)
    if spec.serve_max_len:
        return min(spec.context, spec.serve_max_len)
    return spec.context


def check_supports(model_id: str, mode: str) -> None:
    """Raise if ``model_id`` cannot be shown ``mode``. Called before any work.

    Failing here costs a second. Not failing here costs a captioning run that
    completes, produces text, and describes nothing the model was actually
    shown — because vLLM drops a modality the model has no encoder for.
    """
    spec = resolve(model_id)
    if mode == "video" and not spec.video:
        raise SystemExit(
            f"{model_id} does not accept video input"
            + (f" ({spec.notes})" if spec.notes else "")
            + ".\nUse --mode keyframes, or pick a video-capable model: "
            + ", ".join(k for k, v in REGISTRY.items() if v.video))
    if mode == "keyframes" and not spec.images:
        raise SystemExit(f"{model_id} does not accept image input.")


#: The env every consumer assumes when a spec does not name one.
DEFAULT_CONDA_ENV = "vllm017"


def serving_env(model_id: str) -> str:
    """The conda env that can serve ``model_id``."""
    return resolve(model_id).conda_env or DEFAULT_CONDA_ENV


def require_env(model_id: str) -> None:
    """Raise unless the ACTIVE conda env can serve ``model_id``.

    The check is worth its lines only because the failure it replaces is so
    unhelpful. Serving a Gemma 4 checkpoint from vllm017 does not say "wrong
    env"; it says ``Model architectures ['Gemma4ForConditionalGeneration'] failed
    to be inspected``, twenty minutes into a job, which reads as a broken
    download. See ``ModelSpec.conda_env``.

    Read from $CONDA_DEFAULT_ENV rather than from the interpreter path, because
    that is the name the sbatch files pass to ``lfvqa_activate`` and so the name
    whose mismatch is worth reporting. When it is unset there is nothing to
    compare against and the check stays quiet — being unable to name the env is
    not evidence that it is the wrong one.
    """
    want = serving_env(model_id)
    active = os.environ.get("CONDA_DEFAULT_ENV")
    if active is None or active == want:
        return
    raise SystemExit(
        f"{model_id} must be served from the `{want}` conda env, "
        f"but `{active}` is active.\n"
        f"  lfvqa_activate {want}          # in an sbatch, via slurm/_lib.sh\n"
        f"  conda activate {want}        # interactively\n"
        f"Build it if it does not exist yet: bash slurm/setup_vllm_gemma4.sh")


def describe() -> str:
    """The registry as a table, for ``--list-models``."""
    rows = [f"{'key':<18} {'hf id':<28} {'video':<6} {'context':>9}  notes"]
    for key, spec in REGISTRY.items():
        rows.append(f"{key:<18} {spec.hf_id:<28} {str(spec.video):<6} "
                    f"{spec.context:>9,}  {spec.notes}")
    return "\n".join(rows)
