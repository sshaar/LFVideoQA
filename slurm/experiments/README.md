# slurm/experiments: agent jobs

Batch jobs for the tool-using agent (paper §4.3): building the clip index the
regular tier searches, running the zero-shot agent at each tier, and scoring
rollouts. Every script sources [`slurm/_lib.sh`](../_lib.sh). Submit from the
repo root.

```bash
sbatch slurm/experiments/embed-clips.sbatch
GRAN=gold    sbatch slurm/experiments/zeroshot-gran.sbatch
GRAN=fast    sbatch slurm/experiments/zeroshot-gran.sbatch
GRAN=regular sbatch slurm/experiments/zeroshot-gran.sbatch
```

| Script | What it runs | GPUs | Key env vars / arguments |
|---|---|---|---|
| `slurm/experiments/embed-clips.sbatch` | `lfvqa embed.clips` (`lfvqa.experiments.embeddings`): one SigLIP-2 pass per film, mean-pooled into 10 s clip vectors for the regular tier's `find_clips` | 1 × A100 80GB | `FILMS` (space-separated slugs; default `--all`, every film with video). Needs `ffmpeg` on `PATH`. |
| `slurm/experiments/zeroshot-gran.sbatch` | starts one vLLM server for both the policy and the tool model, runs `lfvqa zeroshot --dry-run`, then `lfvqa zeroshot --gran $GRAN` | 2 × A100 80GB | `GRAN` (`gold`, `fast` or `regular`; required), `POLICY` (default `Qwen/Qwen3.6-35B-A3B`), `TOOL_MODEL`, `BUDGET` (16), `THINKING` (1), `TURN_TOKENS`, `MAX_LEN`, `TP`, `CAPTIONER`, `IDENTITY`, `CONCURRENCY`, `QUESTIONS`, `EXTRA_ARGS` |
| `slurm/experiments/zeroshot-policy.sbatch` | the zero-shot agent for any policy in the model registry, with every tool reading the precomputed index (`--vqa index`) so the server hosts the policy alone | none (submit-time) | registry key as the first argument; `--gres` must cover the model's `min_gpus` (checked at start). `BUDGET`, `CAPTION_MODEL`, `CONCURRENCY`, `RUN_NAME`, `QUESTIONS`, `OUT`, `TP`, `MAX_LEN` |
| `slurm/experiments/eval.sbatch` | `lfvqa eval` (`lfvqa.experiments.run_eval --config eval`): rollouts, then judge and tool-trail metrics | none (talks to servers over HTTP) | `LFVQA_MAIN_BASE_URL` (policy), `LFVQA_JUDGE_BASE_URL` (judge); args such as `--limit 50`. Reads [`configs/eval.yaml`](../../configs/eval.yaml). |

How each tier is served in `zeroshot-gran.sbatch`:

- `gold` and `fast` serve text-only (`--language-model-only`); the tools read
  the time-stamped screenplay (gold) or precomputed captions, subtitles and
  face tracks (fast).
- `regular` serves the model multimodally with `--allowed-local-media-path`
  pointing at the clip cache, and sets `LFVQA_VIDEO_TRANSPORT=file`, so the
  tool model reads clips cut from the film at call time.

Both agent scripts serve with `--enable-auto-tool-choice --tool-call-parser
qwen3_xml` and without `--reasoning-parser`; see
[MANUAL.md](../../MANUAL.md#troubleshooting) for why. They resume by default: a
requeued job does not re-roll questions the arm already answered. Grade an arm
with `lfvqa zeroshot.score --judge gpt-5.6-luna` (the judge behind the paper's
agent numbers) or `lfvqa qa.claims --grade <arm>/answers.jsonl`.

`zeroshot-policy.sbatch` passes `--identity-tier cluster`, which reads
`data/identity/<film>/identity.uniform.video.cluster.jsonl`. No stage in this
release writes that file (`lfvqa identity` writes the `faces` tier), so
`character_presence` has no names unless you supply it.

To serve the policy without running a sweep (for example, to replay a turn by
hand), use [`slurm/serve/policy-vllm.sbatch`](../serve/policy-vllm.sbatch).

## Adapting to your cluster

These scripts are examples from the cluster the paper was run on. The partition
(none is set; pass `sbatch -p <partition>`), the conda environment name
(`vllm017`), the GPU type in `--gres` (`nvidia_a100-sxm4-80gb`), memory, time
limits, the scratch location for `HF_HOME` and the `ffmpeg` location in
`embed-clips.sbatch` (`$HOME/bin`) are specific to it. Change them to match yours.
