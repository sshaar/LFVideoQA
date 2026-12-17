# Slurm jobs

Every batch job in the repo, grouped by the part it belongs to. Submit from the
**repo root**:

```bash
sbatch slurm/baselines/filmqa.sbatch
```

```
slurm/
  _lib.sh                shared preamble every script sources
  dataset/               subtitles, characters, align
  baselines/             segments, identity, annotate, caption, textqa, filmqa
  experiments/           agent zero-shot runs, eval, clip embeddings
  serve/                 vLLM launchers: agent policy, captioner, judge, ASR
  generated/             sbatch written by the corpus launchers (regenerable)
```

These jobs are examples from the cluster the paper ran on. Change the partition
(`sbatch -p <partition>`, or `LFVQA_PARTITION` for generated jobs), the conda
environment names and the GPU requests to match yours.

## `_lib.sh`

Every hand-written script starts by locating and sourcing it. Once sourced, it
guarantees:

* `$REPO` points at the repo root and the job runs from there — whether you
  submitted from the root, from a subdirectory, or ran the script directly;
* `PYTHONPATH` reaches `src/`, so `python -m lfvqa...` works even in an env where
  the package was never pip-installed;
* `logs/` exists **before** Slurm writes into it. Slurm opens the `--output` file
  before the script runs, so a missing `logs/` fails the job with no log to
  explain why — the one bootstrap problem a job cannot report about itself;
* `lfvqa_activate <env>` sources `conda.sh` first, because a batch shell is
  non-interactive and has no `conda` function until it does.

Finding `_lib.sh` happens in each script: it walks up from `$SLURM_SUBMIT_DIR`
(falling back to the script's own directory when run outside Slurm) until it
finds `slurm/_lib.sh`. The script's own `$BASH_SOURCE` cannot be used for this,
because Slurm runs a copy of the batch script from a node-local spool directory.
`_lib.sh` itself is sourced in place, so it sets `$REPO` from its own
`$BASH_SOURCE` (the directory above `slurm/`) and `cd`s there.

## Generated vs hand-written

The two corpus launchers **generate** their sbatch rather than shipping one,
because the film list, the shard split and the stage flags all come from the
current state of `data/`:

```bash
lfvqa parse.submit   --backend qwen --serve --order desc
lfvqa beliefs.submit --serve --shards 6
```

They write into slurm/generated/ (created on first use) and submit. `--no-submit` writes without
submitting, so you can read the script first — worth doing before a 6-GPU run.

Generated scripts `cd` to the repo root and invoke `python -m lfvqa...`, so a job
runs exactly the command you would type by hand.

## Serving

| Script | Port | What |
|---|---|---|
| `serve/policy-vllm.sbatch` | job-derived (printed in the log) | the agent policy, tool-calling enabled |
| `serve/judge-vllm.sbatch` | 8856 | a local judge for agent eval |
| `serve/caption-vlm.sbatch` | 8857 | the captioner, also the regular-tier tool VLM |

The ports are deliberately distinct so none of them can collide with the belief
corpus server on 8854.

`serve/vllm.sh` is the dispatcher the *generated* jobs use to bring a server up
inside their own allocation; it sizes for 1 or 2 GPUs and reads its settings from
the environment. `serve/pick_free_port.sh` scans forward from a job-derived
offset — vLLM binds with `SO_REUSEPORT`, so two jobs on one node would both
"succeed" at binding the same port and the kernel would split traffic between
them, leaving one GPU idle while the other is oversubscribed.

A tool-calling server needs `--enable-auto-tool-choice --tool-call-parser
qwen3_xml`. The parser must be `qwen3_xml`: Qwen3.5 emits XML tool calls, and the
JSON parser silently drops them into the message content, where the agent loop
mistakes the raw call text for a final answer.

## Conventions

* Logs: `logs/<job-name>.<jobid>.out`.
* Env: the scripts activate a conda env named `vllm017` (see `environment.yml`);
  rename it in `_lib.sh` callers if yours differs.
* A job that needs a GPU asks for one with `--gres`. The login node has none.
