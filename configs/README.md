# configs: run configurations

YAML files for runs that take a config. Configs are loaded with
`load_config` in `src/lfvqa/common/config.py`, which resolves a bare name
against this directory (`load_config("eval")` reads `configs/eval.yaml`),
expands `${VAR}` and `${VAR:-default}` from the environment, and merges any
files listed under a `defaults:` key first.

| File | What it configures | Read by |
|---|---|---|
| `configs/eval.yaml` | Agent evaluation: which split to evaluate (`split`), the films held out as `val_films` / `test_films`, the agent's tool-call budget per rollout (`max_steps`, 16), and the output directory (`out_dir`, default data/runs/eval, or `$LFVQA_RUNS_DIR/eval`). | `lfvqa eval` (`src/lfvqa/experiments/run_eval.py`, `--config eval` by default), and so [`slurm/experiments/eval.sbatch`](../slurm/experiments/eval.sbatch). |
| `configs/baselines.yaml` | A reference record of the caption-baseline axes: segmentation (strategies, scenedetect threshold, 10 s uniform window), the media shown to the captioner (video or keyframes, frame rate, resolution), the captioner model, the hosted and local answering models, and the judge. | No code loads this file. The baseline stages take these settings as command-line flags (`lfvqa segments.detect --help`, `lfvqa caption --help`, `lfvqa textqa.run --help`), and those flags are what a run uses. |

`eval.yaml` ships with `split: train` and empty held-out lists, which makes
`lfvqa eval` a pipeline check. To evaluate on held-out films, list them under
`test_films` (or `val_films`) and set `split` to match. To use a different file,
pass `--config <name-or-path>`.

The paper's evaluation judge is set on the command line, not here: see
`lfvqa evaluate --judge` and `lfvqa qa.claims` in [MANUAL.md](../MANUAL.md#grading-and-tables).
