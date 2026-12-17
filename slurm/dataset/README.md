# slurm/dataset: dataset-construction jobs

Batch jobs for the CPU-only parts of dataset construction (paper §3.1). All
three are thin wrappers: they set up the environment through
[`slurm/_lib.sh`](../_lib.sh) and then `exec` one `lfvqa` stage, passing any
arguments after the script name straight to it.

Submit from the repo root:

```bash
sbatch slurm/dataset/subtitles.sbatch
sbatch slurm/dataset/characters.sbatch
sbatch slurm/dataset/align.sbatch --all
```

| Script | Runs | GPUs | Needs |
|---|---|---|---|
| `slurm/dataset/subtitles.sbatch` | `lfvqa subtitles.download` (`lfvqa.dataset.subtitles.download`): fetch subtitles for the catalog and check each one against the requested title | none | `OPENSUBTITLES_API_KEY` in the repo-root .env file (copied from `.env.example`). The free tier caps downloads per day; the stage stops cleanly when the quota runs out, so resubmitting the next day resumes. |
| `slurm/dataset/characters.sbatch` | `lfvqa characters.fetch` (`lfvqa.dataset.characters.fetch`): the TMDB cast list for every catalog entry | none | `TMDB_API_KEY` in .env |
| `slurm/dataset/align.sbatch` | `lfvqa align.build` (`lfvqa.dataset.align.build_index`): align subtitles to the parsed screenplays and build the per-film index | none | parsed screenplays and subtitles on disk. Pass `--all` or `--film <slug>`. |

Requested resources: 8 GB / 4 h (characters), 8 GB / 12 h (subtitles) and
32 GB / 8 h (align). Logs go to logs/&lt;name&gt;.&lt;jobid&gt;.out under the repo root.

After `align.build`, check the alignment statistics in each film's index
manifest before using it. Near-zero alignment means the subtitle file belongs
to a different cut or a different film.

The GPU-heavy dataset stages (screenplay parsing and belief annotation) do not
have hand-written jobs here. Their launchers, `lfvqa parse.submit` and
`lfvqa beliefs.submit`, write and submit their own sbatch files; see
[slurm/README.md](../README.md#generated-vs-hand-written).

## Adapting to your cluster

These scripts come from the cluster the paper was run on. The conda
environment name (`vllm017`, passed to `lfvqa_activate`), the memory and time
requests, and the absence of a partition line are all choices for that cluster.
Change them to suit yours, or override at submit time
(`sbatch -p <partition> --mem=... slurm/dataset/align.sbatch --all`).
