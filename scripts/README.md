# scripts: repository checks

| File | What it does |
|---|---|
| `scripts/check_repo.py` | An offline smoke check of the whole repository. |

```bash
python scripts/check_repo.py      # or: make check
```

It runs four checks from the repo root and needs no network, GPU or data:

1. **imports**: imports every module under `src/lfvqa/`.
2. **CLIs (--help)**: runs `python -m <module> --help` for every stage the
   `lfvqa` dispatcher lists (`src/lfvqa/cli.py`). This catches a `main()` that
   refers to a name that has moved, which a plain import does not, because
   argparse defaults are evaluated inside `main()`.
3. **slurm scripts (bash -n)**: parses every `.sbatch` and `.sh` file under
   `slurm/` with `bash -n` (generated jobs are skipped).
4. **data trees**: lists the expected data directories (screenplay PDFs, parsed
   scripts, belief records, subtitles, character banks, QA artifacts, per-film
   indices, video) that are missing or empty. This one is informational only.

The script prints one status line per check and exits non-zero if any of the
first three has failures, listing each one. Install the extras for the parts of
the pipeline you use first (see the root [README](../README.md#install));
modules whose optional dependencies are missing show up as import failures.
