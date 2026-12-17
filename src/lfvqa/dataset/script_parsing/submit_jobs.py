"""Create a Slurm job that parses a directory of screenplay PDFs in release-year order.

Each PDF's filename ends in its release year (the script-id convention, e.g.
`12-angry-men-1957.pdf` -> script_id `12-angry-men-1957`, year 1957). This
launcher reads that year off every filename, sorts the corpus by it (earliest
release first by default), and emits a single sbatch script that runs the full
script-parsing pipeline on each movie, one after another, in that order:

    parse_pages  ->  combine  ->  summarize_scenes  ->  resolve_characters

Movies already parsed (their output exists) are skipped unless --force is set,
and --year restricts the run to specific release years. The job is submitted
with `sbatch` unless --no-submit is given (then the generated script is just
written to disk and its path printed).

Run from the repo root:

    # OpenAI backend (CPU job, needs OPENAI_API_KEY), earliest release first:
    python -m lfvqa.dataset.script_parsing.submit_jobs

    # Only 1990-1999 plus 2025, newest first:
    python -m lfvqa.dataset.script_parsing.submit_jobs --year 1990-1999 2025 --order desc

    # Re-parse everything even if outputs already exist:
    python -m lfvqa.dataset.script_parsing.submit_jobs --force

    # Newest first, only run through Stage 1 (the raw page parse):
    python -m lfvqa.dataset.script_parsing.submit_jobs --order desc --through parse

    # Qwen backend against an already-running vLLM server (set VLLM_BASE_URL):
    python -m lfvqa.dataset.script_parsing.submit_jobs --backend qwen

    # Qwen backend: serve Qwen/Qwen3.5-27B (multimodal) on a GPU and run the full
    # pipeline — vision page parse + text stages — on the one server:
    python -m lfvqa.dataset.script_parsing.submit_jobs --backend qwen --serve --gres gpu:1

    # Just write the sbatch, don't submit it:
    python -m lfvqa.dataset.script_parsing.submit_jobs --no-submit
"""

from __future__ import annotations

import os

import argparse
import shlex
import sys
from pathlib import Path

from lfvqa import paths
from lfvqa.common import slurm
from lfvqa.common.slurm import parse_year_filter, release_year as slug_year

from .backend import model_slug
from .layout import ARTIFACTS, run_dir

#: Stage module -> the command the generated job runs. Jobs cd to the repo root,
#: so these are the same commands you would type by hand.
STAGE_MODULE = {
    "parse": "lfvqa.dataset.script_parsing.parse_pages",
    "combine": "lfvqa.dataset.script_parsing.combine",
    "summarize": "lfvqa.dataset.script_parsing.summarize_scenes",
    "resolve": "lfvqa.dataset.script_parsing.resolve_characters",
}

# How far the per-movie pipeline runs. Each stage consumes the previous one's
# output, so a later choice implies all earlier stages.
STAGES = ("parse", "combine", "summarize", "resolve")

# Pipeline stage -> the output_layout artifact it writes last. Used to tell
# whether a movie is already parsed (so we don't redo it unless --force) and to
# chain each stage's input to the previous stage's output.
STAGE_ARTIFACT = {
    "parse": "parsed_image",
    "combine": "screenplay",
    "summarize": "screenplay_summarized",
    "resolve": "screenplay_resolved",
}

def run_model(args):
    """The model id a run uses for output-folder naming (None -> backend default)."""
    return args.vllm_model if args.serve else args.model


def release_year(pdf: Path) -> int | None:
    """Release year = the last 4-digit group in the filename stem, or None."""
    return slug_year(pdf.stem)


def ordered_pdfs(scripts_dir: Path, order: str) -> list[tuple[Path, int | None]]:
    """Return [(pdf, year)] sorted by release year. Year-less PDFs sort last."""
    pdfs = sorted(p for p in scripts_dir.glob("*.pdf") if p.is_file())
    if not pdfs:
        raise SystemExit(f"No PDFs found in {scripts_dir}")

    dated = [(p, release_year(p)) for p in pdfs]
    missing = [p.name for p, y in dated if y is None]
    if missing:
        print(f"[WARN] {len(missing)} PDF(s) have no 4-digit year in their name "
              f"and will be processed last: {missing[:5]}", file=sys.stderr)

    reverse = order == "desc"
    # Year-less entries always go to the end regardless of asc/desc.
    def sort_key(item: tuple[Path, int | None]):
        p, y = item
        if y is None:
            return (1, 0, p.name)
        return (0, -y if reverse else y, p.name)

    return sorted(dated, key=sort_key)


def _stage_cmds(args, model_arg: str) -> list[str]:
    """The per-movie pipeline commands, as bash lines using $pdf / $id / $OUT."""
    start = STAGES.index(args.start)
    through = STAGES.index(args.through)

    llm = model_arg
    if args.concurrency is not None:
        llm += f" --concurrency {args.concurrency}"

    # Stage 1 builds the run folder $OUT/$id/$SLUG itself; stages 2-4 read from
    # it and write their output next to the input (the same run folder).
    parse = (f'"$PYTHON" -m {STAGE_MODULE["parse"]} --backend "$BACKEND" '
             f'--pdfs "$pdf" --output-dir "$OUT"'
             f'{llm} --render-scale {args.render_scale}')
    combine = (f'"$PYTHON" -m {STAGE_MODULE["combine"]} "$run/{ARTIFACTS["parsed_image"]}"')
    summarize = (f'"$PYTHON" -m {STAGE_MODULE["summarize"]} --backend "$BACKEND" '
                 f'"$run/{ARTIFACTS["screenplay"]}"{llm}')
    resolve = (f'"$PYTHON" -m {STAGE_MODULE["resolve"]} --backend "$BACKEND" '
               f'"$run/{ARTIFACTS["screenplay_summarized"]}"{llm}')

    all_cmds = [parse, combine, summarize, resolve]
    return all_cmds[start : through + 1]


def build_sbatch(args, movies: list[tuple[Path, int | None]]) -> str:
    # Model override: in --serve mode every stage uses the served model;
    # otherwise pass --model only when the user asked for one.
    if args.serve:
        model_arg = f" --model {shlex.quote(args.vllm_model)}"
    elif args.model:
        model_arg = f" --model {shlex.quote(args.model)}"
    else:
        model_arg = ""

    slug = model_slug(args.backend, run_model(args))
    array_lines = "\n".join(
        f'    {shlex.quote(str(p.resolve()))}    # {y if y is not None else "????"}'
        for p, y in movies
    )
    stage_cmds = "\n    ".join(_stage_cmds(args, model_arg))
    # Stage 1 prompts with page images, so the vision encoder must stay loaded;
    # a text-only run of stages 2-4 serves leaner without it.
    preamble = slurm.script_preamble(
        args,
        generator="lfvqa.dataset.script_parsing.submit_jobs",
        summary=(f"Parses {len(movies)} screenplay(s) in {args.order}ending release-year "
                 f"order,\n# running stages '{args.start}'->'{args.through}' on each, one "
                 f"at a time.\n# Outputs land in $OUT/<film>/{slug}/."),
        serve=args.serve,
        language_model_only=args.start != "parse",
    )

    return f"""{preamble}
BACKEND={shlex.quote(args.backend)}
OUT={shlex.quote(args.output_dir)}
SLUG={shlex.quote(slug)}
mkdir -p "$OUT"

# Movies in {args.order}ending release-year order (path  # year):
PDFS=(
{array_lines}
)

parse_one() {{
    local pdf="$1"
    local id run
    id="$(basename "${{pdf%.*}}")"
    run="$OUT/$id/$SLUG"
    echo "======== [$id] -> $run ========"
    {stage_cmds}
}}

failed=()
for pdf in "${{PDFS[@]}}"; do
    if ! parse_one "$pdf"; then
        echo "[ERROR] pipeline failed for: $pdf" >&2
        failed+=("$pdf")
    fi
done

echo "==== Done: {len(movies)} movie(s) attempted, ${{#failed[@]}} failed. ===="
if (( ${{#failed[@]}} )); then printf '  FAILED: %s\\n' "${{failed[@]}}"; exit 1; fi
"""


def main():
    p = argparse.ArgumentParser(
        description="Create a Slurm job that parses a directory of screenplay "
                    "PDFs in release-year order.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("scripts_dir", nargs="?", default=str(paths.PDF_DIR),
                   help="Directory of *.pdf screenplays (year in each filename).")
    p.add_argument("--order", choices=("asc", "desc"), default="asc",
                   help="asc = earliest release year first; desc = newest first.")
    p.add_argument("--year", nargs="+", metavar="YEAR", default=None,
                   help="Only parse movies from these release years. Each value "
                        "is a year (2025) or an inclusive range (1990-2000); "
                        "e.g. --year 1957 1990-1995 2025.")
    p.add_argument("--force", action="store_true",
                   help="Re-parse movies even if their output already exists "
                        "(by default, already-parsed movies are skipped).")
    p.add_argument("--from", dest="start", choices=STAGES, default="parse",
                   help="First stage to run per movie (parse<combine<summarize"
                        "<resolve). Use it to resume a partially-parsed corpus or "
                        "re-run only later stages; the stages before it must "
                        "already exist in --output-dir.")
    p.add_argument("--through", choices=STAGES, default="resolve",
                   help="Last stage to run per movie "
                        "(parse<combine<summarize<resolve).")

    p.add_argument("--backend", choices=("openai", "qwen"), default="openai",
                   help="LLM backend passed to each stage.")
    p.add_argument("--model", default=None,
                   help="Override the model for every LLM stage. If omitted, each "
                        "stage uses its per-backend default (qwen: Qwen/Qwen3.5-27B, "
                        "which is multimodal, for every stage).")
    p.add_argument("--concurrency", type=int, default=None,
                   help="Per-stage in-flight concurrency (default: per-backend).")
    p.add_argument("--render-scale", type=float, default=2.0,
                   help="Stage-1 PDF render scale (2.0 ~ 144 DPI).")
    p.add_argument("--output-dir", default=str(paths.SCRIPTS_DIR),
                   help="Root for <film>/<model_slug>/ parse artifacts.")
    # --python comes from slurm.add_slurm_args below.

    # vLLM serve-in-job (qwen only). Qwen3.5-27B is multimodal, so ONE server
    # covers both the Stage-1 page parse and the text stages; the vision encoder
    # is kept automatically when Stage 1 is in the run (see build_sbatch).
    slurm.add_vllm_args(p, model="Qwen/Qwen3.5-27B")

    # Defaults mirror the usual interactive allocation:
    #   salloc --gres=gpu:1 --partition <partition> -t 48:00:00 --mem 64G --cpus-per-task 8
    slurm.add_slurm_args(p, job_name="parse-scripts")

    args = p.parse_args()

    if args.serve and args.backend != "qwen":
        p.error("--serve only applies to --backend qwen")
    if args.serve and not args.gres:
        print("[WARN] --serve without --gres: the job won't request a GPU.", file=sys.stderr)
    if STAGES.index(args.start) > STAGES.index(args.through):
        p.error(f"--from '{args.start}' is after --through '{args.through}'")

    scripts_dir = Path(args.scripts_dir)
    if not scripts_dir.is_dir():
        p.error(f"scripts_dir does not exist: {scripts_dir}")

    movies = ordered_pdfs(scripts_dir, args.order)

    # --year: keep only the requested release years (year-less PDFs can't match).
    if args.year:
        allowed = parse_year_filter(args.year)
        before = len(movies)
        movies = [(p, y) for p, y in movies if y in allowed]
        shown = ", ".join(str(y) for y in sorted(allowed)[:10])
        print(f"--year filter ({shown}{' ...' if len(allowed) > 10 else ''}): "
              f"{len(movies)}/{before} movie(s) match.")
        if not movies:
            raise SystemExit("No movies match the --year filter.")

    out_dir = Path(args.output_dir)
    slug = model_slug(args.backend, run_model(args))

    def artifact_exists(p: Path, stage: str) -> bool:
        return (run_dir(out_dir, p.stem, slug)
                / ARTIFACTS[STAGE_ARTIFACT[stage]]).exists()

    # Already parsed through the target stage -> skip unless --force.
    done = {p for p, _ in movies if artifact_exists(p, args.through)}
    # When --from skips earlier stages, those stages' output must already exist.
    start_idx = STAGES.index(args.start)
    prereq_stage = None if start_idx == 0 else STAGES[start_idx - 1]
    missing_input = {p for p, _ in movies
                     if prereq_stage and not artifact_exists(p, prereq_stage)}

    def state_of(p: Path) -> str:
        if p in missing_input:
            return "skip (no input)"
        if p in done:
            return "FORCE re-run" if args.force else "skip (done)"
        return "run"

    runnable = {"run", "FORCE re-run"}
    todo = [(p, y) for p, y in movies if state_of(p) in runnable]

    print(f"\n{len(movies)} screenplay(s) selected, {args.order}ending by release "
          f"year (stages '{args.start}'->'{args.through}', outputs in "
          f"{out_dir}/<id>/{slug}/):")
    for p_, y in movies:
        print(f"  [{state_of(p_):>14}]  {y if y is not None else '????'}  {p_.name}")
    if done and not args.force:
        print(f"\n{len(done)} already parsed -> skipped (use --force to re-run).")
    if missing_input:
        print(f"{len(missing_input)} missing their '{prereq_stage}' output "
              f"(in {out_dir}/<id>/{slug}/) -> skipped (run earlier stages "
              f"first, or use --from parse).")
    if not todo:
        raise SystemExit("Nothing to do for the selected movies "
                         "(all already parsed, or missing required input).")

    print(f"\n{len(todo)} movie(s) to parse")
    slurm.write_and_submit(args, build_sbatch(args, todo))


if __name__ == "__main__":
    main()
