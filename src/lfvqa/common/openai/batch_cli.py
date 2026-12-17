"""Generic argparse-based CLI for create / check / download / process pipelines.

Every batch entry-point script in this repo follows the same shape:

    create   — build batch input JSONL(s), submit them
    check    — poll batch status; resubmit terminal failures, retry partials
    download — fetch output JSONL for completed batches
    process  — merge downloaded outputs into per-pipeline JSON

The control flow for each subcommand is identical across pipelines — only the
"build the per-unit requests" and "merge the per-unit results" steps differ.
This module owns the control flow and accepts callbacks for the variation
points via `BatchPipeline`.
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .batch import (
    RateLimiter, check_and_retry_batch, download_batch_output,
    get_completed_batch_paths, get_model_rate_limits, load_batch_output,
    submit_batch, update_batch_ids_file,
)
from .llm import init_client


CreateFn = Callable[..., list[Path]]
ProcessFn = Callable[..., None]
ArgAdder = Callable[[argparse.ArgumentParser], None]
HeaderFn = Callable[..., None]


def _noop(*_args, **_kwargs) -> None:
    """Default for optional argparse-hook fields on BatchPipeline."""


@dataclass
class BatchPipeline:
    """Per-pipeline plug-points for the generic batch CLI.

    `create_batches` and `process_results` carry the pipeline-specific work.
    Every other field is shared scaffolding handled by `run_cli`.

    Callback signatures:
        create_batches(args, *, model, batch_dir, max_requests, skip_paths,
                       max_tokens, timestamp) -> list[Path]
        process_results(args, *, results, output_dir) -> None
        print_create_header(args, *, model, timestamp) -> None
        add_create_args(parser) -> None
        add_process_args(parser) -> None
    """

    name: str
    description: str
    default_model: str
    create_batches: CreateFn
    process_results: ProcessFn
    add_create_args: ArgAdder = field(default=_noop)
    add_process_args: ArgAdder = field(default=_noop)
    print_create_header: HeaderFn = field(default=_noop)
    default_output_dir: str = "output"


# ----------    Subcommand drivers    ----------

def _cmd_create(args: argparse.Namespace, pipeline: BatchPipeline) -> None:
    batch_dir = Path(args.batch_dir)
    batch_ids_path = batch_dir / "batch_ids.jsonl"
    model_name = args.model

    model_limits = get_model_rate_limits(model_name)
    tpm = args.tpm if args.tpm is not None else model_limits["tpm"]
    tpd = args.tpd if args.tpd is not None else model_limits["tpd"]
    max_tok = (args.max_tokens_per_batch
               if args.max_tokens_per_batch is not None else int(tpm * 0.8))
    max_req = args.max_requests
    timestamp = int(time.time())

    pipeline.print_create_header(args, model=model_name, timestamp=timestamp)
    print(f"Limits: TPM={tpm:,}, TPD={tpd:,}, max_tokens_per_batch={max_tok:,}"
          + (f", max_requests_per_batch={max_req}" if max_req else ""))

    skip_paths: set[str] | None = None
    if args.skip_completed:
        skip_paths = get_completed_batch_paths(batch_ids_path, batch_dir / "output-files")
        print(f"Will skip {len(skip_paths)} batch file(s) that already have downloaded output.")

    batch_fps = pipeline.create_batches(
        args,
        model=model_name,
        batch_dir=batch_dir / "input-files",
        max_requests=max_req,
        skip_paths=skip_paths,
        max_tokens=max_tok,
        timestamp=timestamp,
    )

    if args.no_submit:
        for fp in batch_fps:
            if fp.stat().st_size > 0:
                print(f"  Batch file created but not submitted (--no-submit): {fp}")
        return

    rate_limiter = RateLimiter(tpm=tpm, tpd=tpd)
    for fp in batch_fps:
        if fp.stat().st_size == 0:
            print("  Batch file is empty (all results cached). Nothing to submit.")
            continue
        submit_batch(fp, batch_ids_path, rate_limiter=rate_limiter)


def _cmd_check(args: argparse.Namespace, pipeline: BatchPipeline) -> None:
    batch_dir = Path(args.batch_dir)
    batch_ids_path = batch_dir / "batch_ids.jsonl"

    with open(batch_ids_path) as f:
        all_batches = [json.loads(line) for line in f]

    targets = set(args.batch_ids) if args.batch_ids else None
    file_updated = False
    for b in all_batches:
        if targets is not None and b["id"] not in targets:
            continue
        new_id, was_resubmitted = check_and_retry_batch(
            b["id"], b.get("input_file_id"), batch_ids_path, retry=args.retry,
        )
        if was_resubmitted:
            b["id"] = new_id
            file_updated = True
    if file_updated:
        update_batch_ids_file(batch_ids_path, all_batches)


def _cmd_download(args: argparse.Namespace, pipeline: BatchPipeline) -> None:
    batch_dir = Path(args.batch_dir)
    batch_ids_path = batch_dir / "batch_ids.jsonl"
    output_files_dir = batch_dir / "output-files"

    if args.batch_ids:
        for batch_id in args.batch_ids:
            download_batch_output(batch_id, output_files_dir, force=args.force)
        return

    with open(batch_ids_path) as f:
        all_batches = [json.loads(line) for line in f]
    for b in all_batches:
        download_batch_output(b["id"], output_files_dir, force=args.force)


def _cmd_process(args: argparse.Namespace, pipeline: BatchPipeline) -> None:
    output_dir = Path(args.output_dir)
    results: dict[str, dict] = {}
    for output_file in args.output_files:
        path = Path(output_file)
        print(f"Loading batch output from {path}")
        file_results = load_batch_output(path)
        print(f"  {len(file_results)} results")
        results.update(file_results)
    print(f"Total: {len(results)} results from {len(args.output_files)} file(s)")
    pipeline.process_results(args, results=results, output_dir=output_dir)


# ----------    Argparse setup    ----------

def _add_create_common(p: argparse.ArgumentParser, default_model: str) -> None:
    p.add_argument("--model", default=default_model)
    p.add_argument("--batch-dir", default="batch", help="Directory for batch files")
    p.add_argument("--no-submit", action="store_true",
                   help="Only create the file, don't submit")
    p.add_argument("--max-requests", type=int, default=None,
                   help="Max requests per batch file. "
                        "Splits into multiple batches if exceeded.")
    p.add_argument("--max-tokens-per-batch", type=int, default=None,
                   help="Max estimated input tokens per batch file. "
                        "Defaults to 80%% of the model's TPM.")
    p.add_argument("--tpm", type=int, default=None,
                   help="Override tokens-per-minute limit for submission throttling. "
                        "Defaults to the model's tier limit.")
    p.add_argument("--tpd", type=int, default=None,
                   help="Override tokens-per-day limit for submission throttling. "
                        "Defaults to the model's tier limit.")
    p.add_argument("--skip-completed", action="store_true",
                   help="Skip creating batch files whose output already exists "
                        "in batch/output-files.")


def _add_check_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--batch-ids", nargs="+", help="Specific batch IDs to check")
    p.add_argument("--batch-dir", default="batch")
    p.add_argument("--retry", action="store_true",
                   help="Resubmit failed/expired/cancelled batches and create "
                        "retry batches for partially-failed completions. "
                        "Without this flag, check only reports status.")


def _add_download_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--batch-ids", nargs="+", help="Specific batch IDs to download")
    p.add_argument("--batch-dir", default="batch")
    p.add_argument("--force", action="store_true",
                   help="Re-download outputs even if the local file already exists.")


def _add_process_common(p: argparse.ArgumentParser, default_output_dir: str) -> None:
    p.add_argument("output_files", nargs="+",
                   help="Path(s) to downloaded batch output JSONL file(s)")
    p.add_argument("--output-dir", default=default_output_dir,
                   help="Where to write per-pipeline JSON")
    p.add_argument("--batch-dir", default="batch")


def build_parser(pipeline: BatchPipeline) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=pipeline.description)
    sub = parser.add_subparsers(dest="command", required=True, help="Batch operation")

    # Subparser order:
    #   1) pipeline-specific args first — so any positional args land before
    #      the common positionals (e.g. process's `output_files`).
    #   2) common args last.

    p = sub.add_parser("create", help="Create and submit batch input file(s)")
    pipeline.add_create_args(p)
    _add_create_common(p, pipeline.default_model)
    p.set_defaults(func=lambda a: _cmd_create(a, pipeline))

    p = sub.add_parser("check", help="Check status of submitted batches")
    _add_check_common(p)
    p.set_defaults(func=lambda a: _cmd_check(a, pipeline))

    p = sub.add_parser("download", help="Download completed batch outputs")
    _add_download_common(p)
    p.set_defaults(func=lambda a: _cmd_download(a, pipeline))

    p = sub.add_parser("process", help="Process downloaded batch outputs")
    pipeline.add_process_args(p)
    _add_process_common(p, pipeline.default_output_dir)
    p.set_defaults(func=lambda a: _cmd_process(a, pipeline))

    return parser


def run_cli(pipeline: BatchPipeline) -> None:
    args = build_parser(pipeline).parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable not set")
        sys.exit(1)
    init_client(api_key)

    args.func(args)
