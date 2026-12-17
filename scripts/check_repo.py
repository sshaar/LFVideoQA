#!/usr/bin/env python
"""Import every module and run every CLI's ``--help``.

    python scripts/check_repo.py
    make check

Cheap, offline, and it catches the failure mode a refactor actually produces: a
module that imports fine but whose ``main()`` references a name that moved. A
plain import sweep misses those, because argparse defaults are evaluated inside
``main()``, not at import time.

Exits non-zero on the first category with failures, listing all of them.
"""

from __future__ import annotations

import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
sys.path.insert(0, str(SRC))


def check_imports() -> list[str]:
    import lfvqa

    failures = []
    for module in pkgutil.walk_packages(lfvqa.__path__, "lfvqa."):
        try:
            importlib.import_module(module.name)
        except Exception as exc:                       # noqa: BLE001 — reporting, not handling
            failures.append(f"{module.name}: {type(exc).__name__}: {exc}")
    return failures


def check_clis() -> list[str]:
    from lfvqa.cli import MODULES

    failures = []
    for name, module in sorted(MODULES.items()):
        res = subprocess.run([sys.executable, "-m", module, "--help"],
                             capture_output=True, text=True, cwd=REPO, timeout=120)
        if res.returncode != 0:
            tail = (res.stderr or res.stdout).strip().splitlines()[-1:] or ["(no output)"]
            failures.append(f"lfvqa {name} ({module}): {tail[0]}")
    return failures


def check_sbatch() -> list[str]:
    """Every sbatch/sh in slurm/ must at least parse as bash."""
    failures = []
    for script in sorted((REPO / "slurm").rglob("*")):
        if script.suffix not in {".sbatch", ".sh"} or not script.is_file():
            continue
        if script.parent.name == "generated":          # regenerable, not source
            continue
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        if res.returncode != 0:
            failures.append(f"{script.relative_to(REPO)}: {res.stderr.strip().splitlines()[0]}")
    return failures


def check_paths() -> list[str]:
    """Warn (do not fail) when a data tree the pipeline expects is empty."""
    from lfvqa import paths

    notes = []
    for label, path in [("screenplay PDFs", paths.PDF_DIR),
                        ("parsed scripts", paths.SCRIPTS_DIR),
                        ("belief timelines", paths.BELIEFS_DIR),
                        ("subtitles", paths.SUBTITLES_DIR),
                        ("character banks", paths.CHARACTERS_DIR),
                        ("QA artifacts", paths.QA_DIR),
                        ("per-film indices", paths.INDEX_DIR),
                        ("video (baseline input)", paths.VIDEO_DIR)]:
        if not path.exists():
            notes.append(f"{label:<24} MISSING  {path}")
        elif not any(path.iterdir()):
            notes.append(f"{label:<24} empty    {path}")
    return notes


def main() -> int:
    failed = False
    for label, check in [("imports", check_imports),
                         ("CLIs (--help)", check_clis),
                         ("slurm scripts (bash -n)", check_sbatch)]:
        problems = check()
        status = f"{len(problems)} FAILED" if problems else "ok"
        print(f"{label:<26} {status}")
        for problem in problems:
            print(f"    {problem}")
        failed = failed or bool(problems)

    notes = check_paths()
    print(f"{'data trees':<26} {len(notes)} empty/missing (informational)")
    for note in notes:
        print(f"    {note}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
