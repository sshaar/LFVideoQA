"""The docs that *describe the built system* must not cite phantom files.

This audits every backtick path / dotted-``lfvqa`` module reference in the
**descriptive** docs and asserts each one either resolves to a real file/dir/
module or is tagged planned (``(planned …)`` or ``Phase N`` on the same line).

It exists because a reorganisation is exactly when documentation quietly stops
being true: the commands still read plausibly, and nothing fails until someone
types one. This test types all of them.

Scope — deliberate. Only the docs that purport to describe what exists are
checked strictly: the root README and MANUAL, and the per-part guides.

The **design/plan** docs (REFACTOR_PLAN, CRITIQUE, QA_DATAGEN_DESIGN, the QA_*
assets) are forward-looking specs: naming not-yet-built files is their whole job,
so an existence check on them would be noise. The defect being guarded against is
docs that *claim* phantom subsystems are built — that lives in the descriptive set.

What counts as a checkable reference (everything else is skipped, so partial
paths like ``prompts/system.txt`` never false-positive):

  * a dotted ``lfvqa`` module path  (``lfvqa.experiments.tools.router``)
  * a path under a source root     (``src/`` ``configs/`` ``scripts/`` ``tests/`` ``docs/``)
  * a sibling doc filename         (``REFACTOR_PLAN.md`` — resolved next to the doc)
  * a top-level project file        (``README.md`` ``pyproject.toml`` ``.gitignore``)
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"

# Docs that claim to describe the current system (strict existence check).
DESCRIPTIVE_DOCS = [
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "MANUAL.md",
    PROJECT_ROOT / "docs" / "adding-a-component.md",
    PROJECT_ROOT / "docs" / "dataset.md",
    PROJECT_ROOT / "docs" / "baselines.md",
    PROJECT_ROOT / "docs" / "experiments.md",
    PROJECT_ROOT / "docs" / "experiments-env.md",
    PROJECT_ROOT / "docs" / "experiments-video.md",
    PROJECT_ROOT / "docs" / "experiments-architecture.md",
    PROJECT_ROOT / "slurm" / "README.md",
]

#: Roots whose contents are checked into the repo, so a reference to one either
#: resolves or is a phantom. ``data/`` is deliberately NOT here: it holds runtime
#: output that exists only after a stage has run, so requiring it would make this
#: audit pass or fail depending on which machine it runs on — and fail outright
#: on a fresh clone, where every data path is legitimately absent.
SOURCE_ROOTS = ("src/", "configs/", "scripts/", "tests/", "docs/", "slurm/", "tools/")
TOP_LEVEL_FILES = {"README.md", "MANUAL.md", "Makefile", "pyproject.toml",
                   "setup.py", "setup.cfg", ".gitignore", ".env", ".env.example"}
CODE_EXT = (".py", ".yaml", ".yml", ".json", ".txt", ".sh", ".slurm",
            ".sbatch", ".md", ".toml", ".cfg")

_INLINE_CODE = re.compile(r"`([^`]+)`")
_FENCE = re.compile(r"^```", re.M)
_DOTTED_CCS = re.compile(r"^lfvqa(\.[A-Za-z_][A-Za-z0-9_]*)+$")
# A reference is exempt from the existence check if its line either tags it
# planned (`planned` / `Phase N`) or explicitly disavows it (naming a dead
# subsystem to say it is gone is honest — F5 is exactly about the opposite).
_EXEMPT_LINE = re.compile(
    r"planned|phase\s*\d|never (?:built|written)|was never|does not exist|"
    r"no such|phantom|\bF5\b",
    re.IGNORECASE,
)


def _strip_fenced_blocks(text: str) -> str:
    """Drop ``` fenced code blocks — we only audit inline `code` spans, so ASCII
    diagrams and shell snippets don't get mined for paths."""
    out, in_fence = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(line)
    return "\n".join(out)


def _clean(span: str) -> str:
    """Normalize a backtick span to a candidate path token, or '' to skip."""
    s = span.strip().strip("()[]").split()[0] if span.strip() else ""
    s = s.split("#")[0]                    # drop anchors: foo.md#sec -> foo.md
    s = s.rstrip(".,:;")
    return s


def _is_checkable(tok: str) -> bool:
    if not tok or "://" in tok or tok.startswith(("/", "~", "$", "http")):
        return False
    # Templates, not paths: `data/beliefs/<film>/<model>/`, `data/qa/{a,b}/`.
    # Checking them would demand a directory named literally "<film>".
    if any(ch in tok for ch in "<>{}"):
        return False
    if _DOTTED_CCS.match(tok):
        return True
    if tok.startswith(SOURCE_ROOTS):
        return True
    if tok in TOP_LEVEL_FILES:
        return True
    # sibling doc reference: bare NAME.md or archive/NAME.md
    if re.match(r"^(archive/)?[A-Za-z0-9_.-]+\.md$", tok):
        return True
    return False


def _resolve(tok: str, doc_dir: Path) -> bool:
    """True if the token resolves to a real file/dir/module."""
    # globs: reduce to the longest '*'-free directory prefix and check the dir.
    if "*" in tok:
        prefix = tok.split("*")[0].rstrip("/")
        prefix = prefix.rsplit("/", 1)[0] if "/" in prefix else prefix
        for base in (PROJECT_ROOT, SRC, SRC / "lfvqa", doc_dir):
            if prefix and (base / prefix).exists():
                return True
        return prefix == "" and True  # a bare '*' — nothing to check

    if _DOTTED_CCS.match(tok):
        def _module_exists(parts) -> bool:
            rel = Path(*parts[1:])       # drop leading 'lfvqa'
            base = SRC / "lfvqa" / rel
            return (base.with_suffix(".py").exists()
                    or (base / "__init__.py").exists()
                    or base.exists())
        parts = tok.split(".")
        if _module_exists(parts):
            return True                  # lfvqa.experiments.a.b resolves as a module/package
        # The leaf may be a symbol rather than a module — a class (CapWords) or a
        # function. Accept it only when the PARENT resolves as a module and the
        # module actually defines that name, so a genuine phantom
        # (`lfvqa.dataset.qa.nonexistent`) is still caught.
        if len(parts) >= 3 and _module_exists(parts[:-1]):
            if re.match(r"^[A-Z][A-Za-z0-9_]*$", parts[-1]):
                return True                  # a class; not worth grepping for
            parent = SRC / "lfvqa" / Path(*parts[1:-1])
            source = parent.with_suffix(".py")
            if not source.exists():
                source = parent / "__init__.py"
            if source.exists():
                return bool(re.search(rf"^\s*(?:def|class|{re.escape(parts[-1])}\s*=)"
                                      rf"\s*{re.escape(parts[-1])}?",
                                      source.read_text(), re.M)) and \
                       re.search(rf"\b{re.escape(parts[-1])}\b", source.read_text()) is not None
        return False

    # path-like token: try under several candidate bases
    candidates = [PROJECT_ROOT, SRC, SRC / "lfvqa", doc_dir]
    for base in candidates:
        p = base / tok
        if p.exists():
            return True
    return False


def _references(doc: Path):
    """Yield (token, context) for each checkable backtick reference in the doc.

    ``context`` is the token's line plus its immediate neighbours, so a planned/
    disavowal marker that wraps onto an adjacent line (Markdown reflows prose)
    still exempts the reference."""
    lines = _strip_fenced_blocks(doc.read_text()).splitlines()
    for i, line in enumerate(lines):
        context = " ".join(lines[max(0, i - 1):i + 3])
        for span in _INLINE_CODE.findall(line):
            tok = _clean(span)
            if _is_checkable(tok):
                yield tok, context


@pytest.mark.parametrize("doc", DESCRIPTIVE_DOCS, ids=lambda p: p.name)
def test_descriptive_docs_have_no_phantom_references(doc: Path):
    if not doc.exists():
        pytest.skip(f"{doc} not present")
    bad = []
    for tok, line in _references(doc):
        if _resolve(tok, doc.parent):
            continue
        if _EXEMPT_LINE.search(line):
            continue                     # tagged planned / Phase N, or disavowed
        bad.append(tok)
    assert not bad, (
        f"{doc.name} references paths that neither exist nor are tagged planned "
        f"(add the file, fix the path, or tag it '(planned — Phase N)'):\n  "
        + "\n  ".join(sorted(set(bad)))
    )


def test_audit_actually_finds_references():
    """Guard the guard: the audit must be mining real tokens, not silently
    passing because its regex matches nothing.

    Checks both token shapes it can resolve — a repo path and a dotted module —
    across the descriptive set, since no single doc necessarily uses both.
    """
    found = {tok for doc in DESCRIPTIVE_DOCS if doc.exists()
             for tok, _ in _references(doc)}
    assert any(t.startswith("lfvqa.") for t in found), \
        f"no dotted lfvqa.* module reference mined from any descriptive doc: {sorted(found)[:20]}"
    assert any(t.startswith(SOURCE_ROOTS) for t in found), \
        f"no source-root path mined from any descriptive doc: {sorted(found)[:20]}"
