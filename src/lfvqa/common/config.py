"""Tiny YAML config loader.

Deliberately dependency-light (PyYAML only). Supports ``${VAR}`` and
``${VAR:-default}`` environment interpolation and a ``defaults: [base.yaml]``
merge key so configs can compose without pulling in Hydra. Returns plain dicts;
callers validate into pydantic/dataclasses where they care.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict

import yaml

from lfvqa.paths import CONFIGS_DIR

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _interp(value: Any) -> Any:
    if isinstance(value, str):
        def repl(m: "re.Match[str]") -> str:
            name, default = m.group(1), m.group(2)
            return os.environ.get(name, default if default is not None else "")
        return _ENV_RE.sub(repl, value)
    if isinstance(value, dict):
        return {k: _interp(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interp(v) for v in value]
    return value


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(name_or_path: str | Path) -> Dict[str, Any]:
    """Load a config by path or by name relative to ``configs/``.

    ``load_config("tools/vqa")`` resolves to ``configs/tools/vqa.yaml``.
    A ``defaults: [other]`` list is merged first (left-to-right), then this
    file's own keys win.
    """
    path = Path(name_or_path)
    if not path.suffix:
        path = path.with_suffix(".yaml")
    if not path.is_absolute() and not path.exists():
        path = CONFIGS_DIR / path

    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    merged: Dict[str, Any] = {}
    for dep in raw.pop("defaults", []) or []:
        merged = _deep_merge(merged, load_config(CONFIGS_DIR / dep))
    merged = _deep_merge(merged, raw)
    return _interp(merged)
