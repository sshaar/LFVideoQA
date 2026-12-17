"""Local JSON-file cache for LLM responses, keyed by arbitrary string.

Each entry is stored as its own JSON file under ``<repo>/.cache/`` so the
cache survives across runs without a Redis server. Filenames are a
sha256-prefix of the key (keys often contain ``[`` / ``]`` / ``:`` which are
awkward in paths); the original key is stored inside the file so
``clear_keys_by_pattern`` can match against the un-hashed key with a glob.

Model namespacing: cache keys are model-agnostic by default, so prompt
results from different models would collide. Call ``set_active_model(name)``
once at process startup to fold the model name into every cache key — this
way ``get_cached_response``/``save_to_cache``/``clear_keys_by_pattern`` all
operate on a per-model namespace and different models never share an entry.
The model prefix is baked into the stored key (not just the hash) so
``clear_keys_by_pattern`` stays scoped to the active model.

Location: ``lfvqa.paths.CACHE_DIR`` decides where entries live (node-local scratch
by default; see that module for the override vars and why the default path is
frozen). Keys are content-derived, never path-derived, so moving this module
cannot invalidate an entry.
"""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from lfvqa import paths

CACHE_DIR = paths.CACHE_DIR

# The cache dir is created once per process on first write. On NFS a
# ``mkdir(exist_ok=True)`` is still a metadata round-trip, so we don't want to
# pay it on every ``save_to_cache`` call.
_dir_ready = False

# Active model for cache namespacing. ``None`` preserves the legacy,
# model-agnostic behavior (used by callers that never set a model).
_active_model: str | None = None


def set_active_model(model: str | None) -> None:
    """Namespace all subsequent cache operations by ``model``.

    Call once near process startup (e.g. with ``args.model``). Passing
    ``None`` restores the un-namespaced behavior.
    """
    global _active_model
    _active_model = model


def get_active_model() -> str | None:
    return _active_model


def _namespaced(cache_key: str) -> str:
    """Prefix ``cache_key`` with the active model, if any.

    The prefix becomes part of both the hashed filename and the stored
    ``key`` field, so two models never collide and ``clear_keys_by_pattern``
    only matches the active model's entries.
    """
    if _active_model:
        return f"[model={_active_model}]:{cache_key}"
    return cache_key


def _compile_glob(pattern: str) -> re.Pattern:
    """Treat ``*`` and ``?`` as wildcards and everything else as a literal.

    Cache keys contain ``[`` and ``]`` (e.g. ``[title]:[Pass1]:scene``), so
    ``fnmatch`` is wrong here — it would read the brackets as character
    classes. We escape every char and substitute the wildcards back in.
    """
    parts = []
    for ch in pattern:
        if ch == "*":
            parts.append(".*")
        elif ch == "?":
            parts.append(".")
        else:
            parts.append(re.escape(ch))
    return re.compile("".join(parts) + r"\Z")


def _path_for_key(cache_key: str) -> Path:
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"{digest}.json"


def get_cached_response(cache_key: str) -> dict | None:
    cache_key = _namespaced(cache_key)
    path = _path_for_key(cache_key)
    # A single open() is one round-trip; the previous is_file()+open() paid an
    # extra GETATTR (≈2x slower per read on NFS). A missing file is the common
    # "miss"; a truncated/corrupt entry (e.g. a crash mid-write on a prior run)
    # is also treated as a miss so the unit recomputes instead of crashing.
    try:
        with open(path, "r", encoding="utf-8") as f:
            entry = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):  # ValueError covers json.JSONDecodeError
        return None
    return entry["value"]


def save_to_cache(cache_key: str, response_data: dict) -> None:
    global _dir_ready
    cache_key = _namespaced(cache_key)
    if not _dir_ready:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _dir_ready = True
    path = _path_for_key(cache_key)
    payload = json.dumps(
        {"key": cache_key, "value": response_data},
        sort_keys=True,
        ensure_ascii=True,
    )
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp-", dir=CACHE_DIR)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def clear_keys_by_pattern(pattern: str) -> int:
    """Delete cache entries whose original key matches a glob pattern.

    Returns the count deleted. Iterates every file in the cache directory
    and inspects the stored ``key`` field — fine for occasional invalidation,
    not for a hot path.

    When an active model is set, the pattern is scoped to that model's
    namespace so a clear only affects the active model's entries.
    """
    if not CACHE_DIR.is_dir():
        return 0
    matcher = _compile_glob(_namespaced(pattern))
    deleted = 0
    for path in CACHE_DIR.glob("*.json"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                entry = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        key = entry.get("key")
        if isinstance(key, str) and matcher.match(key):
            path.unlink()
            deleted += 1
    return deleted
