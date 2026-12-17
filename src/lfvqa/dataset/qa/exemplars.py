"""Load the worked QA exemplars S1 injects into its drafting prompt.

Source: ``prompts/exemplars-bugonia.md`` (beside this module) — 48 hand-written
examples, ~3 per q_type, each a question + gold answer with provenance + rubric
seeds. The design's P1 prompt injects ``{q_type spec + 2 exemplars}``.

Every exemplar is from **bugonia-2025**, which is why S1 must never be asked to draft
for bugonia off these: it would be shown the answers to its own film. The drafter
only ever sees exemplars from a *different* film than the pack it is drafting for.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

from lfvqa import paths

EXEMPLAR_DOC = Path(__file__).parent / "prompts" / "exemplars-bugonia.md"

#: Every exemplar in the bank is drawn from this film.
EXEMPLAR_FILM = "bugonia-2025"

_SECTION = re.compile(r"^## ((?:Q|N|T)\d+)\b.*$", re.M)
_ENTRY = re.compile(r"^\*\*((?:Q|N|T)\d+-[a-z])\*\*.*$", re.M)


@lru_cache(maxsize=1)
def load_exemplars(path: Path = EXEMPLAR_DOC) -> Dict[str, List[str]]:
    """q_type -> [exemplar text]. Empty dict if the doc is absent."""
    if not path.exists():
        return {}
    text = path.read_text()
    out: Dict[str, List[str]] = {}
    sections = list(_SECTION.finditer(text))
    for i, match in enumerate(sections):
        q_type = match.group(1)
        end = sections[i + 1].start() if i + 1 < len(sections) else len(text)
        body = text[match.end():end]
        entries = list(_ENTRY.finditer(body))
        chunks = []
        for j, entry in enumerate(entries):
            stop = entries[j + 1].start() if j + 1 < len(entries) else len(body)
            chunk = body[entry.start():stop].strip()
            if chunk:
                chunks.append(chunk)
        if chunks:
            out[q_type] = chunks
    return out


def exemplars_for(q_type: str, n: int = 2) -> List[str]:
    """Up to ``n`` exemplars for a q_type; empty when the bank has none.

    Returning nothing is better than substituting another type's: an exemplar is
    what teaches the reasoning pattern, and the wrong pattern is worse than none.
    """
    return load_exemplars().get(q_type, [])[:n]
