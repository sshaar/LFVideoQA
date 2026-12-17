"""The specs, in one place, so cross-cutting layers iterate rather than hard-code.

``caps.py`` and ``registry.py`` both need every tool's contract. Importing the tool
modules from here — rather than from each other — keeps the dependency a straight
line (tool module -> spec; inventory -> tool modules; caps/registry -> inventory) and
means adding a tool is one import, not an edit in each layer that happens to care.

Every tool has carried a spec since the 2026-08-31 migration completed; a tool
absent here is a tool that does not exist.
"""

from __future__ import annotations

from typing import Dict

from lfvqa.experiments.tools import (browse_timeline, character_presence,
                                   find_clips, subtitle_search, transcribe, vqa)
from lfvqa.experiments.tools.spec import ToolSpec

#: tool name -> spec, for tools that have been migrated.
SPECS: Dict[str, ToolSpec] = {
    spec.name: spec for spec in (
        browse_timeline.SPEC,
        find_clips.SPEC,
        subtitle_search.SPEC,
        transcribe.SPEC,
        vqa.SPEC,
        character_presence.SPEC,
    )
}


def spec_for(name) -> ToolSpec | None:
    """Spec for a tool name (accepts ToolName or str); None if not yet migrated."""
    return SPECS.get(getattr(name, "value", name))
