"""Build the live tool set the agent is allowed to use.

Every tool is a :class:`~lfvqa.experiments.tools.base.Tool` bound to one
:class:`~lfvqa.experiments.tools.host.ToolHost`; which *realization* answers is
the host's granularity map, set per tool. Every contract lives on its tool's
own :class:`~lfvqa.experiments.tools.spec.ToolSpec` (the one-file-per-tool
migration completed 2026-08-31), so the description, caps and validators the
agent experiences cannot drift from the module that implements the behaviour.
A tool whose configured granularity has no realization is left out of the
inventory entirely, so the agent is never advertised a tool that cannot answer.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from lfvqa.common.logging import get_logger
from lfvqa.experiments.schemas import TOOL_IO, ToolName
from lfvqa.experiments.tools.base import Tool
from lfvqa.experiments.tools.host import ToolHost
from lfvqa.experiments.tools.inventory import spec_for

log = get_logger("lfvqa.experiments.tools.registry")


def description_for(tool: ToolName) -> str:
    """Agent-facing description, from the tool's own spec."""
    spec = spec_for(tool)
    if spec is None:
        raise KeyError(f"{tool.value} has no ToolSpec — every tool carries one "
                       f"since the 2026-08-31 migration")
    return spec.description


def validator_for(tool: ToolName):
    """Extra semantic validation (span caps, D2), from the tool's own spec."""
    spec = spec_for(tool)
    return spec.validate if spec is not None else None


def build_tools(host: ToolHost,
                enabled: Optional[List[str]] = None) -> Dict[ToolName, Tool]:
    """Instantiate the enabled tools against ``host``.

    Defaults to every tool whose configured granularity has a realization; an
    explicitly ``enabled`` tool that has none is an error rather than a silent
    drop, because an ablation arm that quietly ran without the tool it names
    would report a number about a different environment.
    """
    if enabled is not None:
        names = [ToolName(n) for n in enabled]
        missing = [n.value for n in names if not host.implemented(n)]
        if missing:
            raise ValueError(
                f"enabled tool(s) with no realization at the configured "
                f"granularity: {', '.join(missing)} (pending reimplementation)")
    else:
        names = [n for n in TOOL_IO if host.implemented(n)]
        skipped = [n.value for n in TOOL_IO if n not in names]
        if skipped:
            log.warning("inventory excludes pending tool(s): %s", ", ".join(skipped))
    return {n: Tool(n, description_for(n), host, validate=validator_for(n))
            for n in names}
