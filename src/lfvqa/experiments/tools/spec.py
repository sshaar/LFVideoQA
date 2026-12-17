"""What a tool *is*: one object owning its contract, evidence class, and caps.

A tool's identity used to be smeared across four files in three packages —
``schemas.py`` (arg/obs models), ``tools/registry.py`` (description, validators),
``tools/caps.py`` (list/byte caps), and one ``handle()`` branch per backend. Nothing
checked that the four agreed, which is not a style complaint: it is the direct cause
of every divergence the 2026-08-31 audit found (``GOLD_TOOLS.md`` §6) — two backends
returning different segment counts for the same call, a backend keying on an argument
the schema had deprecated, a field one realization cannot produce defaulting to a
number the agent reads as evidence.

A :class:`ToolSpec` colocates all of it. One file per tool, one place to change, and
a conformance test that iterates the specs rather than hard-coding what to compare.

Realizations stay *out* of the spec, as free functions in the same module that take
an already-loaded source (scenes, captions, cues) rather than a backend. That keeps
them pure — testable with a literal list, no index on disk, no film fixture — and
keeps every realization of a tool in the same file, where a divergence is visible in
one screen rather than across two packages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Type

from pydantic import BaseModel


class Granularity(str, Enum):
    """Which realization of a tool answers a call. One axis, toggled **per tool**,
    so an ablation can hold five tools fixed and move one.

    - ``gold``: answered from the time-stamped screenplay (scene summaries, scene
      text, scene rosters, script dialogue). The S4 privileged teacher runs on an
      all-gold map; observations are stamped so eval and RL can refuse them as
      measurements (usable for SFT, never as a number).
    - ``regular``: answered by a live model over the film itself at call time — a
      VLM on a freshly cut clip, at a frame rate the tool chooses.
    - ``fast``: answered from artifacts precomputed once per film on the uniform
      10s grid (clip captions, the SRT index, the face table). No model in the
      loop at call time, which is what makes an 8,000-rollout sweep affordable.
      A tool with no cheaper honest realization maps ``fast`` to the ``regular``
      function; the observation is still stamped with the granularity *asked for*,
      so an arm id never lies about its map.
    """

    gold = "gold"
    regular = "regular"
    fast = "fast"


#: tool -> granularity. The complete description of which realization answers
#: each tool in a run; part of every arm id and every cache key.
GranularityMap = Dict[str, Granularity]


def parse_granularity(default: str, overrides: Optional[List[str]] = None,
                      tool_names: Optional[List[str]] = None) -> GranularityMap:
    """A per-tool map from a default + ``tool=granularity`` override strings.

    ``parse_granularity("regular", ["find_clips=fast"])`` is the ablation idiom:
    one flag names the arm's tier, overrides move individual tools off it.
    """
    try:
        base = Granularity(default)
    except ValueError:
        raise ValueError(
            f"unknown granularity {default!r}; choose from "
            f"{', '.join(g.value for g in Granularity)}") from None
    names = tool_names if tool_names is not None else []
    out: GranularityMap = {n: base for n in names}
    for item in overrides or []:
        tool, sep, gran = item.partition("=")
        if not sep:
            raise ValueError(
                f"granularity override {item!r} must be tool=granularity, "
                f"e.g. find_clips=fast")
        if names and tool not in names:
            raise ValueError(
                f"granularity override names unknown tool {tool!r}; "
                f"tools: {', '.join(names)}")
        out[tool] = Granularity(gran)
    return out


class Evidence(str, Enum):
    """What a realization is permitted to know (``GOLD_TOOLS.md`` §2).

    The gate: every observation must derive from ``heard | seen``. ``read`` is the
    supervision target — gold answers, rubrics, belief records, the privileged
    appendix — and reaching it from the tool channel teaches the policy to expect a
    tool that cannot exist at inference. A spec that declares ``read`` must also
    carry a ``waiver`` saying who decided and why, so the override is visible in the
    code rather than discovered in the traces.
    """

    #: in the film's audio — subtitle cues. Exact timestamps.
    heard = "heard"
    #: visible on screen to a first-time viewer. Approximate timestamps in gold.
    seen = "seen"
    #: written down but not perceivable: interiority, motive, narrated intent,
    #: scene membership as opposed to frame presence.
    read = "read"


class Range(BaseModel):
    """A clip range in seconds — the only thing an ``in_range`` list accepts.

    Scene/location references belong to the screenplay, which the agent is
    defined as not having; they were removed from the schema in the realism
    audit and stay removed."""
    t_start: float
    t_end: float


def resolve_window(in_range, runtime: float):
    """``in_range`` -> one (t_start, t_end) window, defaulting to the whole film.

    Shared by every windowed tool so the error is one error. More than one range
    is an instructive refusal, not a silent first-range pick: an agent that
    passed two windows and got one searched would conclude "not in that scene"
    from a window it never asked about (TOOL_ISSUES #11).
    """
    if not in_range:
        return 0.0, runtime if runtime > 0 else float("inf")
    if len(in_range) > 1:
        raise ValueError(
            f"in_range holds {len(in_range)} ranges but a call searches one "
            "window — call once per range")
    r = in_range[0]
    return float(r.t_start), float(r.t_end)


class Span(BaseModel):
    """The interval an observation actually covers.

    Distinct from a query's ``in_range``, which is a restriction the agent asks
    for: ``span`` is what the tool *answered about*, and it can be narrower (the
    film is shorter than the window) or wider (the evidence straddles the edge).
    Credit assignment attributes a turn by intersecting this with the question's
    evidence timestamps, so an observation without one is invisible to it.
    """
    t_start: float
    t_end: float


@dataclass(frozen=True)
class ToolSpec:
    """The complete, realization-independent definition of one tool."""

    name: str
    #: agent-facing description: when to use it, arg limits, observation shape.
    description: str
    args_model: Type[BaseModel]
    obs_model: Type[BaseModel]
    #: evidence classes any realization of this tool may read.
    evidence: frozenset
    #: why this spec is permitted an evidence class above ``seen``. Required
    #: whenever ``Evidence.read`` is declared; empty otherwise.
    waiver: str = ""
    #: obs list field -> max length. Trimming sets ``truncated``.
    list_caps: Dict[str, int] = field(default_factory=dict)
    #: obs text field -> max chars.
    text_caps: Dict[str, int] = field(default_factory=dict)
    #: hard ceiling on this tool's serialized observation. Per-tool rather than
    #: global: ``transcribe`` is the evidence workhorse and a budget sized for
    #: ``identify_speaker`` cut 65% of its calls.
    max_obs_bytes: int = 2048
    #: extra semantic validation beyond the pydantic model. Raises ValueError with
    #: a message that teaches the fix, never one that only names the violation.
    validate: Optional[Callable[[BaseModel], None]] = None

    def __post_init__(self) -> None:
        if Evidence.read in self.evidence and not self.waiver:
            raise ValueError(
                f"{self.name}: a spec that reads `read`-class evidence must carry a "
                f"waiver saying who decided and why (GOLD_TOOLS.md §2)")

    def reads(self, cls: Evidence) -> bool:
        return cls in self.evidence
