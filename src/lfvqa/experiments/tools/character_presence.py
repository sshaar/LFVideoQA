"""``character_presence`` — who is on screen, or when someone is.

    character_presence(name="Annie")             -> {ranges:[{t_start,t_end}]}
    character_presence(t_start=.., t_end=..)     -> {faces:[{name_or_anon_id,...}]}

One tool, one contract, three realizations, in one file (see :mod:`.spec`).

**What it is.** The presence index queried by *exactly one* key: a name (person
-> times: "when is X on screen?") or a window <= :data:`MAX_WINDOW_S` seconds
(time -> people: "who is on screen here?"). With ``identify_speaker`` removed,
the time-keyed form is also the attribution evidence: faces ranked by size — a
film frames the person talking closer than the people listening — and an empty
result means nobody is on screen, so a line heard there is off-screen or
voice-over and must not be force-attributed.

Names are the source's own (2026-08-31 decision: the old as-of-t gate — anon
until the film speaks a name aloud — is dropped everywhere, so every tier names
the same universe it knows; the anon-until-named realism program can return as
an ablation). An unresolvable name is an instructive **error** naming known
characters, never an empty result: "never on screen" is a fact about the film,
"no such name" is a fact about the call.

**Realizations (2026-08-31 granularity redesign).**

``from_scenes`` (gold) — scene rosters from the screenplay: name -> merged spans
of scenes listing the character; window -> members weighted by scene overlap.
Scene membership over-reports frame presence (the camera shows a subset), and
``face_size`` is honestly 0.0 = unknown — both documented approximations
(``GOLD_TOOLS.md`` §4.3); the per-line-timing mitigation needs data the parse
does not carry.

``from_table`` (regular AND fast, user decision 2026-09-10) — the face-spine
appearances table: exact merged ranges, measured ``frac_visible``, real
``face_size``. Regular served ``from_video`` for the time-keyed form until
2026-09-10 — the tool VLM over the clip with the cast list in the prompt, a
flat ``frac_visible`` and no size — which guessed over names and read as broken
next to the table; it is kept as a function, served nowhere.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field, model_validator

from lfvqa.experiments.tools.spec import Evidence, Range, ToolSpec, resolve_window

#: Time-keyed window ceiling. Presence over a longer stretch is a name-keyed
#: question wearing the wrong key.
MAX_WINDOW_S = 120.0

#: Ranges a name query returns; excess is coarsened (closest gaps merged), never
#: truncated — truncating would report a lead as leaving the film early.
MAX_RANGES = 20

#: Faces a window query returns; past a handful the tail is set dressing.
MAX_FACES = 20

#: Regular-tier sampling: presence needs coverage, not motion — 64 frames over
#: a <=120s window is one every ~2s.
MAX_FRAMES = 64
MAX_FPS = 2.0


# --- contract ----------------------------------------------------------------

class CharacterPresenceArgs(BaseModel):
    """Query the presence index by *exactly one* key: ``name`` (person -> times)
    or ``(t_start, t_end)`` (time -> people)."""
    name: Optional[str] = None
    t_start: Optional[float] = None
    t_end: Optional[float] = None
    in_range: Optional[List[Range]] = None

    @model_validator(mode="after")
    def _exactly_one_key(self) -> "CharacterPresenceArgs":
        has_name = self.name is not None
        has_time = self.t_start is not None or self.t_end is not None
        if has_name == has_time:
            raise ValueError(
                "character_presence needs exactly one key: a name (person->times) "
                "XOR a (t_start, t_end) window (time->people)")
        if has_time and (self.t_start is None or self.t_end is None):
            raise ValueError("time-keyed character_presence needs both t_start and t_end")
        if has_time and self.t_end < self.t_start:
            raise ValueError("t_end must be >= t_start")
        return self


class Face(BaseModel):
    name_or_anon_id: str
    frac_visible: float
    #: The largest this person's face got in the window, as a fraction of frame
    #: height. 0.0 means "unknown" (gold and regular have no size evidence),
    #: never "tiny".
    face_size: float = 0.0


class CharacterPresenceObs(BaseModel):
    """Polymorphic by query key: ``ranges`` for a name query, ``faces`` for a
    time-window query. Exactly one is populated."""
    ranges: Optional[List[Range]] = None
    faces: Optional[List[Face]] = None


def _validate(args: BaseModel) -> None:
    if getattr(args, "t_start", None) is None or getattr(args, "t_end", None) is None:
        return
    span = args.t_end - args.t_start
    if span > MAX_WINDOW_S:
        raise ValueError(
            f"time-keyed character_presence window must be <= {MAX_WINDOW_S:.0f}s "
            f"(got {span:.0f}s); narrow the window — or ask by name to get a "
            f"character's ranges across the film")


DESCRIPTION = (
    "Query on-screen presence by EXACTLY ONE key. A name returns the time "
    "ranges where that character appears across the film. A (t_start, t_end) "
    f"window <= {MAX_WINDOW_S:.0f}s returns who is on screen there as "
    "(name_or_anon_id, frac_visible, face_size), largest face first — the "
    "biggest face is your best evidence for who is speaking, and an EMPTY "
    "result means nobody is on screen (off-screen line / voice-over): do not "
    "force an attribution. An unknown name is an error that lists known "
    "characters."
)

SPEC = ToolSpec(
    name="character_presence",
    description=DESCRIPTION,
    args_model=CharacterPresenceArgs,
    obs_model=CharacterPresenceObs,
    evidence=frozenset({Evidence.seen, Evidence.read}),
    waiver=(
        "The gold realization reads scene rosters — screenplay membership, "
        "which is read-class: the script lists everyone in the scene while the "
        "camera shows a subset, so gold systematically over-reports presence. "
        "Admitted 2026-08-31 as the definition of the gold tool; the per-line "
        "mitigation GOLD_TOOLS §4.3 sketched needs timing the parse lacks."
    ),
    list_caps={"ranges": MAX_RANGES, "faces": MAX_FACES},
    validate=_validate,
)


# --- shared plumbing ---------------------------------------------------------

_NAME_NOISE = re.compile(r"\([^)]*\)|[\"'`’]|\bjr\.?\b|\bsr\.?\b|[^\w\s]", re.I)


def _name_tokens(name: str) -> frozenset:
    return frozenset(_NAME_NOISE.sub(" ", str(name or "")).lower().split())


def resolve_name(query: str, known: Sequence[str]) -> Optional[str]:
    """The name the agent typed -> the known name it means, or None.

    Exact token-set match wins; otherwise containment either way ("Smoke" ->
    "SMOKE STACK", "Thelonious 'Monk' Ellison" reachable as "Monk") resolves
    only when unambiguous — returning either of two matches would attribute one
    person's screen time to another.
    """
    hits = name_candidates(query, known)
    return hits[0] if len(hits) == 1 else None


def name_candidates(query: str, known: Sequence[str]) -> List[str]:
    """Every known name the query could mean: the exact token-set match alone
    when there is one, else all containment matches either way."""
    tokens = _name_tokens(query)
    if not tokens:
        return []
    by_tokens = [(k, _name_tokens(k)) for k in known]
    exact = [k for k, t in by_tokens if t == tokens]
    if exact:
        return exact[:1]
    return [k for k, t in by_tokens if t and (tokens <= t or t <= tokens)]


def unknown_name_error(query: str, known: Sequence[str]) -> ValueError:
    """A bad *call*, not evidence of absence — see the module docstring.

    Says which of two things went wrong. Until 2026-09-10 an AMBIGUOUS name
    ("Mary" with both "Mary Lamb" and "Mary's Sister Peggy" in the roster) drew
    the same "nobody named 'Mary' is known here" as a name that matched nothing,
    with Mary Lamb sitting in the very list the message printed — the agent
    could only conclude the tool was broken. An ambiguous name now names its
    candidates and asks for the full one.
    """
    hits = name_candidates(query, known)
    if len(hits) > 1:
        return ValueError(
            f"{query!r} is ambiguous here — it could be "
            + " or ".join(repr(h) for h in hits[:4])
            + "; call again with the full name.")
    sample = ", ".join(list(known)[:8])
    return ValueError(
        f"nobody named {query!r} is known here"
        + (f"; known characters include: {sample}" if sample
           else " (no character has been identified in this film)"))


def coarsen(ranges: List[Tuple[float, float]], limit: int = MAX_RANGES
            ) -> List[Tuple[float, float]]:
    """Merge the closest-together ranges until at most ``limit`` remain.

    Keeps coverage (first appearance to last) exact and loses only resolution
    in the busiest stretch; truncating instead would claim the character is
    absent after their twentieth appearance.
    """
    ranges = [tuple(r) for r in ranges]
    while len(ranges) > limit:
        gaps = [(ranges[i + 1][0] - ranges[i][1], i) for i in range(len(ranges) - 1)]
        _gap, i = min(gaps)
        ranges[i:i + 2] = [(ranges[i][0], ranges[i + 1][1])]
    return ranges


def _ranges_obs(ranges: List[Tuple[float, float]]) -> Dict[str, Any]:
    return CharacterPresenceObs(ranges=[
        Range(t_start=round(a, 2), t_end=round(b, 2))
        for a, b in coarsen(ranges)
    ]).model_dump(exclude_none=True)


def _faces_obs(rows: List[Tuple[str, float, float]]) -> Dict[str, Any]:
    return CharacterPresenceObs(faces=[
        Face(name_or_anon_id=n, frac_visible=round(f, 3), face_size=round(h, 3))
        for n, f, h in rows[:MAX_FACES]
    ]).model_dump(exclude_none=True)


# --- realizations ------------------------------------------------------------

def from_scenes(scenes: Sequence[dict], scenes_in: Callable, runtime: float,
                args: CharacterPresenceArgs) -> Dict[str, Any]:
    """Gold: scene rosters. Name -> merged spans of scenes listing the name;
    window -> members weighted by how much of the window their scene covers."""
    if args.name is not None:
        t0, t1 = resolve_window(args.in_range, runtime)
        known: List[str] = []
        for sc in scenes:
            for who in sc.get("characters", []) or []:
                if who not in known:
                    known.append(who)
        canonical = resolve_name(args.name, known)
        if canonical is None:
            raise unknown_name_error(args.name, known)
        ranges: List[Tuple[float, float]] = []
        for sc in scenes:
            if canonical not in (sc.get("characters", []) or []):
                continue
            lo, hi = float(sc["t_start"]), float(sc["t_end"])
            if hi <= t0 or lo >= t1:
                continue
            if ranges and lo <= ranges[-1][1] + 1e-6:
                ranges[-1] = (ranges[-1][0], hi)
            else:
                ranges.append((lo, hi))
        return _ranges_obs(ranges)

    t0, t1 = float(args.t_start), float(args.t_end)
    span = max(1e-9, t1 - t0)
    overlap: Dict[str, float] = {}
    for sc in scenes_in(t0, t1):
        covered = min(float(sc["t_end"]), t1) - max(float(sc["t_start"]), t0)
        if covered <= 0:
            continue
        for who in sc.get("characters", []) or []:
            overlap[who] = overlap.get(who, 0.0) + covered
    rows = [(who, min(1.0, covered / span), 0.0)
            for who, covered in sorted(overlap.items(), key=lambda kv: -kv[1])]
    return _faces_obs(rows)


#: Roster-constrained and refusal-tolerant: a model that answers in prose or
#: invents a name gets nothing recorded, which is the right failure.
VIDEO_SYSTEM = (
    "You check which characters are visibly on screen in a short clip from a "
    "film. Answer ONLY with names from the provided cast list, one per line, "
    "exactly as written — or NONE if none of them appear. Never guess."
)

_VIDEO_PROMPT = (
    "Cast list:\n{roster}\n\nWhich of these cast members are visibly on screen "
    "at any point in this clip? One name per line, exactly as written above, "
    "or NONE."
)


def from_video(ask: Callable[..., str], roster: Sequence[str],
               args: CharacterPresenceArgs) -> Dict[str, Any]:
    """Regular, time-keyed: the tool VLM over the clip, roster in the prompt.

    Only roster names come back (matched case-insensitively against the reply's
    lines); ``frac_visible`` is a flat 1.0 — present, duration unmeasured — and
    ``face_size`` 0.0 = unknown.
    """
    if not roster:
        raise ValueError(
            "no character bank for this film — fetch it first (lfvqa "
            "characters.fetch), or use fast/gold granularity")
    reply = ask(float(args.t_start), float(args.t_end), VIDEO_SYSTEM,
                _VIDEO_PROMPT.format(roster="\n".join(list(roster)[:60])),
                max_frames=MAX_FRAMES, max_fps=MAX_FPS)
    canonical = {r.lower(): r for r in roster}
    seen: List[str] = []
    for line in (reply or "").splitlines():
        cand = line.strip(" -*\"'.\t").lower()
        if not cand or cand in ("none", "n/a", "unknown"):
            continue
        match = canonical.get(cand)
        if match and match not in seen:
            seen.append(match)
    return _faces_obs([(name, 1.0, 0.0) for name in seen])


def from_table(per, args: CharacterPresenceArgs) -> Dict[str, Any]:
    """Fast: the face-spine appearances table (measured fractions, real sizes).

    ``per`` is a :class:`~lfvqa.experiments.film.FilmPerception`; names resolve
    against the closed set the identity table actually put on screen.
    """
    if args.name is not None:
        t0, t1 = resolve_window(args.in_range, per.runtime)
        known = per.bound_names()
        canonical = resolve_name(args.name, known)
        if canonical is None:
            raise unknown_name_error(args.name, known)
        return _ranges_obs(per.ranges_for(canonical, t0, t1))
    return _faces_obs(list(per.faces_at(float(args.t_start), float(args.t_end))))
