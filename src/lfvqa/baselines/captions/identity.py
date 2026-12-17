"""What the captioner is told about *who* is on screen.

The captions-only baseline scored a floor — of 315 answers, not one asserted a
single rubric positive — for one reason: the captions are accurate and
**anonymous**. "A woman in a white tank top and green robe is seen yelling" is a
correct description of a shot, and it cannot answer a question about what
*Camilla* believes.

That anonymity is deliberate. ``caption.SYSTEM_PROMPT`` says "refer to people by
appearance, not by guessed character names", because a captioner that guesses
identities produces confident wrong attributions, and in a benchmark about who
knew what, a fabricated attribution is worse than a gap. The fix is therefore
not to lift the guard — it is to *supply* identity from something grounded, so
the model has facts instead of a licence to guess.

The tiers, weakest to strongest:

``none``
    The ANONYMOUS floor: the prompt forbids naming, so a caption describes people by
    appearance only. Answers "what does a description with no identity in it get
    you" — a useful floor, and not a baseline anyone else would build.
``free``
    **Caption the film the way anyone would if they just pointed a VLM at it.** No
    roster, no identification pass, no anti-naming clause: the model names whoever
    it recognises from its own pretraining. This is the honest reference point for
    the whole ladder — an identity apparatus that beats a gagged captioner has shown
    very little, and these are well-known films whose casts a strong VLM has
    plausibly seen. Leaving this tier out measured every rung above it against a
    floor the experiment had itself depressed.
``roster``
    The film's cast list. The model may use a name only when the person is
    unambiguously identifiable; otherwise it still describes by appearance. This
    is the only tier a *video-only* agent could also have — a cast list is
    public, the rest is not.
``faces``
    **No VLM recognises anything.** Every face in the film is detected and
    embedded, grouped into tracks within each shot, pooled into one cluster per
    recurring person across the whole film, and each CLUSTER — not each segment —
    is matched against the cast headshots. Pooling is the whole idea: one
    detection in a dim room is a coin flip, and hundreds pooled are not; one
    decision per character means a character is either found or not, rather than
    flickering on and off across the film. Video-only, so a fair arm. Built by
    ``lfvqa identity``; see :mod:`lfvqa.identity`.

    This tier replaced four others. ``identify`` showed a VLM the whole clip and
    asked who was in it; ``identifyf`` showed it a cropped face; ``identify2``
    re-ran ``identify`` against stills harvested from the film; ``cluster`` was
    an earlier, weaker version of ``faces`` that read pre-extracted JPEG stills
    with OpenCV's SFace. The first three measured 0.46-0.52 precision and, on
    challengers, collapsed onto the lead (Tashi 397 windows, Art 91, Patrick 36,
    in a film about three people); the fourth was the only one the agent
    environment ever consumed, and it produced an all-anonymous table on six of
    ten films because the stills it needed had never been extracted. Their
    artifacts remain in ``data/identity/`` because graded baseline arms were run
    against them, but nothing generates more of them.

``drawn``
    **The same recognition, delivered in the picture instead of in the prompt.**
    ``faces`` hands the captioner a list of names and leaves it to work out which
    body each belongs to; this tier draws the name next to the face, so the
    binding is read rather than inferred. Everything upstream is shared — the
    same buffalo_l engine, the same reference bank, the same threshold and margin
    — which is what makes the pair a clean ablation: they differ in *where the
    name is*, and in nothing else.

    Built by ``lfvqa annotate``; see :mod:`lfvqa.baselines.annotated`. Video-only, so
    a fair arm. Costs a decode and a detection pass per film on top of ``faces``,
    and needs its own clips on scratch.

``coref``
    **The same annotated clip, but the captioner is asked to finish the job.**
    ``drawn`` tells the model to describe an unlabelled person by appearance;
    this tier tells it to work out who they are from the segment itself — who a
    labelled person is speaking to and what they call them, the same coat across
    a cut, who is obviously still in the room after the camera moves.

    It exists because the annotation is systematically incomplete in a way a
    viewer is not fooled by. A face turned away, in profile, or across the room
    fails detection, so a two-shot routinely arrives with one name on it and one
    ``Unknown``; on american-fiction 1,775 of 3,764 tracks were unnamed. Every
    one of those is a person a human viewer has no trouble placing.

    Kept apart from ``drawn`` rather than folded into it, because the risk runs
    the other way too: this is the one rung that licenses the captioner to
    *infer* an identity, which is the guessing the rest of the ladder is built to
    avoid. Separate tiers mean the ledger shows whether the inference paid.

``dialogue``
    The subtitle lines spoken during the window, unattributed. Tests how much of
    the gap is missing dialogue rather than missing identity.
``speakers``
    The same lines **with the speaker resolved by the subtitle-to-screenplay
    alignment**. This is the direct test of the coreference hypothesis, and it
    is an upper bound rather than a fair arm: it reads the screenplay, which a
    model watching the film does not have.

Keeping ``dialogue`` and ``speakers`` separate is the whole point. If naming the
speaker is what matters, they diverge; if the dialogue alone carries it, they do
not, and the coreference story is wrong.

Coverage is bounded and worth stating before any run, because it caps what the
strongest tier can possibly recover (measured 2026-07-29):

======================  ===============  =========================
film                    cues w/ speaker  10s windows with a name
======================  ===============  =========================
poker-face              977/1177 (83%)   300/403 (74%)
challengers             927/1520 (61%)   372/790 (47%)
blink-twice             524/1709 (31%)   267/616 (43%)
======================  ===============  =========================
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from lfvqa import paths
from lfvqa.common.logging import get_logger

log = get_logger(__name__)

#: The tiers, in increasing order of what they reveal.
#: ``roster``, ``faces`` and ``drawn`` are the only ones above ``none`` that a
#: video-only model could also run: they ask the film, not the screenplay.
TIERS = ("none", "free", "roster", "faces", "drawn", "coref", "dialogue", "speakers")

#: Tiers that were run, measured and retired. Kept as a name list so a stale
#: `--identity identify` on a command line or in a queued job fails with an
#: explanation instead of an argparse choice error that says only "invalid".
RETIRED_TIERS = {
    "identify": "a VLM shown the whole clip; ~0.46-0.52 precision",
    "identifyf": "a VLM shown a cropped face; better precision, worse recall",
    "identify2": "identify, re-run against stills harvested from the film",
    "cluster": "SFace embeddings over pre-extracted stills; `faces` supersedes it",
}

#: Tiers whose identity comes from a separate recognition pass over the video,
#: carried in the USER message. A system-level cast list would re-open the
#: guessing licence the separate pass exists to close, so these get none.
#:
#: ``caption`` gates BOTH the prompt construction and the per-segment name lookup
#: on this tuple, so a tier listed in TIERS but missing here loads its identities,
#: logs how many it found, and then never uses one. That is precisely what
#: happened on the face path's first run — 78-86% of windows carried a name in the
#: identity file, 1-2% of the captions mentioned anyone, which is the ANONYMOUS
#: tier's leak rate, and the arm would have entered the table as evidence that
#: face clustering does not help.
IDENTIFY_TIERS = ("faces", "drawn", "coref")

#: Tiers whose clip is not the segment's plain clip. ``drawn`` is shown the same
#: ten seconds with every recognised face boxed and named in the picture, so the
#: media path AND the system prompt both have to change — a captioner told to
#: report "any text on screen" and shown burned-in labels dutifully reports the
#: labels as text in the film, which is a caption about the annotation rather
#: than about the scene.
ANNOTATED_TIERS = ("drawn", "coref")

#: Cast names listed to the model in the ``roster`` tier. A full 43-name cast is
#: mostly walk-ons, and a long list invites the model to reach for a name it has
#: no evidence for — the failure this whole module exists to avoid.
#: Version of the ``drawn`` USER text, in the cache key for the annotated tiers
#: ONLY. The names digest is already keyed, so changing what the prompt SAYS
#: about those same names does not move the key on its own — the 10 films that
#: already hold `drawn` captions would have replayed the old count-only prompt's
#: answers under the new one. Bumping PROMPT_VERSION would have been the blunt
#: fix and would have voided all 110 caption files in the corpus.
#: v1 = count only; v2 = count + the names (user decision 2026-09-08).
DRAWN_PROMPT_VERSION = "v2-names"

MAX_ROSTER = 20

#: Dialogue lines shown per window. A 10s window rarely holds more.
MAX_LINES = 12


@dataclass(frozen=True)
class Window:
    """The identity context for one segment."""
    lines: Tuple[Tuple[str, str], ...]   # (speaker or "", text)
    scene: Optional[str]                 # scene heading, when the window lands in one

    @property
    def named(self) -> bool:
        return any(sp for sp, _ in self.lines)


def index_dir(film: str) -> Path:
    return paths.INDEX_DIR / film


@lru_cache(maxsize=8)
def _load(film: str) -> Tuple[tuple, tuple]:
    """(cues, scenes) from the alignment index, or empty when it was never built."""
    d = index_dir(film)
    try:
        cues = json.loads((d / "cues.json").read_text(encoding="utf-8"))
        scenes = json.loads((d / "scenes.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("%s: no usable alignment index at %s (%s) — identity tiers "
                    "above 'none' will have nothing to say", film, d, exc)
        return (), ()
    return tuple(cues), tuple(scenes)


@dataclass(frozen=True)
class CastMember:
    character: str
    actor: str
    image: Optional[str] = None       # TMDB headshot URL


@lru_cache(maxsize=8)
def cast(film: str) -> Tuple[CastMember, ...]:
    """The TMDB/OMDb cast bank: character, the actor playing them, and a headshot.

    Preferred over the screenplay-derived speaker list for two reasons that
    matter to a model looking at a frame:

    * **It carries the actor.** A VLM has seen far more photographs of Zendaya
      than pages of this screenplay, so "Tashi Donaldson, played by Zendaya" is a
      recognisable person where "TASHI DONALDSON" is only a string.
    * **It carries a face.** ``image`` is a TMDB headshot, which turns
      identification from a memorisation probe — does the model happen to know
      this film — into visual matching against a reference it is handed. That was
      the missing piece in the earlier tool design.

    Ordered as TMDB orders it: billing order, so the leads come first and
    truncation drops walk-ons rather than the protagonist.
    """
    src = paths.character_bank(film)
    try:
        rows = json.loads(src.read_text(encoding="utf-8")).get("characters") or []
    except (OSError, json.JSONDecodeError, AttributeError):
        return ()
    out = []
    for r in rows:
        name = (r.get("character") or "").strip()
        if not name or "uncredited" in name.lower():
            continue
        out.append(CastMember(name, (r.get("actor") or "").strip(), r.get("image")))
    return tuple(out)


@lru_cache(maxsize=8)
def roster(film: str) -> Tuple[str, ...]:
    """Character names to constrain identification to.

    The TMDB cast bank first, in billing order. Falling back to the screenplay
    speakers only when that is missing keeps a film without a fetched bank
    working, but the names differ in shape — TMDB writes "Tashi Donaldson",
    the screenplay writes "TASHI DONALDSON" — and only the bank carries a face.
    """
    bank = cast(film)
    if bank:
        return tuple(c.character for c in bank)[:MAX_ROSTER]

    cues, _ = _load(film)
    counts: Dict[str, int] = {}
    for c in cues:
        sp = (c.get("speaker") or "").strip()
        if sp:
            counts[sp] = counts.get(sp, 0) + 1
    if counts:
        return tuple(sorted(counts, key=counts.get, reverse=True))[:MAX_ROSTER]

    for p in sorted(paths.SCRIPTS_DIR.glob(f"{film}/*/characters_described.json")):
        try:
            return tuple(json.loads(p.read_text(encoding="utf-8")))[:MAX_ROSTER]
        except (OSError, json.JSONDecodeError):
            continue
    return ()


def window(film: str, t_start: float, t_end: float) -> Window:
    """Dialogue and scene for one segment's time span.

    A cue counts when it *overlaps* the window, not when it starts inside it: a
    line beginning at 09.8s is spoken across the boundary, and dropping it would
    silently strip dialogue from one window in ten.
    """
    cues, scenes = _load(film)
    lines = []
    for c in cues:
        ct, ce = float(c.get("t", 0.0)), float(c.get("t_end", c.get("t", 0.0)))
        if ce >= t_start and ct < t_end:
            text = (c.get("text") or "").strip()
            if text:
                lines.append(((c.get("speaker") or "").strip(), text))
        if ct >= t_end:
            break
    heading = None
    for s in scenes:
        if float(s.get("t_start", 0.0)) <= t_start < float(s.get("t_end", 0.0)):
            heading = s.get("heading")
            break
    return Window(tuple(lines[:MAX_LINES]), heading)


#: Reference headshots sent with the clip. Capped because the server is started
#: with `--limit-mm-per-prompt image=8`, and because the leads are who the
#: questions are about — billing order puts them first.
MAX_FACES = 6


def faces_dir() -> Path:
    """Where the retired VLM identity tiers cached their TMDB headshots.

    The live face spine reads ``paths.ROSTERS_DIR`` instead; this only still
    exists for ``tools/identity_vs_speakers.py``. Kept under ``data/_archive`` so
    a re-run cannot scatter a new top-level directory across scratch."""
    return paths.DATA_ROOT / "_archive" / "vlm-tier-headshots"


def reference_faces(film: str, limit: int = MAX_FACES):
    """[(character, actor, jpeg_path)] for the top-billed cast, downloaded once.

    This is what turns identification from "does the model happen to know this
    film" into "does this face match one of these faces". Without it the roster
    is a list of strings and the model is guessing from memory; with it there is
    something on screen to compare against.
    """
    import urllib.request

    out = []
    d = faces_dir() / film
    d.mkdir(parents=True, exist_ok=True)
    for c in cast(film):
        if len(out) >= limit:
            break
        if not c.image:
            continue
        dest = d / f"{c.character.replace('/', '_')}.jpg"
        if not dest.exists():
            try:
                urllib.request.urlretrieve(c.image, dest)
            except Exception as exc:
                log.warning("%s: could not fetch a headshot for %s (%s)",
                            film, c.character, exc)
                continue
        out.append((c.character, c.actor, dest))
    return out


#: Asked of the clip in the identification pass. Deliberately narrow: it wants a
#: list, offers an explicit way out, and never asks for description — the reply is
#: parsed, not read.
IDENTIFY_SYSTEM = (
    "You identify which known characters appear in a short film clip. "
    "Answer with names from the supplied cast list, one per line, and nothing "
    "else — no description, no explanation. Include a name only if you can see "
    "that person in this clip. If you recognise nobody on the list, answer NONE."
)


def identify_prompt(film: str) -> Optional[str]:
    """The user text for the identification pass, or None when there is no roster.

    Names the ACTOR beside each character wherever the bank has one. That single
    addition is what lets a model that has never seen this film contribute
    anything: it has seen the actor.
    """
    bank = cast(film)
    if bank:
        lines = [f"- {c.character}" + (f" (played by {c.actor})" if c.actor else "")
                 for c in bank[:MAX_ROSTER]]
    else:
        names = roster(film)
        if not names:
            return None
        lines = [f"- {n}" for n in names]
    return ("Which of these characters appear in this clip?\n"
            + "\n".join(lines)
            + "\n\nList the character names you can see, one per line, or NONE.")


def present_suffix(names: List[str]) -> str:
    """User-prompt text for the caption pass, given what the first pass found."""
    if not names:
        # An empty result is information: it stops the model reaching for a name
        # it saw in the previous window, which is how identity bleeds across cuts.
        return ("\n\nNone of the film's named characters could be identified in "
                "this segment. Describe the people by appearance.")
    return ("\n\nThese named characters were identified in this segment: "
            + ", ".join(names)
            + ". Use those names for the people you can see, and describe anyone "
              "else by appearance.")


def coref_suffix(names: List[str]) -> str:
    """User-prompt text for the ``coref`` tier.

    Says how many people were labelled and, crucially, that the rest are the
    work — an empty annotation here is not an empty segment, it is a segment
    where every identification has to come from context.
    """
    if not names:
        return ("\n\nNo face in this segment could be labelled automatically, so "
                "every person in it is unidentified. Work out who you can from "
                "what is said and shown; describe the rest by appearance.")
    n = len(names)
    return (f"\n\n{n} face{'s were' if n > 1 else ' was'} labelled automatically "
            "in this segment. Anyone else on screen is unlabelled or marked "
            "'Unknown' — those are the ones to identify from what the segment "
            "itself shows you.")


def drawn_suffix(names: List[str]) -> str:
    """User-prompt text for the ``drawn`` tier, given what was drawn on the clip.

    Lists the names AND says they are labelled in the picture (user decision
    2026-09-08). Until then this deliberately withheld the list, on the argument
    that the names being *only* in the pixels is the whole claim the tier tests:
    a list in the prompt restores the unbound "here are some names, work out who
    is who" problem, and lets a caption name a character the annotation never
    drew. That argument still holds and is the cost of this change — ``drawn`` is
    now ``faces`` plus boxes, so the pair no longer isolates *where the name is*.
    What it buys is a tier that cannot lose a name to an unreadable label.

    Carries the count and the zero case either way. An empty annotation is
    information: left unsaid, a model that saw names in the previous window
    reaches for them in a window that has none, which is how identity bleeds
    across a cut.
    """
    if not names:
        return ("\n\nNo character in this segment could be identified, so no "
                "names are labelled on it. Describe the people by appearance.")
    n = len(names)
    return (f"\n\n{n} character{'s are' if n > 1 else ' is'} labelled by name in "
            "this segment: " + ", ".join(names)
            + ". Use the label beside a person as that person's name; describe "
              "anyone unlabelled, or labelled 'Unknown', by appearance.")


def system_suffix(film: str, tier: str) -> str:
    """Extra system-prompt text for the tier, appended to the base prompt."""
    if tier in ("none", "free") or tier in IDENTIFY_TIERS:
        # The identify tiers carry their identity in the USER message, from the
        # recognition pass — a system-level cast list would re-open the guessing
        # licence the two-pass split exists to close.
        return ""
    names = roster(film)
    if not names:
        return ""
    listing = ", ".join(names)
    if tier == "roster":
        # No per-window evidence in this tier, so the licence has to be narrow:
        # the model is being asked to recognise, and recognition it cannot
        # justify is exactly the fabrication the base prompt forbids.
        return (f"\n\nThe cast of this film includes: {listing}. "
                "Use one of these names ONLY when the person is unambiguously "
                "identifiable from what you are shown. If you are not certain, "
                "describe them by appearance as usual. Never invent a name that "
                "is not on this list.")
    return (f"\n\nThe cast of this film includes: {listing}. "
            "Some lines below are labelled with who speaks them; when a line is "
            "labelled, you may use that name for the person you see speaking it. "
            "Do not attribute an unlabelled line to a named person, and never "
            "invent a name that is not on this list.")


def user_suffix(film: str, tier: str, t_start: float, t_end: float) -> str:
    """Extra user-prompt text for this particular window."""
    if tier in ("none", "free", "roster") or tier in IDENTIFY_TIERS:
        return ""
    w = window(film, t_start, t_end)
    if not w.lines:
        # Say so explicitly. Left unsaid, a model that saw dialogue in the
        # previous window tends to carry those speakers forward into a silent one.
        return "\n\nNo dialogue is spoken during this segment."
    if tier == "dialogue":
        body = "\n".join(f"- {text}" for _, text in w.lines)
        head = "The dialogue spoken during this segment is:"
    else:
        body = "\n".join(f"- {sp + ': ' if sp else ''}{text}" for sp, text in w.lines)
        head = ("The dialogue spoken during this segment is, with the speaker "
                "named where the screenplay alignment resolved one:")
    scene = f"\nThis segment falls in: {w.scene}" if w.scene else ""
    return (f"\n\n{head}\n{body}{scene}\n\nDescribe what happens on screen AND "
            "summarise this conversation: who says what to whom, and what it is "
            "about. The dialogue is evidence, not background — a description that "
            "omits what was said is incomplete.")


def coverage(film: str, segments) -> dict:
    """How many segments the identity tiers can actually say anything about.

    Reported before a run because it caps what the tier can recover: on a film
    where 43% of windows carry a resolved speaker, no prompt makes the other 57%
    less anonymous.
    """
    total = len(segments)
    with_lines = with_names = 0
    for s in segments:
        w = window(film, s.t_start, s.t_end)
        if w.lines:
            with_lines += 1
            if w.named:
                with_names += 1
    return {"segments": total, "with_dialogue": with_lines, "with_speaker": with_names,
            "pct_dialogue": round(100 * with_lines / total) if total else 0,
            "pct_speaker": round(100 * with_names / total) if total else 0}
