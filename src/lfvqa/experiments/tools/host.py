"""One in-process host answering every tool at its configured granularity.

This replaces the four backend families (simulated / tier0 / tier1 / index) and
the HTTP serving layer around them. A tool call is answered by a *realization* —
a pure function in the tool's own module — and which realization runs is decided
by the host's :data:`~lfvqa.experiments.tools.spec.GranularityMap`, set per tool at
construction:

    gold     the time-stamped screenplay (alignment index). The S4 teacher's map.
    regular  a live VLM over a freshly cut clip of the film.
    fast     artifacts precomputed once per film on the uniform 10s grid.

The host owns the sources and nothing else: per-film screenplay indices
(:mod:`lfvqa.dataset.align.store`), per-film perception artifacts
(:mod:`lfvqa.experiments.film`), and one :class:`~lfvqa.experiments.video.VideoReader`
for the regular tier. Everything is loaded lazily per film, so an all-gold S4 run
over 121 films never opens a caption file and an all-regular arm never opens a
screenplay.

A (tool, granularity) pair with no realization yet raises
:class:`PendingReimplementation` at *build* time (the registry skips it), so a
partially migrated inventory advertises only tools that actually answer.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from pydantic import BaseModel

from lfvqa.common.logging import get_logger
from lfvqa.experiments.film import IndexSpec, load_film_cached
from lfvqa.experiments.schemas import ToolName
from lfvqa.experiments.tools import (browse_timeline, character_presence,
                                   find_clips, subtitle_search, transcribe, vqa)
from lfvqa.experiments.tools.spec import Granularity, GranularityMap
from lfvqa.experiments.video import VideoReader

log = get_logger("lfvqa.experiments.tools.host")


class PendingReimplementation(RuntimeError):
    """This (tool, granularity) has not been reimplemented yet.

    The 2026-08-31 redesign lands one tool at a time, each approved before it is
    recoded. Until a tool's realizations exist it is absent from the agent's
    inventory rather than served by the code the redesign scratched.
    """


class Realization:
    """One way of answering one tool: the function plus its provenance identity."""

    def __init__(self, fn: Callable[["ToolHost", str, BaseModel], Dict[str, Any]],
                 source: str, version: str = "1",
                 model_of: Optional[Callable[["ToolHost", str], str]] = None,
                 source_version_of: Optional[Callable[["ToolHost", str], str]] = None,
                 ) -> None:
        self.fn = fn
        self.source = source
        #: bumped whenever the observation SHAPE this realization produces
        #: changes — the cache key is blind to code edits otherwise, and a
        #: reshaped observation would replay the old shape forever.
        self.version = version
        #: the model in the loop, when one is (named in ObsMeta + the cache key).
        self.model_of = model_of
        #: per-film version of the source this realization reads; defaults to
        #: the granularity's canonical source (script index / perception).
        self.source_version_of = source_version_of


class ToolHost:
    """Sources + dispatch. Stateless across rollouts; share one per sweep."""

    def __init__(self, gran: GranularityMap, spec: Optional[IndexSpec] = None,
                 tool_model: str = "", tool_base_url: Optional[str] = None,
                 index_root=None) -> None:
        self.gran = {str(k): Granularity(v) for k, v in gran.items()}
        self.spec = spec or IndexSpec()
        self.index_root = index_root
        self.reader = VideoReader(model=tool_model, base_url=tool_base_url)
        self._gold: Dict[str, Any] = {}
        self._fast: Dict[str, Any] = {}
        self._runtimes: Dict[str, float] = {}
        self._scene_bm25: Dict[str, Any] = {}
        self._direction_bm25 = {}
        self._caption_bm25: Dict[str, Any] = {}
        self._clip_index: Dict[str, Any] = {}
        self._query_encoder = None
        self._lazy_lock = threading.Lock()
        self._cue_bm25: Dict[str, Any] = {}
        self._cue_grid: Dict[str, Any] = {}
        self._script_dialogue: Dict[str, Any] = {}
        self._screenplay: Dict[str, Any] = {}
        self._scene_events: Dict[str, Any] = {}
        self._rosters: Dict[str, Any] = {}

    # -- sources -------------------------------------------------------------- #

    def script(self, film_id: str):
        """The film's screenplay↔subtitle alignment index (gold sources)."""
        if film_id not in self._gold:
            from lfvqa.dataset.align.store import IndexMissing, load_index
            from lfvqa.paths import INDEX_DIR

            try:
                self._gold[film_id] = load_index(
                    film_id, self.index_root or INDEX_DIR)
            except IndexMissing as exc:
                raise ValueError(str(exc)) from None
        return self._gold[film_id]

    def perception(self, film_id: str):
        """The film's precomputed fast-tier artifacts (captions, faces, cues)."""
        if film_id not in self._fast:
            self._fast[film_id] = load_film_cached(film_id, self.spec,
                                                   self.index_root)
        return self._fast[film_id]

    def runtime(self, film_id: str) -> float:
        """Film length in seconds, from the cheapest source that knows it."""
        if film_id in self._runtimes:
            return self._runtimes[film_id]
        runtime = 0.0
        if film_id in self._gold:
            runtime = self._gold[film_id].runtime
        if not runtime and film_id in self._fast:
            runtime = self._fast[film_id].runtime
        if not runtime:
            for load in (self.script, self.perception):
                try:
                    runtime = load(film_id).runtime
                    break
                except Exception:
                    continue
        if not runtime:
            runtime = self._probe_runtime(film_id)
        self._runtimes[film_id] = runtime
        return runtime

    @staticmethod
    def _probe_runtime(film_id: str) -> float:
        """ffprobe the video itself — the fallback for a regular-only arm on a
        film with no index built at all."""
        from lfvqa.experiments.video import probe_runtime

        return probe_runtime(film_id)

    def direction_search(self, film_id: str):
        """BM25 over the film's direction lines, each bracketed in time by the
        dialogue around it (gold find_clips, 2026-09-10). Returns ``(search,
        docs)``; built lazily under the host lock."""
        if film_id not in self._direction_bm25:
            with self._lazy_lock:
                if film_id not in self._direction_bm25:
                    from lfvqa.dataset.align.bm25 import BM25

                    ix = self.script(film_id)
                    events = self.scene_events(film_id)
                    docs = find_clips.direction_docs(
                        ix.scenes, lambda sc: events.get(sc.get("scene_number"), []),
                        ix.cues)
                    self._direction_bm25[film_id] = (BM25([d["text"] for d in docs]).search, docs)
        return self._direction_bm25[film_id]

    def scene_search(self, film_id: str):
        """BM25 over the film's scene summaries (gold retrieval), built lazily."""
        if film_id not in self._scene_bm25:
            from lfvqa.dataset.align.bm25 import BM25

            scenes = self.script(film_id).scenes
            self._scene_bm25[film_id] = BM25(
                [str(sc.get("summary") or sc.get("heading") or "") for sc in scenes])
        return self._scene_bm25[film_id].search

    def caption_search(self, film_id: str):
        """BM25 over the film's 10s-clip captions (fast retrieval), built lazily."""
        if film_id not in self._caption_bm25:
            from lfvqa.dataset.align.bm25 import BM25

            self._caption_bm25[film_id] = BM25(
                [c.text for c in self.perception(film_id).captions])
        return self._caption_bm25[film_id].search

    def clip_index(self, film_id: str):
        """The film's precomputed visual clip embeddings (regular retrieval)."""
        if film_id not in self._clip_index:
            with self._lazy_lock:
                if film_id not in self._clip_index:
                    from lfvqa.experiments.embeddings import load_clip_index

                    try:
                        self._clip_index[film_id] = load_clip_index(film_id)
                    except FileNotFoundError as exc:
                        raise ValueError(str(exc)) from None
        return self._clip_index[film_id]

    def query_encoder(self):
        # One encoder per host, built under a lock: eight rollouts first-touching
        # find_clips at once built eight and loaded the text tower eight times
        # in parallel (2026-09-10), which is how the transformers import raced.
        if self._query_encoder is None:
            with self._lazy_lock:
                if self._query_encoder is None:
                    from lfvqa.experiments.embeddings import QueryEncoder

                    self._query_encoder = QueryEncoder()
        return self._query_encoder

    def cue_search(self, film_id: str):
        """BM25 over the SRT cue index (regular dialogue search), built lazily."""
        if film_id not in self._cue_bm25:
            from lfvqa.dataset.align.bm25 import BM25

            self._cue_bm25[film_id] = BM25(
                [c["text"] for c in self.script(film_id).cues])
        return self._cue_bm25[film_id].search

    def cue_grid(self, film_id: str):
        """The SRT cues grouped onto the 10s clip grid (fast dialogue search)."""
        if film_id not in self._cue_grid:
            from lfvqa.dataset.align.bm25 import BM25
            from lfvqa.experiments.embeddings import CLIP_WINDOW_S

            texts: Dict[int, list] = {}
            for c in self.script(film_id).cues:
                texts.setdefault(int(float(c["t"]) // CLIP_WINDOW_S), []).append(
                    str(c["text"]))
            runtime = self.runtime(film_id)
            windows = [{"t_start": w * CLIP_WINDOW_S,
                        "t_end": min((w + 1) * CLIP_WINDOW_S, runtime)
                        if runtime > 0 else (w + 1) * CLIP_WINDOW_S,
                        "text": " ".join(lines)}
                       for w, lines in sorted(texts.items())]
            self._cue_grid[film_id] = (windows,
                                       BM25([w["text"] for w in windows]))
        return self._cue_grid[film_id]

    def script_dialogue(self, film_id: str):
        """The screenplay's dialogue lines, scene spans attached (gold search).

        Read from the same parse the alignment index was built from (the
        manifest's ``asset_model``), so gold dialogue and gold scene bounds come
        from one document. The script's speaker label rides along since
        2026-09-09 (the oracle arm has gold — user decision); only the gold
        realization reads it.
        """
        if film_id not in self._script_dialogue:
            from lfvqa.dataset.align.bm25 import BM25

            ix = self.script(film_id)
            raw = self.screenplay(film_id)
            spans = {sc.get("scene_number"): (float(sc["t_start"]), float(sc["t_end"]))
                     for sc in ix.scenes}
            lines = []
            for sc in raw.get("scenes", []):
                span = spans.get(sc.get("scene_number"))
                if span is None:
                    continue
                for e in sc.get("events", []):
                    if e.get("type") != "dialogue" or not str(e.get("text") or "").strip():
                        continue
                    lines.append({"text": str(e["text"]).strip(),
                                  "t_start": span[0], "t_end": span[1],
                                  "speaker": str(e.get("character") or "").strip()})
            self._script_dialogue[film_id] = (lines,
                                              BM25([ln["text"] for ln in lines]))
        return self._script_dialogue[film_id]

    def screenplay(self, film_id: str) -> Dict[str, Any]:
        """The parsed screenplay the alignment index was built from (its
        manifest's ``asset_model``), loaded once per film."""
        if film_id not in self._screenplay:
            import json as _json

            from lfvqa.dataset.align.sources import SCRIPTS_DIR, _asset

            model = str(self.script(film_id).manifest.get("asset_model") or "")
            self._screenplay[film_id] = _json.loads(
                _asset(SCRIPTS_DIR, film_id, "screenplay_resolved.json",
                       model).read_text())
        return self._screenplay[film_id]

    def scene_events(self, film_id: str) -> Dict[Any, list]:
        """scene_number -> the scene's events in script order (gold transcribe)."""
        if film_id not in self._scene_events:
            self._scene_events[film_id] = {
                sc.get("scene_number"): list(sc.get("events") or [])
                for sc in self.screenplay(film_id).get("scenes", [])}
        return self._scene_events[film_id]

    # -- dispatch ------------------------------------------------------------- #

    def granularity(self, tool: ToolName) -> Granularity:
        try:
            return self.gran[tool.value]
        except KeyError:
            raise ValueError(
                f"no granularity configured for {tool.value}; the map must cover "
                f"every enabled tool") from None

    def realization(self, tool: ToolName) -> Realization:
        gran = self.granularity(tool)
        real = _REALIZATIONS.get((tool, gran))
        if real is None:
            raise PendingReimplementation(
                f"{tool.value} has no {gran.value} realization yet — its redesign "
                f"is pending approval (see the tool-by-tool reimplementation)")
        return real

    def implemented(self, tool: ToolName) -> bool:
        return (tool, self.granularity(tool)) in _REALIZATIONS

    def handle(self, tool: ToolName, film_id: str, args: BaseModel) -> Dict[str, Any]:
        return self.realization(tool).fn(self, film_id, args)

    def provenance(self, tool: ToolName, film_id: str) -> Tuple[str, str, str, str]:
        """(granularity, source, model, version) identifying who would answer.

        ``version`` folds in the per-film source version, so a rebuilt index or a
        swapped model can never replay a stale cached observation (CRITIQUE D7).
        """
        gran = self.granularity(tool)
        real = self.realization(tool)
        model = real.model_of(self, film_id) if real.model_of else ""
        if real.source_version_of is not None:
            src_version = real.source_version_of(self, film_id)
        elif gran is Granularity.gold:
            src_version = str(self.script(film_id).index_version)
        else:
            src_version = str(self.perception(film_id).version)
        return gran.value, real.source, model, f"{real.version}:{src_version}"

    # -- realization adapters ------------------------------------------------- #
    # Thin bindings from host sources to the pure functions in each tool module.

    def _browse_gold(self, film_id: str, args) -> Dict[str, Any]:
        # The tool model summarises the window's SCRIPT text (user decision
        # 2026-09-10) — not the precomputed scene summaries (from_scenes, kept
        # for the S4 teacher's all-gold map to opt back into if ever wanted).
        ix = self.script(film_id)
        events = self.scene_events(film_id)
        span = browse_timeline._resolve_span(args, ix.runtime)
        items = browse_timeline.scene_items(
            ix.scenes_in(span.t_start, span.t_end),
            lambda sc: events.get(sc.get("scene_number"), []))
        return browse_timeline.from_text(self.reader.ask_text, items, ix.runtime,
                                         args, what="script")

    def _browse_video(self, film_id: str, args) -> Dict[str, Any]:
        def ask(t_start: float, t_end: float, system: str, user: str, *,
                max_frames: int, max_tokens: Optional[int] = None) -> str:
            t0, t1 = self.reader.span_for(t_start, t_end, self.runtime(film_id))
            return self.reader.ask(film_id, t0, t1, system, user,
                                   max_frames=max_frames, max_tokens=max_tokens)
        return browse_timeline.from_video(ask, self.runtime(film_id), args)

    def _browse_fast(self, film_id: str, args) -> Dict[str, Any]:
        # The tool model summarises the window's 10 s captions (user decision
        # 2026-09-10); from_captions (raw buckets) is no longer served.
        per = self.perception(film_id)
        span = browse_timeline._resolve_span(args, per.runtime)
        items = [(float(c.t_start), float(c.t_end),
                  browse_timeline.strip_caption_preamble(getattr(c, "text", "")))
                 for c in per.captions_in(span.t_start, span.t_end)]
        return browse_timeline.from_text(self.reader.ask_text, items, per.runtime,
                                         args, what="captions")

    def _find_gold(self, film_id: str, args) -> Dict[str, Any]:
        search, docs = self.direction_search(film_id)
        return find_clips.from_directions(search, docs, self.script(film_id).runtime, args)

    def _find_regular(self, film_id: str, args) -> Dict[str, Any]:
        return find_clips.from_embeddings(self.query_encoder().embed,
                                          self.clip_index(film_id), args,
                                          self.runtime(film_id))

    def _find_fast(self, film_id: str, args) -> Dict[str, Any]:
        per = self.perception(film_id)
        return find_clips.from_captions(self.caption_search(film_id),
                                        per.captions, per.runtime, args)

    def _sub_gold(self, film_id: str, args) -> Dict[str, Any]:
        ix = self.script(film_id)
        lines, bm25 = self.script_dialogue(film_id)
        return subtitle_search.from_script(bm25.search, lines, ix.cues_in,
                                           ix.runtime, args)

    def _sub_regular(self, film_id: str, args) -> Dict[str, Any]:
        ix = self.script(film_id)
        return subtitle_search.from_cues(self.cue_search(film_id), ix.cues,
                                         ix.runtime, args)

    def _sub_fast(self, film_id: str, args) -> Dict[str, Any]:
        windows, bm25 = self.cue_grid(film_id)
        return subtitle_search.from_grid(bm25.search, windows,
                                         self.runtime(film_id), args)

    def _tr_gold(self, film_id: str, args) -> Dict[str, Any]:
        """Gold: the SRT cues with the alignment's speaker on each — the oracle
        arm has gold (user decision 2026-09-09)."""
        ix = self.script(film_id)
        # The SRT section, unattributed, at every tier (user decision
        # 2026-09-10) — the 2026-09-09 "oracle arm has gold" labels are gone.
        return transcribe.from_cues(ix.cues_in, ix.runtime, args)

    def _tr_regular(self, film_id: str, args) -> Dict[str, Any]:
        """Regular: the same cues, unattributed. The subtitle track stands in
        for ASR here (user decision 2026-09-09)."""
        ix = self.script(film_id)
        return transcribe.from_cues(ix.cues_in, ix.runtime, args)

    def _tr_fast(self, film_id: str, args) -> Dict[str, Any]:
        per = self.perception(film_id)
        return transcribe.from_cues(per.cues_in, per.runtime, args)

    def _vqa_gold(self, film_id: str, args) -> Dict[str, Any]:
        ix = self.script(film_id)
        events = self.scene_events(film_id)
        return vqa.from_scene(self.reader.ask_text, ix.scenes_in,
                              lambda sc: events.get(sc.get("scene_number"), []),
                              args)

    def _vqa_video(self, film_id: str, args) -> Dict[str, Any]:
        def ask(t_start, t_end, system, user, *, max_frames, max_fps):
            t0, t1 = self.reader.span_for(t_start, t_end, self.runtime(film_id))
            return self.reader.ask(film_id, t0, t1, system, user,
                                   max_frames=max_frames, max_fps=max_fps)

        return vqa.from_video(ask, args)

    def _vqa_fast(self, film_id: str, args) -> Dict[str, Any]:
        per = self.perception(film_id)
        return vqa.from_captions_qa(self.reader.ask_text, per.captions_in,
                                    per.runtime, args)

    def roster(self, film_id: str):
        """The film's character bank (regular presence's closed answer set)."""
        if film_id not in self._rosters:
            from lfvqa.experiments.film import load_roster

            self._rosters[film_id] = load_roster(film_id)
        return self._rosters[film_id]

    def _cp_gold(self, film_id: str, args) -> Dict[str, Any]:
        ix = self.script(film_id)
        return character_presence.from_scenes(ix.scenes, ix.scenes_in,
                                              ix.runtime, args)

    def _cp_regular(self, film_id: str, args) -> Dict[str, Any]:
        # The face-spine table, same as fast (user decision 2026-09-10): the
        # VLM-over-clip realization (from_video, kept as a function) answered
        # "who is here" by guessing over the cast list with no size or duration,
        # which was both the weakest tier and the most confusing to read.
        return character_presence.from_table(self.perception(film_id), args)

    def _cp_fast(self, film_id: str, args) -> Dict[str, Any]:
        return character_presence.from_table(self.perception(film_id), args)

    def _perception_version_or(self, film_id: str, default: str) -> str:
        """The fast artifacts' version when they exist, else ``default`` — for
        realizations that only *sometimes* read them (regular presence's
        name-keyed fallback)."""
        try:
            return str(self.perception(film_id).version)
        except Exception:
            return default


#: (tool, granularity) -> realization. Populated tool by tool as each redesign is
#: approved; a missing pair is a *pending* tool, not a bug.
_REALIZATIONS: Dict[Tuple[ToolName, Granularity], Realization] = {
    # version 2 (2026-09-09): multi-scene buckets spread their leading sentences
    # across the bucket instead of taking the first N.
    (ToolName.browse_timeline, Granularity.gold): Realization(
        # source llm-browse-script (2026-09-10): the tool model summarises the
        # window's script text; "script-scenes" was the precomputed summaries.
        ToolHost._browse_gold, source="llm-browse-script", version="2",
        model_of=lambda h, f: h.reader.model),
    (ToolName.browse_timeline, Granularity.regular): Realization(
        # version 2 (2026-09-10): the reply budget rose from the reader's 512
        # tokens to VIDEO_MAX_TOKENS and cut replies are salvaged part by part;
        # the version-1 entries hold one truncated blob per window.
        # version 3: surplus parts are merged to 12, not cut to the first 12.
        # version 4: parts that stop short are stretched to the span's ends.
        ToolHost._browse_video, source="vlm-browse", version="4",
        model_of=lambda h, f: h.reader.model,
        source_version_of=lambda h, f: "video"),
    # fast browse was the regular realization from 2026-08-31 to 2026-09-09; it
    # is the caption-bucket map again, so a fast arm needs no tool model at all.
    (ToolName.browse_timeline, Granularity.fast): Realization(
        ToolHost._browse_fast, source="llm-browse-captions", version="2",
        model_of=lambda h, f: h.reader.model),

    (ToolName.find_clips, Granularity.gold): Realization(
        ToolHost._find_gold, source="direction-bm25",
        source_version_of=lambda h, f: str(h.script(f).index_version)),
    (ToolName.find_clips, Granularity.regular): Realization(
        ToolHost._find_regular, source="clip-embeddings",
        model_of=lambda h, f: h.clip_index(f).model,
        source_version_of=lambda h, f: h.clip_index(f).version),
    (ToolName.find_clips, Granularity.fast): Realization(
        ToolHost._find_fast, source="captions-bm25"),

    # version 2 (2026-09-09): every observation carries the span searched, and
    # gold hits carry the script's speaker.
    (ToolName.subtitle_search, Granularity.gold): Realization(
        ToolHost._sub_gold, source="script-dialogue-bm25-attributed", version="2"),
    # regular and fast read the SRT through the alignment index, so their source
    # version is the index's, not the caption artifacts' — a subtitle arm must
    # not require captions to exist.
    (ToolName.subtitle_search, Granularity.regular): Realization(
        ToolHost._sub_regular, source="srt-bm25", version="2",
        source_version_of=lambda h, f: str(h.script(f).index_version)),
    (ToolName.subtitle_search, Granularity.fast): Realization(
        ToolHost._sub_fast, source="srt-grid-bm25", version="2",
        source_version_of=lambda h, f: str(h.script(f).index_version)),

    # transcribe is the dialogue window again (2026-09-09): SRT cues at every
    # tier, unattributed. Version 2 marks the contract change so no cached
    # <=10s "moment" observation can replay under the restored shape.
    (ToolName.transcribe, Granularity.gold): Realization(
        ToolHost._tr_gold, source="srt-cues", version="3",
        source_version_of=lambda h, f: str(h.script(f).index_version)),
    (ToolName.transcribe, Granularity.regular): Realization(
        ToolHost._tr_regular, source="srt-cues", version="3",
        source_version_of=lambda h, f: str(h.script(f).index_version)),
    (ToolName.transcribe, Granularity.fast): Realization(
        ToolHost._tr_fast, source="srt-cues", version="3"),

    (ToolName.vqa, Granularity.gold): Realization(
        ToolHost._vqa_gold, source="script-scene-qa",
        model_of=lambda h, f: h.reader.model),
    (ToolName.vqa, Granularity.regular): Realization(
        ToolHost._vqa_video, source="vlm-vqa",
        model_of=lambda h, f: h.reader.model,
        source_version_of=lambda h, f: "video"),
    # fast vqa was the live VLM from 2026-08-31 to 2026-09-09; it is the span's
    # captions again (the old index backend's --vqa index), no model in the loop.
    (ToolName.vqa, Granularity.fast): Realization(
        ToolHost._vqa_fast, source="captions-qa",
        model_of=lambda h, f: h.reader.model),

    (ToolName.character_presence, Granularity.gold): Realization(
        ToolHost._cp_gold, source="script-roster"),
    (ToolName.character_presence, Granularity.regular): Realization(
        ToolHost._cp_regular, source="face-spine"),
    (ToolName.character_presence, Granularity.fast): Realization(
        ToolHost._cp_fast, source="face-spine"),
}


def implemented_tools(gran: GranularityMap) -> Sequence[ToolName]:
    """The tools a host with this map could actually serve, in inventory order."""
    out = []
    for tool in ToolName:
        if tool is ToolName.invalid:
            continue
        g = gran.get(tool.value)
        if g is not None and (tool, Granularity(g)) in _REALIZATIONS:
            out.append(tool)
    return out
