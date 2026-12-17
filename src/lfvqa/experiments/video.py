"""The regular tier's one shared capability: cut a span of the film, ask a VLM.

Every ``regular``-granularity realization is a prompt over a freshly cut clip —
what differs per tool is the frame budget and the prompt, so those stay in the
tool modules and only the mechanics live here: clip extraction (cached on
scratch, shared across rollouts), the frame-budget→fps arithmetic, and the chat
call with think-block stripping.

**Frame budget, not fps.** A tool asks for at most N frames over its span; fps
follows as ``min(max_fps, N / span)``. That is what makes one VLM call serve a
10s clip and a whole film alike: the film arrives as one frame per couple of
minutes — coarse by construction — while a short clip arrives at up to
``max_fps``. The budget is part of the clip cache key, because a 64-frame view
and a 16-frame view of the same span are different evidence.

Clips are re-encoded, not stream-copied: a stream copy can only cut on keyframes
and would start the clip up to a GOP early — for a short window that is a
different shot entirely, and nothing in the observation would say so.
"""

from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path
from typing import Optional

from lfvqa import paths
from lfvqa.common.logging import get_logger

log = get_logger("lfvqa.experiments.video")

#: The VLM behind every regular-tier tool. One model for all of them, because the
#: arm id records a single tool model and mixing captioners inside one arm would
#: make the number unattributable.
DEFAULT_TOOL_MODEL = "Qwen/Qwen3.6-27B"

#: Ceiling on sampled fps regardless of budget — beyond ~2fps a video model
#: discards the extra frames anyway and the clip is pure decode cost.
DEFAULT_MAX_FPS = 2.0

CLIP_LONG_EDGE = 512

#: Never cut a clip shorter than this: below it there are a frame or two, which
#: cannot show an action. Widened around the midpoint, mirroring the old LiveVQA.
MIN_SPAN_S = 4.0

#: Above this many seconds between sampled frames the window is cut by SEEKING
#: to each sample instead of decoding the span through an fps filter. The fps
#: filter reads every frame of the span to keep one in N: a whole-film
#: browse_timeline (64 frames over 7,883 s) decoded the entire 16 GB source —
#: 11 minutes at seven cores on 2026-09-10 and still running when it was killed.
#: Sixty-four input seeks land in seconds. Dense windows (vqa at 2 fps) keep the
#: single decode, which is exact and cheap at that length.
SPARSE_INTERVAL_S = 2.0

#: Concurrent frame grabs per sparse cut. Each is one short ffmpeg.
GRAB_WORKERS = 8


#: One lock per clip path. Eight rollouts open with the same no-args
#: `browse_timeline`, so without this they each cut the identical whole-film clip
#: in parallel — correct (each writes its own scratch name) but eight times the
#: ffmpeg for one cache entry: 28.8 s instead of 7.5 s at every film's first
#: touch, contending for the same cores as the rest of the run.
_CUT_LOCKS: dict = {}
_CUT_LOCKS_GUARD = threading.Lock()


def _cut_lock(out) -> threading.Lock:
    with _CUT_LOCKS_GUARD:
        return _CUT_LOCKS.setdefault(str(out), threading.Lock())


def _tmp_token() -> str:
    """A scratch-name token unique to THIS call, not merely to this process.

    `lfvqa zeroshot --concurrency N` runs its rollouts as threads in one process,
    so `os.getpid()` is the same string in all of them: every worker wanting the
    same clip built the same temp path and they overwrote each other mid-write
    (ffmpeg "Unable to re-open output file for shifting data", then a half-cut
    file read back as "moov atom not found"). That took every regular-tier
    rollout on 2026-09-11, because each one opens with a no-args
    `browse_timeline` and they collide on the identical whole-film clip. The pid
    stays for tracing an orphan back to its job; the uuid is what makes it safe.
    """
    return f"{os.getpid()}.{uuid.uuid4().hex[:8]}"


def sample_times(t_start: float, t_end: float, n: int) -> list:
    """``n`` timestamps at the midpoints of ``n`` equal bins over the span —
    the same frames an ``fps=n/span`` filter would keep, without the decode."""
    n = max(1, int(n))
    step = (t_end - t_start) / n
    return [t_start + step * (i + 0.5) for i in range(n)]


def _ffmpeg(cmd: list) -> None:
    """One ffmpeg invocation; stderr surfaced on failure (a bare check=True says
    only "returned 1"). Module-level so a test can stand in for it."""
    import subprocess

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({res.returncode}): {res.stderr.strip()[-2000:]}")


def _cut_dense(video: Path, t_start: float, t_end: float, fps: float, out: Path) -> None:
    _ffmpeg(["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
             "-ss", f"{t_start:.3f}", "-t", f"{t_end - t_start:.3f}", "-i", str(video),
             "-an", "-vf", f"fps={fps},scale='min({CLIP_LONG_EDGE},iw)':-2",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
             "-movflags", "+faststart", str(out)])


def _cut_sparse(video: Path, t_start: float, t_end: float, n: int, fps: float,
                out: Path) -> None:
    """``n`` frames by input-seeking to each sample, then one assembly pass.

    ``-ss`` before ``-i`` seeks the container index and decodes only from the
    preceding keyframe, so each grab costs a GOP, not the span. The assembled
    clip carries the same ``fps`` the dense path would have, so the model sees
    the same frame count and spacing either way.
    """
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    tmpdir = out.parent / f".{out.stem}.{_tmp_token()}.frames"
    shutil.rmtree(tmpdir, ignore_errors=True)
    tmpdir.mkdir(parents=True, exist_ok=True)
    try:
        def grab(item):
            i, t = item
            _ffmpeg(["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                     "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                     "-vf", f"scale='min({CLIP_LONG_EDGE},iw)':-2", "-q:v", "3",
                     str(tmpdir / f"f{i:04d}.jpg")])
        with ThreadPoolExecutor(max_workers=min(GRAB_WORKERS, os.cpu_count() or 1)) as pool:
            list(pool.map(grab, enumerate(sample_times(t_start, t_end, n))))
        _ffmpeg(["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                 "-framerate", f"{fps:.6f}", "-i", str(tmpdir / "f%04d.jpg"),
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)])
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


#: A cached clip smaller than this is a partial write from a cut that died, not
#: a clip: the 2026-09-10 probe handed vLLM a 336-byte header and got "Could not
#: open video stream".
MIN_CLIP_BYTES = 1024


def _decodable(clip: Path) -> bool:
    """Whether the first frame of a cached clip decodes.

    A clip left by an earlier cutter can be complete in size and still be
    garbage: the challengers-2024 whole-film clip cached on 2026-09-01 opened,
    reported 64 frames, and decoded none ("Invalid NAL unit size" on every
    access unit), and vLLM 400'd every rollout on the film with an empty frame
    array. One frame read is milliseconds; without cv2 the check is skipped.
    """
    try:
        import cv2
    except Exception:
        return True
    cap = cv2.VideoCapture(str(clip))
    try:
        ok, _frame = cap.read()
    finally:
        cap.release()
    if not ok:
        log.warning("cached clip %s does not decode; recutting", clip.name)
    return bool(ok)


def proxy_segments(film_id: str) -> Optional[list]:
    """The film as the captioner's uniform clips: ``[(t_start, t_end, path)]``.

    ``lfvqa segments --strategy uniform`` already cut every video film into 10 s
    clips at 2 fps and a 768 px long edge (`segments/<film>/segments.uniform.jsonl`
    + `MEDIA_DIR/<film>/uniform/`). That is exactly the sampling ``vqa`` asks for
    and eight times the density ``browse_timeline`` needs, so a regular-tier
    clip cut from these is the same frames as one cut from the source — minus
    the decode of a 4K HEVC master (the-holdovers-2023: 3600x2160, 16.5 GB,
    25 s to cut a 90 s window and 90 s to seek-sample the whole film).
    No model touched these clips; they are the film, smaller.

    ``None`` when the manifest is missing or any listed clip is absent, in
    which case the caller cuts from the source.
    """
    import json

    from lfvqa.baselines.segments.media import clip_path

    manifest = paths.segments_file(film_id, "uniform")
    if not manifest.exists():
        return None
    segs = []
    with open(manifest, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            path = clip_path(film_id, "uniform", rec["segment_id"])
            if not path.exists():
                return None
            segs.append((float(rec["t_start"]), float(rec["t_end"]), path))
    return sorted(segs) or None


def _cut_from_proxy(segs: list, t_start: float, t_end: float, fps: float,
                    out: Path) -> None:
    """Concatenate the covering proxy clips and cut the window from them.

    One ffmpeg over a concat list of only the segments that overlap the window;
    ``-ss`` after ``-i`` is then an offset into that short stream. Frames are
    kept at ``fps`` exactly as the source paths would keep them.
    """
    covering = [(a, b, p) for a, b, p in segs if b > t_start and a < t_end]
    if not covering:
        raise RuntimeError(f"no proxy clip covers {t_start:.1f}-{t_end:.1f}s")
    listing = out.with_name(f"{out.stem}.{_tmp_token()}.concat.txt")
    listing.write_text("".join(f"file '{p}'\n" for _a, _b, p in covering),
                       encoding="utf-8")
    try:
        offset = max(0.0, t_start - covering[0][0])
        # -map 0:v:0 -dn: only the video stream. The challengers-2024 proxies
        # carry a bin_data chapter stream, and concatenating it alongside the
        # video produced an mp4 whose every H.264 access unit was invalid
        # ("Invalid NAL unit size"): 706 KB, opens, decodes zero frames.
        _ffmpeg(["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                 "-f", "concat", "-safe", "0", "-i", str(listing),
                 "-ss", f"{offset:.3f}", "-t", f"{t_end - t_start:.3f}",
                 "-map", "0:v:0", "-an", "-dn", "-sn",
                 "-vf", f"fps={fps},scale='min({CLIP_LONG_EDGE},iw)':-2",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)])
    finally:
        listing.unlink(missing_ok=True)


def probe_runtime(film_id: str) -> float:
    """The film's duration in seconds, from ffprobe; 0.0 when unknowable."""
    import subprocess

    video = paths.video_file(film_id)
    if video is None:
        return 0.0
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
            capture_output=True, text=True, timeout=60)
        return float(out.stdout.strip())
    except Exception:
        return 0.0


def tool_model() -> str:
    return os.environ.get("LFVQA_TOOL_MODEL") or DEFAULT_TOOL_MODEL


def tool_base_url() -> Optional[str]:
    return os.environ.get("LFVQA_TOOL_BASE_URL") or os.environ.get("VLLM_BASE_URL")


#: How a clip reaches the tool VLM: ``file`` hands vLLM the clip's path, ``data``
#: inlines it as a base64 data URL. File is the default and the only one that
#: survives a sweep: vLLM decodes a data URL with cv2's in-memory reader, and the
#: cv2 5.0 this env carries segfaults that reader after ~80 opens in one process
#: — 1,173 of 1,228 rollouts in the first fast sweep died with "Could not open
#: video stream" (2026-09-01). Path decode of the same clips ran 80/80 at 16
#: threads, and ``filmqa.run`` had been sending file:// all along. The server
#: must be started with ``--allowed-local-media-path`` covering
#: :data:`lfvqa.paths.MEDIA_DIR`; ``data`` is for a tool server on another host
#: that cannot see scratch.
def video_transport() -> str:
    mode = (os.environ.get("LFVQA_VIDEO_TRANSPORT") or "file").strip().lower()
    if mode not in ("file", "data"):
        raise ValueError(
            f"LFVQA_VIDEO_TRANSPORT={mode!r}; choose 'file' (the default — the "
            f"server needs --allowed-local-media-path) or 'data' (base64 inline)")
    return mode


class VideoReader:
    """Cut-and-ask against the tool VLM endpoint. Built once per host."""

    def __init__(self, model: str = "", base_url: Optional[str] = None,
                 max_tokens: int = 512) -> None:
        self.model = model or tool_model()
        self.base_url = base_url or tool_base_url()
        self.max_tokens = max_tokens
        self._client = None
        self._text_model = None

    @property
    def client(self):
        """Built on first use, so constructing a host opens no connection."""
        if self._client is None:
            from lfvqa.common.qwen.client import DEFAULT_BASE_URL, VLLMClient

            self._client = VLLMClient(model=self.model,
                                      base_url=self.base_url or DEFAULT_BASE_URL)
        return self._client

    # -- clips ---------------------------------------------------------------- #

    @staticmethod
    def span_for(t_start: float, t_end: float, runtime: float = 0.0) -> tuple:
        """The span to actually cut: ordered, clamped to the film, floored to
        :data:`MIN_SPAN_S` around the midpoint."""
        t0, t1 = float(min(t_start, t_end)), float(max(t_start, t_end))
        t0 = max(0.0, t0)
        if runtime > 0:
            t1 = min(t1, runtime)
        if t1 - t0 < MIN_SPAN_S:
            mid = (t0 + t1) / 2
            t0 = max(0.0, mid - MIN_SPAN_S / 2)
            t1 = t0 + MIN_SPAN_S
        return t0, t1

    def clip(self, film_id: str, t_start: float, t_end: float, *,
             max_frames: int, max_fps: float = DEFAULT_MAX_FPS) -> Path:
        """The span as a small clip holding at most ``max_frames`` frames.

        Cached on scratch keyed by span AND budget: the number of frames is what
        the model sees, so two budgets are two pieces of evidence.
        """
        video = paths.video_file(film_id)
        if video is None:
            raise FileNotFoundError(
                f"no video for {film_id} in {paths.VIDEO_DIR} — regular-granularity "
                f"tools need the film itself; use fast or gold granularity for this film")
        span = max(1e-6, t_end - t_start)
        fps = min(max_fps, max_frames / span)
        key = f"{t_start:.1f}-{t_end:.1f}-f{max_frames}".replace(".", "p")
        out = paths.MEDIA_DIR / "env" / film_id / f"{key}.mp4"
        def cached() -> bool:
            return (out.exists() and out.stat().st_size >= MIN_CLIP_BYTES
                    and _decodable(out))
        if cached():
            return out
        # Whoever gets the lock cuts; the rest re-check and find it cached.
        with _cut_lock(out):
            if cached():
                return out
            # Cut to a scratch name unique to this call and rename: a second
            # rollout must never find the half-written clip (it did, 2026-09-10),
            # nor share the scratch name and corrupt it (it did, 2026-09-11).
            out.parent.mkdir(parents=True, exist_ok=True)
            part = out.with_name(f"{out.stem}.{_tmp_token()}.part.mp4")
            try:
                proxy = proxy_segments(film_id)
                if proxy:
                    _cut_from_proxy(proxy, t_start, t_end, fps, part)
                elif span / max_frames > SPARSE_INTERVAL_S:
                    _cut_sparse(video, t_start, t_end, max_frames, fps, part)
                else:
                    _cut_dense(video, t_start, t_end, fps, part)
                if not _decodable(part):
                    raise RuntimeError(
                        f"clip {out.name} for {film_id} was written but does not "
                        f"decode — the cut is broken, not the cache")
                os.replace(part, out)
            finally:
                part.unlink(missing_ok=True)
            return out

    # -- asking --------------------------------------------------------------- #

    def ask(self, film_id: str, t_start: float, t_end: float, system: str,
            user: str, *, max_frames: int, max_fps: float = DEFAULT_MAX_FPS,
            max_tokens: Optional[int] = None) -> str:
        """One VLM call over the cut clip. Returns prose, think block stripped."""
        import base64

        from lfvqa.common.qwen.client import GenerationParams
        from lfvqa.dataset.script_parsing.qwen_parsers import strip_thinking

        clip = self.clip(film_id, t_start, t_end, max_frames=max_frames,
                         max_fps=max_fps)
        if video_transport() == "file":
            url = f"file://{clip.resolve()}"
        else:
            url = f"data:video/mp4;base64,{base64.b64encode(clip.read_bytes()).decode()}"
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": url}},
                {"type": "text", "text": user},
            ]},
        ]
        text, _usage = self.client.chat(messages, params=GenerationParams.instruct(
            temperature=0.2, max_tokens=max_tokens or self.max_tokens))
        return strip_thinking(text).strip()

    def ask_text(self, system: str, user: str,
                 max_tokens: Optional[int] = None) -> str:
        """A text-only call to the tool endpoint (the gold vqa reader).

        Routed through :class:`~lfvqa.experiments.agent.model.MainModel` with the
        profile the endpoint will actually accept, because this is the one tool
        call that legitimately points at TWO different providers: a self-hosted
        Qwen during experiments, and api.openai.com during S4 trace generation
        (user convention 2026-09-01 — the teacher is OpenAI, so an all-gold S4
        run should need no GPU at all). The vLLM sampling knobs would 400 on
        OpenAI; ``for_endpoint`` drops them there.
        """
        if self._text_model is None:
            import os

            from lfvqa.experiments.agent.model import GenerationParams, MainModel

            base = self.base_url or ""
            hosted = "api.openai.com" in base
            self._text_model = MainModel(
                model=self.model, base_url=self.base_url,
                api_key=os.environ.get("OPENAI_API_KEY") if hosted else "EMPTY",
                params=GenerationParams.for_endpoint(base, instruct=True))
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        res = self._text_model.chat(messages)
        from lfvqa.dataset.script_parsing.qwen_parsers import strip_thinking

        return strip_thinking(res.content or "").strip()
