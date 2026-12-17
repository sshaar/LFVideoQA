"""Per-film visual clip embeddings: the regular ``find_clips`` tier's index.

    lfvqa embed.clips --film challengers-2024          # one film
    lfvqa embed.clips --all                            # every film with video

One offline GPU pass per film: frames are sampled at :data:`EMBED_FPS` over the
whole film, embedded with a SigLIP-2 checkpoint, mean-pooled into
:data:`CLIP_WINDOW_S` windows, L2-normalized, and saved as one ``.npz`` under
``data/embeddings/<film>/``. At call time ``find_clips`` embeds only the *query*
(text tower, CPU-cheap) and takes cosines against the rows — retrieval with no
captioner in the loop, which removes the captioner-vocabulary ceiling the fast
tier has (a moment nobody described is unfindable there, however visible).

This is the literature-standard shape (Deep Video Discovery ``clip_search``,
VideoDeepResearch ``video_clip_retriever``, VideoAgent's ViCLIP localization):
embedding retrieval over ~5-10s clips, query-time cost near zero.

The artifact records the model and a version tag; the tool cache keys on both,
so re-embedding with a different checkpoint can never replay stale hits.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from dataclasses import dataclass
import threading
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from lfvqa import paths
from lfvqa.common.logging import get_logger, setup_logging

log = get_logger("lfvqa.experiments.embeddings")

#: The retrieval window. Matches the caption grid so the fast and regular tiers
#: return spans of the same shape and the merge rule means the same thing.
CLIP_WINDOW_S = 10.0

#: Frames sampled per second at build time — 3 frames per 10s window. More
#: frames sharpens the pooled vector a little and multiplies the build cost a
#: lot; 3 is what the ~10s-clip retrieval literature converges on.
EMBED_FPS = 0.3

#: Long edge frames are scaled to before embedding (the model resizes anyway;
#: decoding at full resolution is pure waste).
FRAME_LONG_EDGE = 448

DEFAULT_EMBED_MODEL = "google/siglip2-so400m-patch14-384"

#: Bumped whenever the artifact's construction changes shape (window size,
#: pooling, normalization) — part of the tool cache key.
EMBED_VERSION = "clipemb-1"


def embed_model() -> str:
    import os

    return os.environ.get("LFVQA_EMBED_MODEL") or DEFAULT_EMBED_MODEL


def clip_index_path(film_id: str, model: str) -> Path:
    from lfvqa.baselines.models import artifact_slug

    return paths.EMBEDDINGS_DIR / film_id / f"clips.{artifact_slug(model)}.npz"


# --- the read side -----------------------------------------------------------

@dataclass
class ClipIndex:
    """Parallel rows: one unit vector per 10s window of the film."""

    film_id: str
    t_start: "object"        # np.ndarray (n,)
    t_end: "object"          # np.ndarray (n,)
    vectors: "object"        # np.ndarray (n, d) float32, rows L2-normalized
    model: str
    version: str             # EMBED_VERSION + row count; the cache key part

    def __len__(self) -> int:
        return len(self.t_start)


def load_clip_index(film_id: str, model: Optional[str] = None) -> ClipIndex:
    import numpy as np

    model = model or embed_model()
    path = clip_index_path(film_id, model)
    if not path.exists():
        raise FileNotFoundError(
            f"no clip-embedding index for {film_id} at {path} — build it first: "
            f"lfvqa embed.clips --film {film_id} (needs the video and one GPU pass)")
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    vectors = data["vectors"].astype(np.float32)
    return ClipIndex(film_id=film_id, t_start=data["t_start"], t_end=data["t_end"],
                     vectors=vectors, model=str(meta.get("model", model)),
                     version=f"{meta.get('version', EMBED_VERSION)}:{len(vectors)}")


# --- the query side ----------------------------------------------------------

#: One lock for every text-tower load in the process: the transformers import
#: itself is not re-entrant across threads ("cannot import name 'AutoModel'").
_LOAD_LOCK = threading.Lock()


class QueryEncoder:
    """The SigLIP-2 text tower, on CPU: one small forward pass per novel query.

    Built lazily so importing this module (or constructing a host) pulls in
    neither torch nor the checkpoint; per-process memoized because a sweep asks
    the same handful of queries thousands of times.
    """

    def __init__(self, model: Optional[str] = None) -> None:
        self.model_id = model or embed_model()
        self._model = None
        self._processor = None
        # One host serves every concurrent rollout, and the first regular sweep
        # (2026-09-10, 8 in flight) had eight threads hit this load at once:
        # transformers materialises weights from the meta device in stages, and
        # a thread that read `_model` mid-load saw meta tensors ("can't convert
        # meta device type tensor to numpy") or a half-imported package
        # ("cannot import name 'AutoModel'"). 9 of 26 rollouts died on it.
        # Process-wide, not per instance: the host built one encoder per
        # thread when its own lazy constructor raced, and eight instance locks
        # serialised nothing.
        self._lock = _LOAD_LOCK

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from transformers import AutoModel, AutoProcessor

                    log.info("loading %s text tower (cpu)", self.model_id)
                    model = AutoModel.from_pretrained(self.model_id).eval()
                    self._processor = AutoProcessor.from_pretrained(self.model_id)
                    self._model = model            # published last, fully built
        return self._model, self._processor

    @lru_cache(maxsize=512)
    def embed(self, text: str):
        import numpy as np
        import torch

        model, processor = self._load()
        # SigLIP was trained with max_length padding; without it text features
        # are subtly off (the HF model card is explicit about this).
        inputs = processor(text=[text], return_tensors="pt",
                           padding="max_length", truncation=True, max_length=64)
        with torch.no_grad():
            feats = model.get_text_features(**inputs)
        vec = feats[0].numpy().astype(np.float32)
        return vec / max(1e-9, float(np.linalg.norm(vec)))


# --- the build side ----------------------------------------------------------

def _extract_frames(video: Path, out_dir: Path) -> List[Path]:
    """Every sampled frame of the film as a jpg, one ffmpeg decode pass."""
    pattern = out_dir / "f_%06d.jpg"
    scale = (f"scale='if(gt(iw,ih),{FRAME_LONG_EDGE},-2)':"
             f"'if(gt(iw,ih),-2,{FRAME_LONG_EDGE})'")
    res = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(video),
         "-vf", f"fps={EMBED_FPS},{scale}", "-q:v", "3", str(pattern)],
        capture_output=True, text=True)
    if res.returncode != 0:
        tail = (res.stderr or "").strip().splitlines()[-2:]
        raise RuntimeError(" | ".join(tail) or f"ffmpeg exited {res.returncode}")
    return sorted(out_dir.glob("f_*.jpg"))


def build_film(film_id: str, model: Optional[str] = None, device: str = "cuda",
               batch_size: int = 64, force: bool = False) -> Path:
    """Embed one film's clips. Idempotent unless ``force``."""
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    from lfvqa.experiments.video import probe_runtime

    model_id = model or embed_model()
    out = clip_index_path(film_id, model_id)
    if out.exists() and not force:
        log.info("%s: already embedded at %s", film_id, out)
        return out
    video = paths.video_file(film_id)
    if video is None:
        raise FileNotFoundError(f"no video for {film_id} in {paths.VIDEO_DIR}")
    runtime = probe_runtime(film_id)

    net = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()
    processor = AutoProcessor.from_pretrained(model_id)

    with tempfile.TemporaryDirectory(dir=str(paths.MEDIA_DIR), prefix="embed_") as tmp:
        frames = _extract_frames(video, Path(tmp))
        if not frames:
            raise RuntimeError(f"{film_id}: ffmpeg produced no frames")
        log.info("%s: %d frames -> %s on %s", film_id, len(frames), model_id, device)

        n_windows = int(max(1, -(-len(frames) * (1 / EMBED_FPS) // CLIP_WINDOW_S)))
        dim = net.config.text_config.projection_size \
            if hasattr(net.config.text_config, "projection_size") else None
        sums: dict = {}
        counts: dict = {}
        for start in range(0, len(frames), batch_size):
            chunk = frames[start:start + batch_size]
            images = [Image.open(f).convert("RGB") for f in chunk]
            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.no_grad():
                feats = net.get_image_features(
                    pixel_values=inputs["pixel_values"].half())
            feats = feats.float().cpu().numpy()
            for offset, vec in enumerate(feats):
                # frame k (0-based) sits at k / EMBED_FPS seconds.
                t = (start + offset) / EMBED_FPS
                w = int(t // CLIP_WINDOW_S)
                sums[w] = sums.get(w, 0.0) + vec
                counts[w] = counts.get(w, 0) + 1

        windows = sorted(sums)
        vectors = np.stack([sums[w] / counts[w] for w in windows])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = (vectors / np.maximum(norms, 1e-9)).astype(np.float16)
        t_start = np.array([w * CLIP_WINDOW_S for w in windows], dtype=np.float32)
        t_end = np.minimum(t_start + CLIP_WINDOW_S,
                           runtime if runtime > 0 else t_start + CLIP_WINDOW_S
                           ).astype(np.float32)

    out.parent.mkdir(parents=True, exist_ok=True)
    meta = json.dumps({"model": model_id, "version": EMBED_VERSION,
                       "window_s": CLIP_WINDOW_S, "fps": EMBED_FPS,
                       "runtime_s": runtime, "dim": int(vectors.shape[1]),
                       "n_windows_expected": n_windows})
    np.savez_compressed(out, t_start=t_start, t_end=t_end, vectors=vectors,
                        meta=np.str_(meta))
    log.info("%s: %d windows x %dd -> %s", film_id, len(vectors),
             vectors.shape[1], out)
    return out


def films_with_video() -> List[str]:
    if not paths.VIDEO_DIR.is_dir():
        return []
    return sorted(p.stem for p in paths.VIDEO_DIR.glob("*")
                  if p.suffix in (".mp4", ".mkv", ".webm", ".mov"))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Embed every 10s clip of a film for regular-tier find_clips.")
    ap.add_argument("--film", action="append", default=None)
    ap.add_argument("--all", action="store_true", help="every film with video")
    ap.add_argument("--model", default=None, help=f"default {DEFAULT_EMBED_MODEL}")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--force", action="store_true", help="re-embed even if present")
    args = ap.parse_args()
    setup_logging("embed.clips")

    films = args.film or (films_with_video() if args.all else None)
    if not films:
        raise SystemExit("pass --film <slug> (repeatable) or --all")
    for film in films:
        try:
            build_film(film, model=args.model, device=args.device,
                       batch_size=args.batch_size, force=args.force)
        except FileNotFoundError as exc:
            log.warning("%s: skipped — %s", film, exc)


if __name__ == "__main__":
    main()
