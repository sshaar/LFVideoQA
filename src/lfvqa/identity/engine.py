"""The one face detector and the one face embedder, for the whole repo.

Everything that needs to know where a face is, or whether two faces are the same
person, calls this module. Before it existed there were two answers to that
question living in two subsystems — OpenCV's YuNet/SFace inside the captioner's
identity tiers, and insightface's ``buffalo_l`` in a separate tree of scripts —
each with its own thresholds, its own notion of a face, and no way to compare a
number produced by one against a number produced by the other.

Why ``buffalo_l`` and not the cv2 pair
--------------------------------------

The cv2 models are bundled with the installed OpenCV, run on the CPU with no
extra dependency, and were what the first identity work used. ``buffalo_l``
(RetinaFace ``det_10g`` for detection, ArcFace ``w600k_r50`` for the 512-d
embedding) is a materially stronger recogniser on exactly the hard cases a film
is made of — three-quarter profile, low light, motion blur — and the whole point
of pooling faces across a two-hour film is that the embedding is good enough for
the pooling to mean something.

The cost of the switch is stated plainly because it is real: **every threshold in
this package is engine-specific, and every identity table built by the cv2 path
is unreadable in these numbers.** A cosine of 0.42 meant "same person, safely"
under SFace and means something else here. That is why the switch was made once,
for the whole repo, rather than per stage.

Only two of ``buffalo_l``'s five models are loaded. The gender/age head and the
two landmark heads are never asked anything by this project, and loading them
costs a third of the startup and a share of every inference.

Thresholds
----------

The defaults come from the tracking pipeline this package unifies with, which
used 0.40 with a 0.06 margin over the runner-up to declare a match. They are
deliberately *not* a single number: the margin is what separates "this face
matches Tashi" from "this face matches Tashi and Frida almost equally", and a
film's cast contains people who look alike. See ``bank.Bank.best``.

Device
------

CUDA when onnxruntime can really use it, CPU otherwise — and the difference is
established by building a session and asking what it got, never by looking for a
CUDA runtime. onnxruntime does not fail loudly when its CUDA provider will not
load; it logs and runs on the CPU, so a GPU job whose wheel does not match the
installed CUDA just looks like a slow GPU.

A CPU-only node runs the whole spine at roughly 190ms a frame per worker, which
is slow but not prohibitive — the pipeline is parallel over frames.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from lfvqa import paths
from lfvqa.common.logging import get_logger

log = get_logger(__name__)

#: The insightface model pack. Only ``detection`` and ``recognition`` are used.
PACK = "buffalo_l"

#: Detector input resolution. RetinaFace letterboxes the frame into this square,
#: so it is the real cap on how small a face can be and still be found. 640 finds
#: faces down to roughly 3% of frame width on the 768x416 stills this project
#: extracts; 1024 finds slightly more at 2.4x the cost, which is not worth paying
#: across a whole corpus.
DET_SIZE = (640, 640)

#: Minimum detector confidence. RetinaFace is well calibrated and its own default
#: is 0.5; below that the extra detections on film footage are mostly background blur,
#: posters and out-of-focus extras.
MIN_DET_SCORE = 0.5

#: Minimum face height as a fraction of frame height. A face smaller than this is
#: a person in the background, and its embedding is noise that pollutes whatever
#: cluster it joins — the cv2 path learned this the expensive way, with a junk
#: cluster of partial detections that sat near the middle of the embedding space
#: and was therefore similar to everybody.
MIN_FACE_FRACTION = 0.045

#: Cosine at or above which two embeddings are the same person, absent any other
#: evidence. Used for verification (is this really who it is labelled as), not
#: for naming — naming additionally requires a margin. See ``bank``.
SAME_PERSON = 0.40

#: How much the best match must beat the runner-up by. Without it, a cast with
#: two similar-looking actors produces confident coin flips.
MATCH_MARGIN = 0.06

_LOCAL = threading.local()
_PROVIDERS: Optional[List[str]] = None

#: Serialises session CONSTRUCTION, not inference. Each worker thread builds its
#: own sessions, and on CUDA sixteen of them doing so at once raced the provider's
#: stream setup: ``cudaErrorStreamCaptureUnsupported: operation not permitted when
#: stream is capturing``, which killed a whole film's detection on the first call
#: of a run. Building them one at a time costs milliseconds once per thread.
_BUILD = threading.Lock()


def models_dir() -> Path:
    """Where the ONNX files live. On scratch, never ``$HOME`` — $HOME is quota'd."""
    return paths.INSIGHTFACE_HOME / "models" / PACK


def _ensure_pack() -> Path:
    """Download ``buffalo_l`` once, to scratch. Returns its directory."""
    d = models_dir()
    if (d / "det_10g.onnx").exists() and (d / "w600k_r50.onnx").exists():
        return d
    from insightface.utils import storage

    log.info("fetching insightface %s into %s (once)", PACK, paths.INSIGHTFACE_HOME)
    storage.ensure_available("models", PACK, root=str(paths.INSIGHTFACE_HOME))
    if not (d / "det_10g.onnx").exists():
        raise FileNotFoundError(
            f"insightface {PACK} did not land at {d}. Check that {paths.INSIGHTFACE_HOME} "
            "is writable and that the node has network access.")
    return d


def providers() -> List[str]:
    """The providers to *ask* for. Whether CUDA is really usable is settled later.

    Deliberately does not try to prove CUDA works. onnxruntime does not raise
    when its CUDA provider fails to load — it logs and silently runs on the CPU —
    so the only honest test is to build a session and ask what it actually got,
    which ``_engines`` does. Checking for a CUDA runtime here instead was wrong in
    exactly the way that matters: ``libcudart.so`` loads (torch ships it), the
    engine announced CUDA, and every frame ran on the CPU behind a wall of
    provider-load errors.
    """
    import onnxruntime as ort

    have = set(ort.get_available_providers())
    if "CUDAExecutionProvider" in have:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


#: Set once the first session has reported which provider it really got, so the
#: fact is logged one time rather than per worker thread.
_ANNOUNCED = False


def _session(model_file: str, opts, want: List[str]):
    """An onnxruntime session, and the providers it truly ended up with.

    Falls back to CPU explicitly when CUDA did not load, rather than leaving a
    session that says it wanted CUDA and behaves like CPU. The distinction is
    worth the extra call: a GPU job that quietly runs on the CPU looks like a
    slow GPU, and the CUDA build being wrong for the installed runtime (a CUDA 13
    wheel against a CUDA 12.8 environment) is exactly what that hides.
    """
    global _ANNOUNCED
    import onnxruntime as ort

    session = ort.InferenceSession(model_file, opts, providers=want)
    got = session.get_providers()
    if "CUDAExecutionProvider" in want and "CUDAExecutionProvider" not in got:
        if not _ANNOUNCED:
            log.warning("onnxruntime advertises a CUDA provider but could not load "
                        "it — running on the CPU. Usually a wheel/runtime mismatch: "
                        "check that onnxruntime-gpu matches the installed CUDA "
                        "(this project's env is CUDA 12.x, so onnxruntime-gpu must "
                        "be a 1.22.x CUDA-12 build, not a 1.23+ CUDA-13 one) and "
                        "that site-packages/nvidia/*/lib is on LD_LIBRARY_PATH.")
            _ANNOUNCED = True
        session = ort.InferenceSession(model_file, opts,
                                       providers=["CPUExecutionProvider"])
        got = session.get_providers()
    if not _ANNOUNCED:
        log.info("face engine running on %s", got[0])
        _ANNOUNCED = True
    return session, got


#: ONNX threads per session. **One**, because the spine's parallelism is one
#: frame per worker: a session that grabs four cores while eight workers run on
#: an eight-core allocation oversubscribes it six-fold, and measured that way the
#: pool ran *slower* than a single thread (load average 51 on 8 CPUs). Frame-level
#: parallelism also scales better than intra-op parallelism, which saturates
#: around four threads on a 640x640 detection.
#:
#: It also silences onnxruntime's ``pthread_setaffinity_np failed`` flood, which
#: is what its own error message asks for: a cgroup-restricted Slurm allocation
#: does not own the CPUs whose affinity the default thread pool tries to set.
SESSION_THREADS = 1


def default_concurrency() -> int:
    """Workers to run the detector with, from what this process may actually use.

    ``sched_getaffinity``, not ``cpu_count``: under Slurm the machine has 128
    cores and this job was given 8, and sizing a pool from the former is how a
    node ends up with a load average six times its allocation.
    """
    import os

    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:                        # not Linux
        return max(1, os.cpu_count() or 1)


def _engines(det_size: Tuple[int, int] = DET_SIZE,
             det_thresh: float = MIN_DET_SCORE):
    """(detector, recogniser) for the calling thread.

    Per-thread because an onnxruntime session is not documented as safe to share
    across threads while this pipeline deliberately runs one segment per worker,
    and because the detector carries mutable per-call state (its input size).
    """
    key = (det_size, det_thresh)
    if getattr(_LOCAL, "key", None) == key:
        return _LOCAL.det, _LOCAL.rec
    with _BUILD:
        return _build(key, det_size, det_thresh)


def _build(key, det_size: Tuple[int, int], det_thresh: float):
    """Construct this thread's sessions. Called only under ``_BUILD``."""
    import onnxruntime as ort
    from insightface.model_zoo.arcface_onnx import ArcFaceONNX
    from insightface.model_zoo.retinaface import RetinaFace

    d = _ensure_pack()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = SESSION_THREADS
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3                  # errors only; the info stream is noise
    prov = providers()

    det_file = str(d / "det_10g.onnx")
    rec_file = str(d / "w600k_r50.onnx")
    det_session, got = _session(det_file, opts, prov)
    rec_session, _ = _session(rec_file, opts, prov)
    # ctx_id selects insightface's own device bookkeeping, so it has to follow
    # what the session ACTUALLY got, not what was asked for.
    ctx = 0 if got and got[0].startswith("CUDA") else -1
    det = RetinaFace(model_file=det_file, session=det_session)
    det.prepare(ctx, det_thresh=det_thresh, input_size=det_size)
    rec = ArcFaceONNX(model_file=rec_file, session=rec_session)
    rec.prepare(ctx)

    _LOCAL.key, _LOCAL.det, _LOCAL.rec = key, det, rec
    return det, rec


def warmup(det_size: Tuple[int, int] = DET_SIZE,
           det_thresh: float = MIN_DET_SCORE) -> None:
    """Build and exercise the engine on this thread before a pool is started.

    Two jobs. It surfaces the provider actually in use in the log before any real
    work is queued, and it forces the CUDA provider through a complete
    initialise-and-run cycle once, single-threaded — which is what the workers
    then find already done instead of racing each other into it.
    """
    detect(np.zeros((det_size[1], det_size[0], 3), dtype=np.uint8),
           min_det_score=det_thresh)


@dataclass
class Face:
    """One detected face, with everything later stages need and nothing more.

    ``embedding`` is L2-normalised at construction so every similarity in this
    package is a plain dot product and no caller can forget to normalise —
    which, in the pipeline this replaces, is a mistake that produced silently
    inflated scores rather than an error.
    """
    bbox: Tuple[int, int, int, int]              # x, y, w, h in frame pixels
    det_score: float
    embedding: np.ndarray                        # 512-d, unit norm
    frame_w: int
    frame_h: int
    t: float = 0.0                               # seconds into the film
    kps: Optional[np.ndarray] = None             # 5 landmarks, for alignment/debug

    @property
    def area(self) -> int:
        return self.bbox[2] * self.bbox[3]

    @property
    def height_fraction(self) -> float:
        """Face height over frame height — how big this person is on screen."""
        return self.bbox[3] / max(1, self.frame_h)

    @property
    def centre(self) -> Tuple[float, float]:
        x, y, w, h = self.bbox
        return (x + w / 2, y + h / 2)


def l2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n else v


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine between two embeddings from this engine. Both are already unit."""
    return float(np.dot(a, b))


def detect(image, *, t: float = 0.0,
           min_det_score: float = MIN_DET_SCORE,
           min_fraction: float = MIN_FACE_FRACTION,
           max_faces: int = 12) -> List[Face]:
    """Every usable face in one frame, largest first.

    ``image`` is a BGR array or a path. Largest-first matters downstream: a
    caller that wants "the face this shot is about" takes the first, and the
    ``max_faces`` cap then drops background extras rather than the subject.
    """
    import cv2
    from insightface.utils import face_align

    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image))
        if img is None:
            return []
    else:
        img = image
    h, w = img.shape[:2]

    det, rec = _engines(det_thresh=min_det_score)
    boxes, kpss = det.detect(img, max_num=0, metric="default")
    if boxes is None or len(boxes) == 0:
        return []

    out: List[Face] = []
    for i in range(len(boxes)):
        x1, y1, x2, y2, score = boxes[i][:5]
        bw, bh = int(round(x2 - x1)), int(round(y2 - y1))
        if bw <= 0 or bh <= 0:
            continue
        if bh / max(1, h) < min_fraction:
            continue
        kps = None if kpss is None else kpss[i]
        if kps is None:
            continue                              # no landmarks, no aligned crop
        aligned = face_align.norm_crop(img, kps, image_size=112)
        emb = l2(rec.get_feat(aligned)[0].astype(np.float32))
        out.append(Face(bbox=(int(round(x1)), int(round(y1)), bw, bh),
                        det_score=float(score), embedding=emb,
                        frame_w=w, frame_h=h, t=t, kps=kps))
    out.sort(key=lambda f: -f.area)
    return out[:max_faces]


def embed_reference(path: Path) -> Optional[np.ndarray]:
    """The embedding of the one face in a headshot, or None if there is not one.

    A headshot *is* a face, so the frame-fraction floor that protects the film
    path from background extras would reject the very pictures the bank is made
    of. It is disabled here and only here.
    """
    faces = detect(path, min_fraction=0.0, max_faces=3)
    if not faces:
        return None
    return faces[0].embedding                     # largest = the subject


def crop(image, face: Face, dest: Path, *, margin: float = 0.35) -> Optional[Path]:
    """Write a padded, square-ish close-up of one face, for a human to look at.

    Padding matters: a tight crop of the detector's box cuts hair, chin and ears,
    which are most of what a person uses to tell two actors apart on a contact
    sheet. Nothing in the pipeline reads these — they exist for ``--report`` and
    for arguing with a result.
    """
    import cv2

    img = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image
    if img is None:
        return None
    h, w = img.shape[:2]
    x, y, bw, bh = face.bbox
    side = int(max(bw, bh) * (1 + 2 * margin))
    cx, cy = face.centre
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    patch = img[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), patch)
    return dest


def pool(embeddings: Sequence[np.ndarray]) -> np.ndarray:
    """The single embedding that stands for a set of them.

    A normalised mean, which is the right summary for ArcFace: the space is a
    hypersphere and the mean direction of many views of one person is a better
    template than any one view — that is the entire reason this package pools
    across a track and then across a film instead of deciding face by face.
    """
    if not len(embeddings):
        raise ValueError("cannot pool an empty set of embeddings")
    return l2(np.mean(np.asarray(embeddings, dtype=np.float32), axis=0))
