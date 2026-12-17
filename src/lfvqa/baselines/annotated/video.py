"""Probing, rotation and decoding — the parts of PyAV this method needs.

Kept apart from the stage because all three are properties of the *container*
rather than of the method, and because each of them has a wrong-looking obvious
alternative that this project has already paid for once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    """What one video stream is, in the terms the stage asks about."""
    duration_sec: float
    width: int
    height: int
    average_rate: float
    rotation_degrees: int


def probe(container, stream) -> VideoInfo:
    """Duration, dimensions, rate and rotation from the container metadata.

    Duration comes from the stream (or the container), never from
    ``frame_count / fps``: a variable-frame-rate encode makes that estimate wrong
    by minutes, and a segment list built against a wrong duration silently drops
    the end of the film.
    """
    if stream.duration and stream.time_base:
        duration = float(stream.duration * stream.time_base)
    elif container.duration:
        import av
        duration = float(container.duration / av.time_base)
    else:
        raise RuntimeError(
            f"no duration for {container.name!r} in the container or stream "
            "metadata — remux it before annotating, rather than estimating")

    rotation = 0
    try:
        first = next(container.decode(stream))
        rotation = int(getattr(first, "rotation", 0) or 0)
    except StopIteration:
        pass
    finally:
        container.seek(0, stream=stream, backward=True)

    return VideoInfo(
        duration_sec=duration,
        width=stream.width,
        height=stream.height,
        average_rate=float(stream.average_rate) if stream.average_rate else 0.0,
        rotation_degrees=rotation,
    )


def orient(frame_bgr: np.ndarray, rotation_degrees: int
           ) -> Tuple[np.ndarray, Callable[[Sequence[int]], List[int]]]:
    """``(display-oriented frame, bbox mapper)`` for a rotated stream.

    The mapper carries a box computed against the *decoded* orientation into the
    rotated image. Both halves are needed because detection may run on either
    one, and a box drawn in the wrong space lands on the wrong person rather than
    failing — which is the sort of bug that survives a whole run.
    """
    import cv2

    rotation_degrees %= 360
    h, w = frame_bgr.shape[:2]

    if rotation_degrees == 0:
        return frame_bgr, (lambda bbox: list(bbox))
    if rotation_degrees == 90:
        def tf(bbox):
            x1, y1, x2, y2 = bbox
            return [h - y2, x1, h - y1, x2]
        return cv2.rotate(frame_bgr, cv2.ROTATE_90_CLOCKWISE), tf
    if rotation_degrees == 180:
        def tf(bbox):
            x1, y1, x2, y2 = bbox
            return [w - x2, h - y2, w - x1, h - y1]
        return cv2.rotate(frame_bgr, cv2.ROTATE_180), tf
    if rotation_degrees == 270:
        def tf(bbox):
            x1, y1, x2, y2 = bbox
            return [y1, w - x2, y2, w - x1]
        return cv2.rotate(frame_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE), tf

    # A non-multiple-of-90 rotation is almost always bad metadata rather than a
    # genuinely skewed film. Leaving it as decoded keeps the boxes on the faces.
    return frame_bgr, (lambda bbox: list(bbox))


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two xyxy boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0
