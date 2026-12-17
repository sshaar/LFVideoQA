"""The box and the label — the only thing that makes this method different.

Deliberately minimal: a one-pixel box and a small filled strip carrying the name.
The captioner still has to describe the film, so every pixel spent on annotation
is a pixel of film it cannot see, and a thick box over a two-shot hides the faces
the name is meant to identify.
"""

from __future__ import annotations

import zlib
from typing import Dict, Sequence, Tuple

import numpy as np

#: Bumped whenever anything about the CLIP the captioner reads changes — the
#: label size, the palette, what gets a box, and the encoder settings in
#: ``run.VIDEO_PRESET`` / ``run.VIDEO_CRF``, which decide how much of the thin
#: white label survives quantisation. It goes in the caption cache key for every
#: annotated tier,
#: because a caption written from a clip whose labels were too small to read is
#: not a cheaper path to the same answer, it is a different artifact. v1 drew a
#: fixed 14px label that arrived at the encoder as 12px, under four tenths of a
#: visual token; v2 sizes the label from the frame so it clears one; v3 encodes
#: at veryfast/crf26 instead of libx264's archival defaults.
VERSION = "v3-scaled-vf26"

#: BGR, because this draws through OpenCV. Eight hues that stay distinguishable
#: after H.264 encoding at the bitrates a ten-second clip gets.
PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (46, 204, 113),    # green
    (231, 76, 60),     # red
    (241, 196, 15),    # yellow
    (52, 152, 219),    # blue
    (155, 89, 182),    # purple
    (230, 126, 34),    # orange
    (26, 188, 156),    # teal
    (149, 165, 166),   # grey
)

#: Every unnamed track, in one colour. A distinct colour per unknown would imply
#: the pipeline is tracking distinct people it merely cannot name, which is a
#: stronger claim than "there is a face here" and not one this stage can make.
UNKNOWN_COLOUR: Tuple[int, int, int] = (0, 165, 255)

#: Prefix for a track the bank would not name. Read by the captioner off the
#: frame, so it has to look like a placeholder rather than a character: a model
#: shown "Unknown 2" writes "an unidentified man"; one shown a plausible name
#: invents a person.
UNKNOWN_LABEL = "Unknown"


def colour_for(name: str) -> Tuple[int, int, int]:
    """A stable colour for one name, the same in every segment of every run.

    ``zlib.crc32``, never the builtin ``hash()``: string hashing is salted per
    process, so ``hash()`` gives a character one colour today and another
    tomorrow, and the frames of a single film stop agreeing with each other.
    """
    return PALETTE[zlib.crc32(name.encode("utf-8")) % len(PALETTE)]


#: Label height as a fraction of frame height, and the whole reason the label is
#: not simply a fixed 12-point caption.
#:
#: The captioner never sees the frame at full size. Qwen3.6-35B-A3B samples video
#: at 2 fps and fits every sampled frame into a 25.2M-pixel budget, which for a
#: ten-second 1920x816 clip means 20 frames scaled to 1696x704 — and its vision
#: encoder then reads 16px patches merged 2x2, so one visual token covers 32x32
#: pixels of that scaled frame.
#:
#: Measured against that: the original fixed ``font_scale=0.5`` drew text 14px
#: tall, which arrives at the encoder as **12.4px — under four tenths of a single
#: token**. A name the model cannot resolve is a name it cannot use, and the whole
#: arm would have measured the anonymous floor with boxes on it.
#:
#: 4.4% of frame height puts the text at roughly one full token after scaling
#: (36px native -> 32px processed on a 816px frame). Larger would read more
#: easily still and cover more of the film; this is the smallest size that clears
#: the token.
TEXT_FRACTION = 0.044

#: OpenCV's Hershey text height is very nearly linear in ``font_scale``: scale 1.0
#: measures 27px. Used to solve for the scale that hits TEXT_FRACTION.
HERSHEY_HEIGHT_AT_1 = 27.0

#: Bounds on the solved scale. The floor keeps a small or letterboxed frame
#: legible; the ceiling stops a 4K source from drawing a label across a face.
MIN_FONT_SCALE, MAX_FONT_SCALE = 0.9, 1.7


def font_for(frame_h: int) -> Tuple[float, int]:
    """``(font_scale, thickness)`` for a frame of this height.

    Sized from the frame rather than fixed, because the annotation is read after
    the model has scaled the frame — see TEXT_FRACTION. The box line scales with
    it for the same reason: a one-pixel rectangle is sub-pixel after an 0.88
    downscale and can disappear into the frame entirely.
    """
    scale = (frame_h * TEXT_FRACTION) / HERSHEY_HEIGHT_AT_1
    scale = max(MIN_FONT_SCALE, min(MAX_FONT_SCALE, scale))
    return scale, 2


def clamp(v: float, lo: int, hi: int) -> int:
    return max(lo, min(int(round(v)), hi))


def draw(frame_bgr: np.ndarray, boxes: Sequence[Dict]) -> np.ndarray:
    """A copy of the frame with every box drawn and named.

    ``boxes`` is a sequence of ``{"name", "bbox_xyxy", "colour_bgr"}``. Identity
    is decided by the caller and never inferred here — this module visualises,
    it does not recognise.
    """
    import cv2

    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = font_for(h)

    for box in boxes:
        x1, y1, x2, y2 = box["bbox_xyxy"]
        x1c, y1c = clamp(x1, 0, w), clamp(y1, 0, h)
        x2c, y2c = clamp(x2, 0, w), clamp(y2, 0, h)
        if x2c <= x1c or y2c <= y1c:
            continue

        colour = box["colour_bgr"]
        cv2.rectangle(vis, (x1c, y1c), (x2c, y2c), colour, thickness)

        label = str(box["name"])
        (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, thickness)
        strip_h = text_h + baseline + 4

        # Above the box by preference — a label below it sits on the speaker's
        # chest and covers the gestures the caption is supposed to report.
        if y1c - strip_h >= 0:
            ly1, ly2 = y1c - strip_h, y1c
        elif y2c + strip_h <= h:
            ly1, ly2 = y2c, y2c + strip_h
        else:
            # A face filling the frame leaves room for neither. Clamp to the
            # nearer edge: a label half over the chin still reads, and dropping
            # it would leave a boxed, unnamed face, which is the one outcome
            # this method must never produce.
            ly1, ly2 = ((0, strip_h) if (y1c - strip_h) < -(y2c + strip_h - h)
                        else (h - strip_h, h))

        ly1, ly2 = clamp(ly1, 0, h), clamp(ly2, 0, h)
        lx1, lx2 = clamp(x1c, 0, w), clamp(x1c + text_w + 6, 0, w)
        cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), colour, -1)
        cv2.putText(vis, label, (lx1 + 3, ly2 - baseline - 2), font, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)

    return vis
