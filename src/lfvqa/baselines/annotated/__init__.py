"""The annotated-video method: put the names *in the picture*, then caption it.

Every other identity tier hands the captioner names as **text** — a cast list in
the system prompt (``roster``), or the face spine's per-segment name list in the
user message (``faces``). The model then has to bind "Tashi Donaldson" to a body
in the frame on its own, and a caption that binds it to the wrong body is worse
than one that says "a woman in a white top", because the benchmark is about who
knew what and a wrong attribution corrupts the answer a missing one only weakens.

This tier removes the binding step. A face is detected, tracked across the
segment, matched against the cast bank, and then its name is **drawn next to it
on the frames the captioner is shown**. The association is no longer something
the model infers; it is something it reads.

    lfvqa annotate --film challengers-2024
    lfvqa caption  --film challengers-2024 --identity drawn

Stages
------
``run``      detect -> track -> identify -> draw -> encode, one clip per segment
``track``    the greedy-IoU tracker, shot resets, and per-track identity
``render``   the box and label, deterministic colour per name
``video``    PyAV probing, rotation, and the seek-once-decode-forward pattern

What is reused rather than rebuilt
----------------------------------
Face detection and embedding come from :mod:`lfvqa.identity.engine` and the
reference bank from :mod:`lfvqa.identity.bank` — the same buffalo_l pack, the same
templates and the same threshold/margin the face spine names with, so ``drawn``
and ``faces`` disagree about a segment only where the *tracking* differs, never
because two recognisers were pointed at the same film. Segment boundaries come
from ``data/segments/<film>/segments.<strategy>.jsonl``, so an annotated clip and
a plain one cover exactly the same ten seconds and the two arms are comparable
segment by segment.

Detection is run live over the clip rather than read from the face spine's cache
on purpose: the spine samples 3 fps and pools tracks across the whole film, and
this method's claim is about what a tracker following *contiguous* frames within
one shot can put on the screen.
"""
