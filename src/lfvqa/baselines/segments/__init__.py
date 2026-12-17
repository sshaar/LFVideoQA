"""Cut a film into segments, then extract the media for each.

    detect   video -> data/segments/<film>/segments.<strategy>.jsonl
    media    segments + video -> per-segment clips or stills, on scratch

Two strategies, because which to use is an open question this baseline exists to
answer: `scenedetect` follows the edit, `uniform` ignores it. They coexist per
film — the strategy is in the artifact filename, not a flag you must remember
you passed.

Detection and media extraction are separate stages on purpose: detection is
cheap and gets re-run while tuning a threshold; extraction is expensive and
writes gigabytes.
"""
