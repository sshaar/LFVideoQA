"""Per-film Tier-0 index: subtitle timeline + script alignment (REFACTOR_PLAN Phase 2).

The index is the grounding substrate for the Tier-0 backends. It is built once per
film by :mod:`lfvqa.dataset.align.build_index` and read at serve time by :mod:`lfvqa.dataset.align.store`.

Why an alignment step exists at all: subtitles carry real timestamps but no speaker
names; the parsed screenplay carries speaker names and scene structure but no
timecodes. Neither source alone can answer the tool inventory. Aligning the two by
dialogue text yields both scene->time spans and timed, named utterances.
"""

from lfvqa.dataset.align.srt import Cue, parse_srt
from lfvqa.dataset.align.store import FilmIndex, load_index

__all__ = ["Cue", "parse_srt", "FilmIndex", "load_index"]
