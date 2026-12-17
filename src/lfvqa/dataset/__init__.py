"""Part 1 — dataset creation.

Five stages, each depending on the one before it:

1. ``script_parsing``  screenplay PDF -> structured, character-resolved scenes
2. ``beliefs``         scenes -> per-character first-order and meta-belief timelines
3. ``characters``      TMDB cast list per film (the character bank)
4. ``subtitles``       download subtitles, verify they are the right film, and
                       align them to the parsed screenplay (timecodes <-> speakers)
5. ``qa``              belief timelines -> questions, gold answers and rubrics

Run them from the repo root; see ``docs/dataset.md`` for the command per stage.
"""
