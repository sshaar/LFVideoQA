"""Per-movie / per-model output layout for the script-parsing pipeline.

Every run writes into a single folder, one per (movie, model):

    <output_dir>/<script_id>/<model_slug>/<stage>.json

Stage 1 (`parse_scripts_image.py`) creates the folder from the script id and the
run's `model_slug` (see `backend.model_slug`). The later stages write next to
their input file, so a whole run stays together and the model slug only has to
be computed once.
"""

from __future__ import annotations

from pathlib import Path


# Stage key -> filename inside a run folder. No script-id prefix: the folder
# already names the movie.
ARTIFACTS = {
    "parsed_image": "parsed_image.json",            # stage 1
    "screenplay": "screenplay.json",                # stage 2
    "screenplay_summarized": "screenplay_summarized.json",  # stage 3
    "characters_described": "characters_described.json",    # stage 3
    "characters_resolved": "characters_resolved.json",      # stage 4
    "screenplay_resolved": "screenplay_resolved.json",      # stage 4 (final)
}


def run_dir(output_dir, script_id: str, slug: str) -> Path:
    """The folder holding one movie's outputs for one model: <out>/<id>/<slug>."""
    return Path(output_dir) / script_id / slug
