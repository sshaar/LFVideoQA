"""Per-movie / per-model output layout for the belief-extractor pipeline.

Every run writes into a single folder, one per (movie, model):

    <output_dir>/<title>/<model_slug>/<artifact>.json

mirroring `lfvqa.dataset.script_parsing.layout`. The title is the screenplay's
`script_id` (see `screenplay.screenplay_title`); `model_slug` is the
folder-safe model id from `backend.model_slug` (e.g. `gpt-5.4-nano`,
`qwen3.5-27b`). One folder holds the whole belief run for one model so the
passes stay together and read each other's outputs.
"""

from __future__ import annotations

from pathlib import Path


# Pass key -> filename inside a run folder. No title prefix: the folder already
# names the movie.
ARTIFACTS = {
    "roster": "roster.json",                # pass 0  (Roster — who gets a timeline)
    "roster_review": "roster_review.json",  # pass 0  (low-confidence identity merges)
    "canonical": "canonical.json",          # pass 1  (CanonicalTimeline)
    "first_order": "first_order.json",      # pass 2a (dict[char] -> FirstOrderTimeline)
    "meta_beliefs": "meta_beliefs.json",    # pass 2b (dict[char] -> MetaBeliefTimeline)
    "meta_verified": "meta_beliefs.verified.json",  # pass V (semantic-verified copy)
    "meta_rejects": "meta_beliefs.rejects.json",    # pass V (dropped, for review)
    "rationale": "rationale.json",          # pass 2a/2b harvested <think> seeds (qwen)
}


def run_dir(output_dir, title: str, slug: str) -> Path:
    """The folder holding one movie's belief outputs for one model."""
    return Path(output_dir) / title / slug
