"""The non-agentic baselines.

The question these baselines answer: **how far does a fixed description of the
film get you?** The text baseline describes every segment, concatenates the
descriptions into one time-ordered transcript, and lets a text model answer the
belief questions from that transcript alone. The full-film baseline skips the
description and shows a video model the whole film in one context.

Text baseline::

    segments.detect -> segments.media -> identity -> annotate -> caption
        -> textqa.transcript -> textqa.run

``identity`` and ``annotate`` are needed only for the identity tiers that use
them (``faces``, ``drawn``, ``coref``); the subtitle-only and screenplay sources
need no captions at all.

Full-film baseline::

    filmqa.reel -> filmqa.run

Both write ``answers.jsonl`` files in the same shape, graded with
``lfvqa qa.claims --grade``, so they are comparable with each other and with the
agent in ``lfvqa.experiments``. The repo ships no video: put films in
``lfvqa.paths.VIDEO_DIR`` as ``<film>.mp4``.
"""
