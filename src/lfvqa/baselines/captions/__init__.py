"""Per-shot captioning with a vision-language model.

    caption   shots + keyframes -> data/captions/<film>/captions.<model>.jsonl

The model id is in the filename so two captioners can coexist for one film and
be compared without a re-run.
"""
