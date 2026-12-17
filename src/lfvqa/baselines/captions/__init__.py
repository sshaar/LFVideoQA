"""Per-segment captioning with a vision-language model.

    caption   segments + clips/stills
              -> data/captions/<film>/captions.<strategy>.<mode>.<model>[.<tier>].jsonl

Every axis of the arm (segmentation strategy, input mode, model, identity tier)
is in the filename, so several captioners and tiers can coexist for one film and
be compared without a re-run.
"""
