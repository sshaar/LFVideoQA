"""Part 2b — the full-film baseline: one 2-hour film in the context, then answer.

The text baseline turns a film into prose and reads the prose. This one skips
the prose: the model watches the whole film in a single context window and
answers from that. It is the arm that asks whether captioning is a lossy step or
a necessary one.

Three stages, in ``lfvqa`` order::

    lfvqa filmqa.reel --film sinners-2025      # ffmpeg: one small reel per film
    lfvqa filmqa.run  --film sinners-2025      # one vLLM call per question
    lfvqa qa.claims --grade data/runs/baseline-filmqa/<arm>/answers.jsonl

See ``arms`` for what an arm of this baseline is and why the arm id and the
server's own flags are computed by the same object.
"""
