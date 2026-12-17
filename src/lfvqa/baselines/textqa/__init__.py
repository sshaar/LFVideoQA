"""Answer the belief questions from a text transcript alone.

    transcript   captions and/or subtitles -> one time-ordered text document
    run          transcript + questions -> answers
    batch        the same calls through the OpenAI Batch API

Grade the answers with ``lfvqa qa.claims --grade``. No tools, no retrieval, no
video at answer time — that restriction is the whole point of the baseline.
"""
