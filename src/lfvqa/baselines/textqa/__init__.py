"""Answer the belief questions from the caption transcript alone.

    transcript   captions -> one time-ordered text document
    run          transcript + questions -> answers
    score        answers  -> rubric grades, comparable to the agent's

No tools, no retrieval, no video at answer time — that restriction is the whole
point of the baseline.
"""
