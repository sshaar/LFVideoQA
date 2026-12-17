"""One face pipeline for the whole repo: detect -> track -> cluster -> name -> project.

    lfvqa identity --film challengers-2024            # build it
    lfvqa identity --film challengers-2024 --report   # who was found, and how surely

    engine   the one face detector and embedder (insightface buffalo_l)
    bank     the reference photographs a name can be bound to
    detect   every face in the film, read from the SOURCE VIDEO
    track    a shot's faces grouped into one track per person
    cluster  tracks pooled across the whole film into people
    name     one cast name per cluster, or an honest anonymous id
    project  people projected back onto segments, as the table everyone reads
    run      the stage that chains them

Read ``run``'s docstring first: it gives the stage order and where the cost is.
"""

from .schema import Appearance, Identified          # noqa: F401  (the public shapes)
