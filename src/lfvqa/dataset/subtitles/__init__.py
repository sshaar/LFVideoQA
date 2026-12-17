"""Stage 4 — subtitles, and matching them to the parsed screenplay.

    movies     the film catalog (slug, title, year, imdb id, season/episode)
    download   fetch subtitles from OpenSubtitles
    match      does a search result actually correspond to the title we asked for
    verify     offline audit of what is already on disk
    align      subtitle cues <-> screenplay dialogue (timecodes <-> speaker names)

``match`` exists because taking the first search result without confirming the
title saves wrong films: a Tom & Jerry cartoon as ``baby-reindeer-104``, for example.

Alignment is the load-bearing step for every script-grounded tool downstream:
subtitles carry timestamps but no speaker labels, screenplays carry names but no
timecodes, and neither alone can answer "who said this, and when".
"""
