# Character banks and cast photographs

Fetches, for every film in the catalog, the cast list from TMDB (character name,
actor name, photo URL) and then the reference photographs those entries point
to. The cast list ties the screenplay's character names to real actors; the
photographs are what the character-identification step of the video baselines
(`src/lfvqa/identity/`, paper §4.1 and its appendix on character identification)
matches faces against. Nothing in the belief or question pipelines depends on
them.

The photographs are kept on disk, with a manifest of where each one came from,
because TMDB's image gallery for an actor changes over time. Re-fetching later
could give a different reference set and so different identification results.

## Inputs and outputs

- Reads: the film catalog in `$LFVQA_CATALOG_DIR` (through
  `src/lfvqa/dataset/subtitles/movies.py`). `lfvqa rosters` by default targets
  the films that have questions in `data/qa/claims/claims.jsonl`.
- Writes:
  - `data/characters/<film>_characters.json`: TMDB ids, how the film was matched
    (`imdb` or `title`), and the cast list
  - `data/rosters/<film>/<character>.jpg` (plus extra gallery images) and
    `data/rosters/<film>/roster.json`, recording which actor and URL each image is
- Needs `TMDB_API_KEY` in `.env` (`lfvqa rosters --gallery 0` fetches only the
  billed headshot and needs no key).

## Commands

| Command | Module |
|---|---|
| `lfvqa characters.fetch` | `fetch.py`: TMDB cast list per catalog entry |
| `lfvqa rosters` | `rosters.py`: download the cast photographs |

```bash
lfvqa characters.fetch                       # every catalog entry; existing files are skipped
lfvqa characters.fetch --slug sinners-2025
lfvqa rosters                                # films with questions in the corpus
lfvqa rosters --film sinners-2025 --gallery 0
lfvqa rosters --report                       # what is on disk; fetches nothing
```

`lfvqa rosters` needs the `identity` extra (`pip install -e ".[identity]"`).

## Files

| File | Description |
|---|---|
| `fetch.py` | Find each film on TMDB (by IMDb id, else by title and year) and write its cast list. |
| `rosters.py` | Download each cast member's headshot and gallery images, with a per-film manifest. |
