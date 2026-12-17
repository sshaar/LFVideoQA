# Subtitles

Downloads English subtitles for each film from OpenSubtitles and checks that
each file really belongs to the requested film (paper §3.1). Subtitles carry
timestamps but no speaker names; the screenplay carries speaker names but no
timestamps. The [alignment](../align/README.md) step joins the two, which is how
every scene, and so every question, gets a time span in the film.

Downloads are verified before they are saved: a search result is accepted only
if its metadata (title, year, IMDb id, season and episode) matches the catalog
entry. A refused download can be retried; a wrong file would silently corrupt
every later stage.

## Inputs and outputs

- Reads: the film catalog `scripts_catalog_enriched.json` in `$LFVQA_CATALOG_DIR`.
- Writes:
  - `data/subtitles/<film>/<film>.en.srt`, the subtitle track
  - `data/subtitles/<film>/manifest.json`, which search result was chosen and how it was verified
  - `data/subtitles/verification_report.json`, from `subtitles.verify`
- Needs `OPENSUBTITLES_API_KEY`, `OPENSUBTITLES_USERNAME` and
  `OPENSUBTITLES_PASSWORD` in `.env` (download only; verification is offline).

## Commands

| Command | Module |
|---|---|
| `lfvqa subtitles.download` | `download.py`: search, verify against the catalog, download |
| `lfvqa subtitles.verify` | `verify.py`: offline audit of the `.srt` files already on disk |

```bash
lfvqa subtitles.download --dry-run --limit 20     # search and verify only; no download quota used
lfvqa subtitles.download --slug sinners-2025
lfvqa subtitles.verify                            # writes data/subtitles/verification_report.json
lfvqa subtitles.download --refetch-unverified     # re-fetch files the audit marked broken
```

`subtitles.verify` labels each file using, in order of strength: how many of
the screenplay's distinctive 4-word phrases appear in it (when a parsed
screenplay exists), whether the release name matches the title, and how the file
was fetched. Low phrase overlap alone never marks a file broken, since shooting
scripts differ from the final cut.

## Files

| File | Description |
|---|---|
| `download.py` | Download English subtitles for catalog entries, verifying each search result first. |
| `match.py` | Pure functions deciding whether a search result matches the requested title. |
| `movies.py` | Load the film catalog (slug, title, year, IMDb id, season/episode) and derive clean search titles. |
| `verify.py` | Offline audit of downloaded subtitles; writes the verification report. |
