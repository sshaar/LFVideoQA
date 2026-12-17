# Subtitle-to-screenplay alignment

Builds a per-film index that joins the subtitles to the parsed screenplay
(paper §3.1). Subtitles have real timestamps but no speaker names; the
screenplay has speakers and scene structure but no timestamps. Aligning the two
by their dialogue text gives:

- a time span for every scene, which is how each question is anchored to a
  moment in the film;
- timed subtitle cues labelled with the speaking character;
- for each character, the first time their name is spoken aloud, so that
  downstream steps never refer to a character by a name the viewer has not yet
  heard.

The alignment is one global, monotonic match over the two token streams
(`difflib.SequenceMatcher`), which handles long screenplay speeches being split
over many short cues. Dialogue cut from the final film has no subtitle to match,
so some scenes cannot be anchored directly; their spans are interpolated from
anchored neighbours and marked `anchored=false`. Question generation uses
anchored scenes only by default.

## Inputs and outputs

Reads, per film:

- `data/subtitles/<film>/<film>.en.srt` (from [subtitles](../subtitles/README.md))
- `data/scripts/<film>/<model>/screenplay_resolved.json` and `characters_resolved.json`
  (from [script parsing](../script_parsing/README.md))
- optionally `data/beliefs/<film>/<model>/canonical.json` and `roster.json`
  (from [belief annotation](../beliefs/README.md)) for better scene summaries,
  on-screen presence and character aliases

Writes `data/index/<film>/` (or `$LFVQA_INDEX_DIR/<film>/`):

| File | Contents |
|---|---|
| `manifest.json` | counts, alignment statistics, and a version digest of the source files |
| `cues.json` | timed subtitle cues with the aligned speaker |
| `scenes.json` | scene time spans (anchored or interpolated), summaries, characters present |
| `speakers.json` | speaker table and the time each name is first spoken |

Check the `alignment` statistics in `manifest.json` before using a film:
near-zero alignment usually means the subtitles are for a different cut or a
different film.

The index is read by question generation (`src/lfvqa/dataset/qa/timeline.py`)
and by the agent's tools in Part 3.

## Commands

`lfvqa align.build` (module `build_index.py`):

```bash
lfvqa align.build --film sinners-2025
lfvqa align.build --all                  # every film with subtitles and a parsed screenplay
lfvqa align.build --all --limit 20 --model qwen3.5-27b
```

`--model` selects the `data/scripts/<film>/<model>/` folder to read (default
`qwen3.5-27b`); `--out` changes the index root.

## Files

| File | Description |
|---|---|
| `build_index.py` | Build one film's index (or all of them) and write the four JSON files. |
| `align.py` | Global monotonic alignment of screenplay dialogue to subtitle cues; scene spans. |
| `sources.py` | Readers for the subtitle, screenplay, alias and belief-roster inputs. |
| `srt.py` | SRT parsing and text normalization. |
| `store.py` | Read side: load a built index and query it. |
| `bm25.py` | Okapi BM25 search over subtitle cues (pure Python), used by the agent's subtitle search. |
