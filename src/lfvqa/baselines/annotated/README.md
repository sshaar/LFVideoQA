# `lfvqa.baselines.annotated`: draw character names onto clips

Prepares the clips for the caption baselines of LF-VideoQA (paper §4.1; character
identification is described in "Appendix: character identification"). For every
segment, each recognised face is boxed and its character name is drawn next to it in
the frames. The captioner is then run with `--identity drawn` and reads who is who
from the picture instead of matching a list of names to bodies itself.

Each segment is processed in two passes. Pass 1 decodes the segment plus one second
of context on either side, detects and tracks faces within each shot, and names each
track once from all of its embeddings. Pass 2 decodes the segment again and draws the
names fixed in pass 1, so a name cannot flicker within a clip. Faces that cannot be
named are labelled as unknown people.

Face detection, embedding and the reference bank of cast photographs are shared with
[`src/lfvqa/identity/`](../../identity/README.md) (same `buffalo_l` models, same
threshold and margin). The bank is loaded from `data/faces/<film-slug>/bank.npz`, or
built if it does not exist yet. Detection is run here on contiguous frames (default
6 fps) rather than read from the identity cache.

## Inputs and outputs

| | Path |
|---|---|
| Reads | `data/video/<film-slug>.mp4`, `data/segments/<film-slug>/segments.<strategy>.jsonl` |
| Reads | the reference bank (see above), built from `data/characters/<film-slug>_characters.json` and `data/rosters/<film-slug>/` |
| Writes | `data/annotated/<film-slug>/<strategy>/clips/<segment-id>.mp4`: one annotated clip per segment |
| Writes | `data/annotated/<film-slug>/<strategy>/manifest.jsonl`: per segment, which names were drawn and whether the clip is usable (read by `lfvqa caption --identity drawn`) |
| Writes | `data/annotated/<film-slug>/<strategy>/tracks.jsonl`: per track, its box geometry, match score, runner-up and margin |
| Writes | `data/annotated/<film-slug>/<strategy>/summary.json` |

Install with `pip install -e ".[video,identity]"`.

## Commands

```bash
lfvqa annotate --film sinners-2025                       # uniform segments by default
lfvqa annotate --film sinners-2025 --limit 20            # smoke test on the first 20 segments
lfvqa annotate --film sinners-2025 --report              # what was drawn; draws nothing
lfvqa caption  --film sinners-2025 --identity drawn      # caption the annotated clips
```

`--all` processes every film that has segments and a source video; `--force` redraws
existing clips. A Slurm template is in `slurm/baselines/annotate.sbatch`.

## Files

| File | Description |
|---|---|
| `run.py` | `lfvqa annotate`: detect, track, name, draw and encode one clip per segment; writes the manifest and track table |
| `track.py` | Greedy IoU face tracker with resets at cuts, and naming each track once from all its embeddings |
| `render.py` | Draws the thin box and the name label, with a fixed colour per name |
| `video.py` | PyAV helpers: probing, rotation and decoding a time range |
| `schemas.py` | Record types: `AnnotatedClip` (manifest row) and `TrackRow` (track table row) |
