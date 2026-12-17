# `lfvqa.baselines.segments`: cut a film into segments

The first step of the caption baselines (paper §4.1). A film is cut into segments,
and each segment's media (a short clip, or a few stills) is extracted for the
captioner. The paper's caption arms use uniform 10-second windows. The same
segments are also the unit that character identification
([`src/lfvqa/identity/`](../../identity/README.md)) and name drawing
([annotated/](../annotated/README.md)) report on.

Two segmentation strategies are supported, and their outputs coexist per film because
the strategy is part of the file name:

- `uniform`: fixed-length windows (`--window`, default 10 s). The cost is known in
  advance, but a window can span a cut.
- `scenedetect`: content-aware boundaries from PySceneDetect (`--threshold`). Each
  segment is one continuous view, and the number of segments depends on the film.

Detection is cheap and separate from media extraction, which writes many files.

## Inputs and outputs

| Stage | Reads | Writes |
|---|---|---|
| `segments.detect` | `data/video/<film-slug>.mp4` | `data/segments/<film-slug>/segments.<strategy>.jsonl` |
| `segments.media` | the segments file and the video | `data/media/<film-slug>/<strategy>/seg_*.mp4` (video mode) or `seg_*_<i>.jpg` stills (keyframes mode), and records them in the segments file |

Clips are downscaled (`--long-edge`, default 768 px) and kept at `--fps` (default 2)
in video mode. Use `video` mode for video-capable VLMs and `keyframes` for image-only
models; the captioner refuses a mismatch. Both stages need `ffmpeg` and the `video`
extra (`pip install -e ".[video]"`).

## Commands

```bash
lfvqa segments.detect --film sinners-2025 --strategy uniform --window 10
lfvqa segments.media  --film sinners-2025 --mode video
```

`segments.detect` with no `--strategy` runs both strategies; with no `--film` it runs
every film in `data/video/`. Use `--force` to redo films already done. A Slurm
template is in `slurm/baselines/segments.sbatch`.

## Files

| File | Description |
|---|---|
| `detect.py` | `lfvqa segments.detect`: cut each film into `uniform` or `scenedetect` segments |
| `media.py` | `lfvqa segments.media`: extract one clip (`--mode video`) or N stills (`--mode keyframes`) per segment with ffmpeg |
