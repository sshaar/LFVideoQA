# `lfvqa.identity`: character identification

Finds out who is on screen in every segment of a film, from the video alone. This is
the character-identification step of the caption baselines (paper §4.1, details in
"Appendix: character identification"). Its per-segment name table feeds the
captioner's `faces` identity tier, the name drawing in
[`src/lfvqa/baselines/annotated/`](../baselines/annotated/README.md) (the `drawn`
tier used for the paper's caption arms), and the agent's per-film index
(`src/lfvqa/experiments/film.py`).

No VLM is asked to recognise anyone. The pipeline is:

```
detect  ->  track  ->  cluster  ->  name  ->  project
(video)     (shot)     (film)       (bank)    (segments)
```

1. **detect**: sample the source video (default 3 fps), detect every face and embed
   it with insightface `buffalo_l` (RetinaFace + ArcFace). Detections are cached per
   segment.
2. **track**: group a shot's faces into one track per person by IoU; tracks never
   cross a cut.
3. **cluster**: pool tracks across the whole film into one cluster per recurring
   person.
4. **name**: match each cluster against a reference bank of cast photographs. A name
   is given only if the best match clears a threshold and a margin over the runner-up.
   Named clusters then add in-film templates to the bank and the unnamed ones are
   scored again. Clusters that stay unnamed keep an anonymous id.
5. **project**: map people back onto segments, filling single-segment gaps.

Only `detect` is expensive. `--no-detect` reuses the cached detections, so the later
stages can be re-run in seconds.

## Inputs and outputs

| | Path |
|---|---|
| Reads | `data/video/<film-slug>.mp4`, `data/segments/<film-slug>/segments.<strategy>.jsonl` |
| Reads | `data/characters/<film-slug>_characters.json` (from `lfvqa characters.fetch`) and cast photographs in `data/rosters/<film-slug>/` (from `lfvqa rosters`; missing images are downloaded from TMDB, and `TMDB_API_KEY` adds extra gallery photographs per actor) |
| Writes | `data/identity/<film-slug>/identity.<strategy>.<mode>.faces.jsonl`: the names on screen per segment |
| Writes | `data/identity/<film-slug>/appearances.<strategy>.<mode>.jsonl`: one row per person per segment, with face geometry |
| Writes | `data/identity/<film-slug>/identity.<strategy>.<mode>.faces.json`: a run summary |
| Cache | `data/faces/<film-slug>/`: the embedded reference bank (`bank.npz`) and per-segment detections |

Model weights (about 330 MB) are downloaded once to `$INSIGHTFACE_HOME` (default: an
.insightface directory at the repo root).
A film with no cast list still gets faces and anonymous clusters, but no names.
Install with `pip install -e ".[video,identity]"`.

## Commands

```bash
lfvqa identity --film sinners-2025 --strategy uniform
lfvqa identity --film sinners-2025 --report          # each cluster's size, cohesion and match margin
lfvqa identity --film sinners-2025 --no-detect       # redo tracking, clustering and naming only
lfvqa identity --all                                 # every film with segments and a video
```

A Slurm template is in `slurm/baselines/identity.sbatch`.

## Files

| File | Description |
|---|---|
| `run.py` | `lfvqa identity`: runs the whole pipeline for one film or all films |
| `engine.py` | The face detector and embedder (insightface `buffalo_l`) and the matching threshold and margin, shared by the whole repo |
| `bank.py` | The reference bank: cast headshots, optional TMDB gallery photographs, and in-film templates; match by best template with a margin |
| `detect.py` | Stage 1: every face in the film, read from the source video (clips or stills as a fallback) |
| `track.py` | Stage 2: greedy IoU tracking within a shot, ended at cuts and gaps |
| `cluster.py` | Stage 3: pool tracks across the film into people |
| `name.py` | Stage 4: bind a cast name to each cluster (headshot pass, then in-film pass) |
| `project.py` | Stage 5: write the per-segment name table and the appearances table |
| `schema.py` | Record types: `Identified` (names per segment) and `Appearance` (one person in one segment) |
