# `lfvqa.baselines.captions`: caption each segment with a VLM

Produces the video captions behind the caption baselines of LF-VideoQA (paper §4.1).
Every segment of a film (by default a 10-second window) is described by an open
vision-language model served with vLLM. The captions are later concatenated into one
time-ordered document by [textqa/](../textqa/README.md), alone (`--source vlm`) or
with the subtitle lines interleaved (`--source vlm+srt`).

A captioner that sees no names describes people by appearance ("a woman in a white
top"), which cannot answer a question about what a named character believes. The
`--identity` option sets what the captioner is told about who is on screen:

| Tier | What the captioner gets |
|---|---|
| `none` | Nothing; the prompt asks it to describe people by appearance (default) |
| `free` | No cast list and no restriction; the model names whoever it recognises |
| `roster` | The film's cast list, to be used only when a person is unmistakable |
| `faces` | The per-segment names found by [`lfvqa identity`](../../identity/README.md), as text |
| `drawn` | The clip from [`lfvqa annotate`](../annotated/README.md), with names drawn next to faces (used for the paper's caption arms) |
| `coref` | The same annotated clip, and the model is asked to work out unlabelled people from context |
| `dialogue` | The subtitle lines spoken in the segment, unattributed |
| `speakers` | Those lines with speakers resolved by the subtitle-screenplay alignment (an upper bound: it reads the screenplay) |

## Inputs and outputs

| | Path |
|---|---|
| Reads | `data/segments/<film-slug>/segments.<strategy>.jsonl` and the clips or stills in `data/media/<film-slug>/<strategy>/` (from [segments/](../segments/README.md)) |
| Reads, per tier | `drawn`/`coref`: `data/annotated/<film-slug>/<strategy>/`; `faces`: `data/identity/<film-slug>/identity.<strategy>.<mode>.faces.jsonl`; `roster`: `data/characters/<film-slug>_characters.json`; `dialogue`/`speakers`: `data/index/<film-slug>/` (from `lfvqa align.build`) |
| Writes | `data/captions/<film-slug>/captions.<strategy>.<mode>.<model>[.<identity>].jsonl` (no suffix for `none`) |

Responses are stored in the LLM response cache (the .cache directory at the repo
root, or `$LFVQA_CACHE_DIR`), so an interrupted run resumes. A tier whose input is missing stops with an error rather
than silently falling back to plain clips.

## Commands

Start a vLLM server for the captioner first (for example
`slurm/serve/caption-vlm.sbatch`), then:

```bash
lfvqa caption --list-models                                   # the model registry
lfvqa caption --film sinners-2025 --identity drawn --model qwen3.6-27b
lfvqa caption --film sinners-2025 --mode keyframes --model qwen3.5-27b --base-url http://localhost:8000/v1
```

Other options: `--strategy`, `--concurrency`, `--limit` (segments per film, for a
smoke test), `--force` (ignore cached captions) and `--with-dialogue` (also show the
captioner the subtitle lines of each segment; cached separately, but written to the
same file name). A Slurm template is in `slurm/baselines/caption.sbatch`; it talks
to a server started by `slurm/serve/caption-vlm.sbatch` through `VLLM_BASE_URL`.

## Files

| File | Description |
|---|---|
| `caption.py` | `lfvqa caption`: build each segment's prompt (clip or stills plus identity context), call the VLM, write the captions file |
| `identity.py` | The identity tiers: what each one adds to the prompt, and loaders for the cast list, alignment index and speaker coverage |
