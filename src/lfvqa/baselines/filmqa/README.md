# `lfvqa.baselines.filmqa`: whole-film video baselines

The video baselines of LF-VideoQA (paper §4.2). A long-context vision-language model
watches the entire film, downsampled, in one context window and answers each
question directly, with no captions in between. The open models that can hold a
two-hour film take no audio, so there are two arms:

- **video without audio**: frames only (`--no-subtitles`);
- **video without audio + subtitles**: frames, with the film's subtitle lines added
  as timecoded text (the default).

Each film is first transcoded once into a small, fixed *reel* (default 1 fps, 288 px
high, no audio), so every question and every re-run sees exactly the same frames.
The prompt puts the reel first, then the subtitles, then the question, so vLLM's
prefix cache computes the film once per film rather than once per question. The run
sends one question first to fill the cache and only then sends the rest in parallel.

Some of what the model sees (pixel budget, Efficient Video Sampling rate) is fixed by
vLLM server flags, not by the request. The arm and its server flags are therefore
computed from one object (`arms.py`): `--print-serve-plan` prints the flags to start
the server with, and the run refuses to answer if the server was started with
different flags (the Slurm job records them; a hand-started server only gets a
warning).

## Inputs and outputs

| | Path |
|---|---|
| Reads | `data/video/<film-slug>.mp4` |
| Reads | Questions: `data/qa/answers/answers.jsonl` (or `--questions <file>`); subtitles: `data/index/<film-slug>/cues.json` (from `lfvqa align.build`) |
| Writes | `data/filmreel/<film-slug>/<fps>fps.<height>p.mp4`, e.g. `1fps.288p.mp4` |
| Writes | `data/runs/baseline-filmqa/<arm>/answers.jsonl`, where `<arm>` is `film.<fps>fps.<height>p.evs<rate>.<srt|silent>.<model>` |

The answers have the same format as the text baselines and are graded the same way:

```bash
lfvqa qa.claims --grade data/runs/baseline-filmqa/<arm>/answers.jsonl
```

## Commands

```bash
lfvqa filmqa.reel                                  # transcode every film in data/video/ (ffmpeg, CPU)
lfvqa filmqa.run --print-serve-plan                # the vLLM server this arm needs
lfvqa filmqa.run --film sinners-2025 --no-subtitles   # video without audio
lfvqa filmqa.run --film sinners-2025                  # video without audio + subtitles
```

Arm options: `--model` (default `qwen3-vl-30b-a3b`), `--fps`, `--height` (a multiple
of 32), `--evs` (default 0.85). Run options: `--base-url` (or `VLLM_BASE_URL`),
`--concurrency`, `--limit`, `--run-name`, `--print-arm-id`. On Slurm,
`slurm/baselines/filmqa.sbatch` takes the same arm arguments, starts a matching vLLM
server, builds the reels and answers (two 80 GB GPUs for the default model).

## Files

| File | Description |
|---|---|
| `reel.py` | `lfvqa filmqa.reel`: transcode a film into the low-fps, audio-free reel the model watches, and probe its frame count and resolution |
| `arms.py` | `FilmArm`: the arm's axes (model, reel, pruning rate, subtitles), its id, and the vLLM server flags it requires |
| `prompts.py` | The prompts and cache keys; fixes the order reel, subtitles, question |
| `run.py` | `lfvqa filmqa.run`: check the server and each reel's token budget, warm the prefix with one question, then answer the rest |
