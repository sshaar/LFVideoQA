# Oracle evidence (paper §5)

Does a model fail on LF-VideoQA because it cannot *find* the evidence in a
two-hour film, or because it cannot *reason* over it once found? This
experiment hands the answering model the evidence directly: the scenes each
question's rubric was verified against (the "cited scenes", stored per question
as `script_gate.scenes` in the claims records). Three settings:

| Setting | Context given to the model | Compared with |
|---|---|---|
| `cited_scenes_text` (A) | the cited scenes' screenplay text, in film order, rendered exactly as in the Screenplay baseline | Screenplay baseline (whole screenplay) |
| `verifier_view_text` (B) | the cited scenes in full plus a one-line summary of every other scene, in film order | Screenplay baseline |
| `cited_scenes_video` (C) | the frames of the film's 0.2 fps / 288p reel that fall inside the cited scenes, joined into one clip, with the subtitles of those scenes re-timed to the clip | whole-film video + subtitles baseline, and Screenplay |

Everything else (system prompt apart from the sentence that names the
document, decoding, answer post-processing, judge) is the same as in the
baseline each setting is compared with. Only scene ids are read from the
question record; no claim text or reference answer enters a prompt, and
`prep.py` checks this for every prompt.

## Inputs and outputs

- Reads: the questions and claims (`data/qa/claims/dataset.jsonl`,
  `data/qa/claims/claims.jsonl`), the parsed screenplays, the alignment index
  (`data/index/<film>/scenes.json`, subtitle cues) and, for setting C, the
  whole-film reels from `lfvqa filmqa.reel`.
- Writes, beside these scripts: `inputs/` (prompt statistics and the leak-check
  report), `runs/<setting>/<model>/answers.jsonl` and `failures.jsonl` (or
  `runs-smoke/` with `--smoke`), `judge/<name>/` (batch-judging state), and
  `results/` (JSON, Markdown and LaTeX tables) plus `verdicts/<arm>.jsonl`.
  Setting C's clips go to `data/filmreel/_evidence_given/`.

## Running it

There are no `lfvqa` stages here; run the scripts from the repo root. Each
answering step needs a vLLM server for the model, which the two sbatch jobs
start with the same flags as the baseline being compared with (both use
`slurm/_lib.sh`; adjust partition and environment names for your cluster).

```bash
python experiments/evidence_given/prep.py                       # build and leak-check every prompt, no model calls
python experiments/evidence_given/answer.py --setting cited_scenes_text \
    --model qwen3.6-35b-a3b --base-url http://127.0.0.1:8801/v1 --smoke
python experiments/evidence_given/video.py build --workers 16    # cut setting C's clips
python experiments/evidence_given/video.py answer --model qwen3.6-35b-a3b --base-url http://127.0.0.1:8001/v1
experiments/evidence_given/judge.sh <batch-name> experiments/evidence_given/runs/*/*/answers.jsonl
python experiments/evidence_given/score.py --models qwen3.6-35b-a3b qwen3.8-27b
```

`--smoke` restricts any step to a 55-question subset (5 per question type).
`answer.py` also takes `--concurrency`, `--runs DIR` and `--reverse` (a second
job working from the end of the list, sharing the response cache). `score.py`
takes `--settings` to score a subset of settings.

## Files

| File | Description |
|---|---|
| `evidence.py` | builds the per-question context and prompt for settings A and B; leak check; smoke subset |
| `prep.py` | builds every prompt offline, writes token statistics, fails on any leak or unresolved scene |
| `answer.py` | answers one text setting with a locally served model (same decoding as the Screenplay baseline) |
| `video.py` | setting C: `build` cuts the cited-scene clips and subtitles, `answer` runs the model on them |
| `run.sbatch` | Slurm job: serve `MODEL`, then answer each text setting in `SETTINGS` |
| `run_video.sbatch` | Slurm job: serve `MODEL` as the whole-film video baseline does, build clips, answer setting C |
| `judge.sh` | grades answer files with the paper's judge through the OpenAI Batch API (`lfvqa qa.batch`); needs an OpenAI key (set it in the script's `OPENAI_API_KEY` line) |
| `score.py` | scores each setting beside its baseline on the same questions, with film-clustered bootstrap CIs; reuses `tools/build_results_bundle.py` and `tools/results_lib.py` |
| `fstar.py` | F1\*: claim F1 set to 0 for answers whose factuality (share of statements supported by the screenplay, from `lfvqa.dataset.qa.factuality`) is below `--tau` (default 0.5); needs factuality-judge outputs |
| `fstar_table.py` | F1\* for every arm in the paper's results table (`--tau`); needs the results bundle from `tools/build_results_bundle.py` |
