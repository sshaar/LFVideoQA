# `lfvqa.experiments.tools`: the agent's tools

The six tools the LF-VideoQA agent can call (paper §4.3). Each tool is one
module holding its contract (a `ToolSpec`: argument and observation models,
description shown to the agent, limits) and every realization of it, one per
tier. All timestamps are seconds from the start of the film.

| Tool | Call | Returns | `regular` | `fast` | `gold` (oracle) |
|---|---|---|---|---|---|
| `browse_timeline` | `(t_start?, t_end?)` | at most 12 described segments of the window (whole film if no window) | tool VLM over frames of the window | LLM summary of the window's 10 s captions | LLM summary of the window's screenplay text |
| `find_clips` | `(query, k=5, in_range?)` | scored time spans only, no text | SigLIP-2 text→clip embedding search | search over 10 s captions | BM25 over screenplay direction lines, timed by the alignment |
| `subtitle_search` | `(query, in_range?)` | up to 10 dialogue hits in time order, no speaker | BM25 over subtitle cues | BM25 over subtitle text on a 10 s grid | BM25 over screenplay dialogue, snapped to matching subtitle cues |
| `transcribe` | `(t_start, t_end)`, span ≤ 300 s | the subtitle lines in the window, no speaker | subtitle cues | subtitle cues | subtitle cues |
| `character_presence` | `(name)` or `(t_start, t_end)`, window ≤ 120 s | when a character is on screen, or who is on screen | face-track identity table | face-track identity table | scene casts from the screenplay |
| `vqa` | `(t_start, t_end, question)`, span ≤ 90 s | free-text answer about the span | tool VLM over the cut clip | LLM answer from the span's captions | LLM answer from the containing scene's screenplay text |

No tool returns who spoke a line; the agent has to work that out, for example
with `character_presence` at the line's timestamp. An unknown character name is
returned as an error that lists known names.

## Inputs and outputs

Tools read the per-film sources listed in [the experiments README](../README.md)
(`data/index/`, `data/captions/`, `data/identity/`, `data/embeddings/`,
`data/video/`, `data/scripts/`). The `regular` tier and the LLM-backed realizations
call the tool model at `LFVQA_TOOL_BASE_URL`. Observations are cached with
[`../../common/toolcache.py`](../../common/toolcache.py) under a key that includes
the tier, source, model and source version, so changing any of these never
replays a stale observation. Every observation is size-capped, and capped
observations are flagged `truncated`.

This package has no `lfvqa` stage; it is used through `lfvqa zeroshot` and
`lfvqa agent` (`--gran`, `--gran-override TOOL=GRAN`, `--drop-tool`).

## Modules

| File | Description |
|---|---|
| [`browse_timeline.py`](browse_timeline.py) | undirected description of a window; a wide window gives a coarse map, a narrow one a detailed view |
| [`find_clips.py`](find_clips.py) | visual retrieval: where in the film the query is most likely seen |
| [`subtitle_search.py`](subtitle_search.py) | lexical search over what is said |
| [`transcribe.py`](transcribe.py) | all dialogue in a window, with consecutive cues merged into lines |
| [`character_presence.py`](character_presence.py) | name → on-screen time ranges, or window → faces present (ranked by size) |
| [`vqa.py`](vqa.py) | a free-form question about a short span |
| [`spec.py`](spec.py) | `ToolSpec` (one tool's contract) and `Granularity` (`gold` / `regular` / `fast`) with the per-tool tier map |
| [`inventory.py`](inventory.py) | the list of all tool specs |
| [`host.py`](host.py) | `ToolHost`: loads each film's sources lazily and dispatches every (tool, tier) pair to its realization |
| [`base.py`](base.py) | `Tool`: validation, OpenAI function schema, provenance-aware caching, output caps |
| [`registry.py`](registry.py) | builds the tool set the agent is offered; a tool with no realization at its tier is left out |
| [`router.py`](router.py) | single entry point from the agent: enforces per-question limits, runs the call, returns a trail `Step` |
| [`caps.py`](caps.py) | per-field list caps and a global byte cap on observations |
| [`coerce.py`](coerce.py) | repairs arguments damaged by the tool-call parser (e.g. a list sent as a JSON string); never changes their meaning |
