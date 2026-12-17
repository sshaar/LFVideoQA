# Screenplay parsing

Turns a screenplay PDF into structured scenes with summaries and a single,
coreference-resolved cast list (paper §3.1). Every later stage reads its final
output, `screenplay_resolved.json`.

Four steps, each writing into one run folder per (film, model):

1. **parse pages**: render each PDF page to an image and ask a vision-language
   model for the scenes on it (heading, location, time, characters, and the
   ordered dialogue and action lines).
2. **combine**: merge scenes that continue across a page break into one flat
   scene list (pure Python, no model call).
3. **summarize**: one summary per scene, and one description per raw character
   name.
4. **resolve**: group names that refer to the same character (chunked rounds,
   then a final merge), and rewrite the screenplay with canonical names.

## Inputs and outputs

- Reads: screenplay PDFs from `$LFVQA_PDF_DIR` (default
  `$LFVQA_CATALOG_DIR/downloaded_scripts`). Filenames are film slugs ending in the
  release year, e.g. `<title>-2025.pdf`. We do not distribute screenplays.
- Writes `data/scripts/<film>/<model>/`:

| File | Step |
|---|---|
| `parsed_image.json` | 1, raw per-page parse |
| `screenplay.json` | 2, flat scene list |
| `screenplay_summarized.json`, `characters_described.json` | 3 |
| `characters_resolved.json`, `screenplay_resolved.json` | 4, final |

## Commands

| Command | Module |
|---|---|
| `lfvqa parse.submit` | `submit_jobs.py`: write (and by default submit) a Slurm job running all four steps over a corpus |
| `lfvqa parse.pages` | `parse_pages.py`: step 1 |
| `lfvqa parse.combine` | `combine.py`: step 2 |
| `lfvqa parse.summarize` | `summarize_scenes.py`: step 3 |
| `lfvqa parse.resolve` | `resolve_characters.py`: step 4 |

```bash
# Whole corpus on Slurm, serving Qwen with vLLM inside the job, newest films first
lfvqa parse.submit --backend qwen --serve --order desc
lfvqa parse.submit --backend qwen --serve --year 2023-2025 --no-submit   # write the job only

# One film, step by step (OpenAI backend by default; --backend qwen for a local server)
lfvqa parse.pages     --pdfs path/to/<film>.pdf
lfvqa parse.combine   data/scripts/<film>/<model>/parsed_image.json
lfvqa parse.summarize data/scripts/<film>/<model>/screenplay.json
lfvqa parse.resolve   data/scripts/<film>/<model>/screenplay_summarized.json
```

`parse.submit` skips films whose output already exists (`--force` re-runs them);
`--from` / `--through` limit which steps run. `parse.pages` needs the `parsing`
extra (`pip install -e ".[parsing]"`) for PDF rendering.

## Files

| File | Description |
|---|---|
| `parse_pages.py` | Step 1: render PDF pages and parse each one with a vision-language model. |
| `combine.py` | Step 2: stitch continuation scenes across page breaks into `screenplay.json`. |
| `summarize_scenes.py` | Step 3 entry point: scene summaries and character descriptions. |
| `summarize.py` | Shared runners for the step 3 scene and character passes. |
| `resolve_characters.py` | Step 4: character coreference resolution and canonical renaming. |
| `character_context.py` | Per-character views of the screenplay (roster, scene text) shared by steps 3 and 4. |
| `submit_jobs.py` | Slurm launcher for the whole corpus, in release-year order, with optional in-job vLLM server. |
| `schemas.py` | Pydantic schemas for page parses, scenes and screenplays. |
| `layout.py` | Run-folder layout and artifact filenames. |
| `pdf_image_utils.py` | Render PDF pages to PNG (`pypdfium2`). |
| `pdf_utils.py` | Locate screenplay PDFs by script id. |
| `qwen_parsers.py` | Parse the Qwen backend's plain-text output back into the schemas. |
| `backend/` | The two model backends (`openai_backend.py`, `qwen_backend.py`) behind one interface (`base.py`). |
| `prompts/` | Jinja prompt templates for each step, one set per backend (`openai/`, `qwen/`). |
