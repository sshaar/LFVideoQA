# `lfvqa.common`: shared machinery

Utilities used by more than one part of the pipeline (dataset, baselines,
agent): LLM clients for the OpenAI API and for a local vLLM server, the OpenAI
Batch API, a content-keyed response cache, prompt rendering, logging and Slurm
job generation. Nothing here is specific to one paper section, and this
directory provides no `lfvqa` stage of its own.

## Inputs and outputs

- **LLM response cache**: one JSON file per call under `.cache/` at the repo root
  (`LFVQA_CACHE_DIR`; see [`../paths.py`](../paths.py)). Keys are derived from
  prompt content (and, after `cache.set_active_model`, the model name), so a
  re-run replays answered calls instead of paying for them again. Tool
  observations from the agent are cached the same way by `toolcache.py`
  (disable with `LFVQA_NO_CACHE=1`).
- **Usage log**: `telemetry.py` appends one line of token counts per real API
  call. Set `LLM_USAGE_LOG` to a path to move it, or to `off` to disable it.
- **Credentials and endpoints**: `OPENAI_API_KEY` for the OpenAI client (read
  from the environment or a repo-root .env file copied from `.env.example`); `VLLM_BASE_URL` for a local
  vLLM server, default `http://localhost:8000/v1` (see the
  environment-variable table in [MANUAL.md](../../../MANUAL.md)).
- **Log level**: `LFVQA_LOG_LEVEL` (`INFO` by default, `DEBUG` for per-call tracing).

## Modules

| File | Description |
|---|---|
| [`cache.py`](cache.py) | JSON-file cache for LLM responses, keyed by prompt content and namespaced per model |
| [`toolcache.py`](toolcache.py) | content-addressed cache for agent tool observations |
| [`telemetry.py`](telemetry.py) | append-only token-usage log for API calls (cache hits are not logged) |
| [`concurrency.py`](concurrency.py) | `parallel_map`: order-preserving thread-pool fan-out with a progress bar |
| [`config.py`](config.py) | small YAML loader with `${VAR:-default}` interpolation and `defaults:` merging (used for `configs/`) |
| [`jinja.py`](jinja.py) | Jinja2 prompt renderer with `StrictUndefined` (a missing variable is an error) |
| [`jsonparse.py`](jsonparse.py) | lenient extraction of the first JSON object/array from model output |
| [`images.py`](images.py) | image bytes → data URL for vision prompts |
| [`logging.py`](logging.py) | `setup_logging` / `get_logger`: one consistent stderr format for every stage |
| [`slurm.py`](slurm.py) | build and submit sbatch scripts from Python (headers, vLLM serve-and-wait block, film/year filters) |
| [`openai/llm.py`](openai/llm.py) | OpenAI client and `run_pass`: one cached structured-JSON call (text or text + images) |
| [`openai/responses.py`](openai/responses.py) | shared `/v1/responses` request body used by both synchronous calls and batch requests |
| [`openai/batch.py`](openai/batch.py) | Batch API helpers: build, chunk, submit, poll, retry, download and merge results |
| [`openai/batch_cli.py`](openai/batch_cli.py) | generic `create` / `check` / `download` / `process` command-line skeleton that batch stages plug into |
| [`qwen/client.py`](qwen/client.py) | OpenAI-SDK client for a local vLLM server hosting a Qwen model, with the model card's sampling presets (thinking / instruct) and image messages |
