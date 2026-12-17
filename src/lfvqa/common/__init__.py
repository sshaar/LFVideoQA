"""Shared machinery: everything more than one pipeline part needs.

``cache``     content-keyed JSON cache for LLM responses (resume for free)
``jinja``     prompt template rendering, StrictUndefined
``images``    image -> data URL, for vision prompting
``telemetry`` per-call token/cost accounting
``slurm``     generate + submit sbatch jobs from Python
``openai``    OpenAI client, structured-JSON pass runner, Batch API helpers
``qwen``      OpenAI-compatible client for a local vLLM Qwen server
"""
