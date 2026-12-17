"""Stage 1 — screenplay PDF to structured scenes.

    parse_pages          PDF page images -> raw per-page scene parse   (LLM, vision)
    combine              merge continuation scenes across page breaks  (pure Python)
    summarize_scenes     per-scene summaries + character descriptions  (LLM)
    resolve_characters   coreference-resolve the cast to one roster    (LLM)

``submit_jobs`` runs all four over a corpus on Slurm. Artifacts land in
``lfvqa.paths.script_dir(film, model)``; ``layout.ARTIFACTS`` names the files.
"""
