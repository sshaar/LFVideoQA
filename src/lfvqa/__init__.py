"""LFVideoQA: long-form theory-of-mind questions over feature films.

Three parts, each a subpackage:

``lfvqa.dataset``
    Build the corpus: parse screenplays, extract per-character beliefs, collect
    character banks, match subtitles to scripts, generate questions and answers.

``lfvqa.baselines``
    The non-agentic baselines: answer from a text transcript (screenplay,
    subtitles, captions) or from the whole film as video.

``lfvqa.experiments``
    The agent: a policy that calls perception tools to answer the same
    questions, at three tool granularities (regular, fast, oracle).

``lfvqa.metric``
    The evaluation metric: judge verdicts -> recall, precision, F1, contradiction.

``lfvqa.common`` holds what all three share (LLM clients, prompt rendering, cache,
Slurm submission); ``lfvqa.paths`` holds every filesystem location.

Everything runs from the repo root — see ``MANUAL.md``.
"""

__version__ = "0.2.0"
