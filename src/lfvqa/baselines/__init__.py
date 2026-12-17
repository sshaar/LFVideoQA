"""Part 2 — the non-agentic baseline.

The question this part answers: **how far does a flat text description of the
film get you?** Caption every shot, concatenate the captions into one
time-ordered transcript, and let a text model answer the same belief questions
from that transcript alone.

    video ──► shots.detect ──► shots.keyframes ──► captions.caption
                                                        │
                                        textqa.transcript (one text document)
                                                        │
                                        textqa.run ──► answers ──► textqa.score

It is the control the agent in ``lfvqa.experiments`` has to beat. The comparison is
only meaningful because both are scored by the same rubrics
(``lfvqa.dataset.qa.grading``) on the same questions.

Status: **interfaces and CLIs are wired; the perception bodies are not written.**
``detect_shots``, ``extract_keyframes``, ``caption_shot`` and ``answer_question``
raise :class:`NotImplementedError` with the exact contract each must satisfy.
Everything around them — schemas, path layout, resume, JSONL I/O, the transcript
builder, the CLIs and the Slurm templates — is real and runnable today. The repo
also ships no video: drop films in ``lfvqa.paths.VIDEO_DIR`` as ``<film>.mp4``.
"""
