"""Stage 2 — per-character belief timelines from a parsed screenplay.

    pass 0  roster        who is significant enough to get a timeline
    pass 1  canonical     what actually happens, scene by scene
    pass 2a first_order   what each character believes
    pass 2b meta          what each character believes *about others' beliefs*

``run`` does one film, ``run_corpus`` does many with a phase-major scheduler, and
``submit_jobs`` wraps either for Slurm. Artifacts land in
``lfvqa.paths.belief_dir(film, model)``.

This store is the reward oracle for everything downstream — gold answers, rubrics
and the RL reward all read from it — so a defect here is not one bad row, it is a
systematically wrong training signal.
"""
