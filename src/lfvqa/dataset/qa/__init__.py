"""QA generation pipeline (REFACTOR_PLAN Phase 3, QA_DATAGEN_DESIGN §4).

Built first: the **extraction-quality gate** (:mod:`lfvqa.dataset.qa.integrity`). The pass2
belief store is the reward oracle for the whole downstream stack — gold answers,
rubrics, and the RL reward all read from it — so a defect there does not merely add
noise, it teaches the policy something false. Nothing generates QA from a film until
that film's records pass.
"""
