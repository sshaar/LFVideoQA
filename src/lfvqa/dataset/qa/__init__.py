"""QA generation pipeline.

It starts with the **extraction-quality gate** (:mod:`lfvqa.dataset.qa.integrity`). Gold
answers and their claim sets are read from the pass2 belief store, so a defect there
does not merely add noise, it makes the benchmark assert something false. Nothing
generates QA from a film until that film's records pass.
"""
