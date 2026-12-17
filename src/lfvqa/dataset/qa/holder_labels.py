"""Display labels for holders whose pipeline key is not fit to publish.

``holder`` is a JOIN KEY, not a display string. ``ids.derive`` builds
``example_id`` from it and calls that derivation "Frozen: cache keys and
sidecars depend on it", and ``rubric.basis_for(film, q_type, holder, scene)``
looks the belief basis up by it — so renaming a holder in place does not clean
a label, it detaches the record from its evidence and drops it from
``claims.jsonl`` on the next rebuild.

So the label is additive. ``holder`` stays exactly as it is; ``holder_label``
is what a human, a viewer page, or an export should show.

Only entries where the raw key is BOTH unfit to publish AND already
contradicted by the question's own wording are listed here. Most descriptor
holders need no entry: ``THE FIRST MATE``, ``COLLEGE KID``,
``ORANGE-HAIRED CUSTOMER`` and the rest are ordinary referring expressions that
the questions and golds use verbatim.
"""
from __future__ import annotations

from typing import Optional

#: (film_id, HOLDER) -> the phrase that film's own questions/golds already use.
#: Sourced from the released question text, so the label and the prose agree.
LABELS = {
    # Racialised: the question and gold both say "the two girls"; the key does
    # not appear anywhere in the rendered example.
    ("no-hard-feelings-2023", "ASIAN GIRLS"): "the two girls",
    # Sexualised: the question and gold both say "Ted's companion".
    ("red-one-2024", "BIKINI GIRL"): "Ted's companion",
    # The question says "the blonde admirer".
    ("priscilla-2023", "HOLLYWOOD BLONDE"): "the blonde admirer",
    # The question is about the fight club's members, not "girls".
    ("bottoms-2023", "GIRLS"): "the fight club members",
    # The question says "the staff".
    ("blackberry-2023", "ENGINEERS"): "the engineering staff",
}


def label_for(film_id: str, holder: Optional[str]) -> str:
    """The publishable label for a holder — the raw key unless overridden."""
    if not holder:
        return ""
    return LABELS.get((film_id, holder.upper()), holder)
