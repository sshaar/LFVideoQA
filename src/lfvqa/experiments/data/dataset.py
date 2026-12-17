"""Load the (question, answer, trail) QA dataset.

Reads the JSON files produced by the Code repo's QA generator
(``data/qa/*_qa_examples.json``) into ``QAExample``
objects. Provides film-disjoint splits (no film appears in two splits — the unit
of generalization is the unseen movie).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from lfvqa.paths import QA_DIR
from lfvqa.experiments.schemas import QAExample


def load_film_examples(path: Path) -> List[QAExample]:
    data = json.loads(Path(path).read_text())
    film_id = data.get("film_id", Path(path).stem.replace("_qa_examples", ""))
    out = []
    for rec in data.get("examples", []):
        rec.setdefault("film_id", film_id)
        out.append(QAExample.model_validate(rec))
    return out


def load_dataset(dataset_dir: Path = QA_DIR) -> List[QAExample]:
    examples: List[QAExample] = []
    for p in sorted(Path(dataset_dir).glob("*_qa_examples.json")):
        examples.extend(load_film_examples(p))
    return examples


def by_film(examples: Iterable[QAExample]) -> Dict[str, List[QAExample]]:
    out: Dict[str, List[QAExample]] = {}
    for ex in examples:
        out.setdefault(ex.film_id, []).append(ex)
    return out


def split_by_film(
    examples: List[QAExample],
    val_films: Optional[List[str]] = None,
    test_films: Optional[List[str]] = None,
) -> Dict[str, List[QAExample]]:
    """Film-disjoint splits. Films not named in ``val_films`` / ``test_films``
    go to the remaining split."""
    val_films = set(val_films or [])
    test_films = set(test_films or [])
    splits: Dict[str, List[QAExample]] = {"train": [], "val": [], "test": []}
    for ex in examples:
        if ex.film_id in test_films:
            splits["test"].append(ex)
        elif ex.film_id in val_films:
            splits["val"].append(ex)
        else:
            splits["train"].append(ex)
    return splits
