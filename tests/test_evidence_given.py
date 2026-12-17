"""experiments/evidence_given: scene rendering matches the Screenplay arm, and
the leak check fires on rubric text."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "evidence_given"))

FILM = "a-haunting-in-venice-2023"


def _have_film():
    from lfvqa import paths
    return (paths.script_dir(FILM) / "screenplay_resolved.json").exists()


@pytest.mark.skipif(not _have_film(), reason="screenplay data not present")
def test_scene_lines_reproduce_render_script():
    import evidence as E
    from lfvqa.baselines.textqa import transcript
    lines = [transcript.SCRIPT_HEADER, ""]
    for _, sc in E.film_scenes(FILM):
        lines += E.scene_lines(sc) + [""]
    assert "\n".join(lines) == transcript.render_script(FILM)


def test_header_differs_only_in_first_sentence():
    import evidence as E
    from lfvqa.baselines.textqa import transcript
    tail = transcript.SCRIPT_HEADER.split(". ", 1)[1]
    for h in E.HEADERS.values():
        assert h.endswith(tail)


def test_leak_check_fires():
    import evidence as E
    rec = {"claims": [{"claim": "The children expect further festivities at the party."}],
           "gold_answer": "At the palazzo, the children expect further festivities and gifts."}
    assert E.leak_check(rec, "blah THE children expect further festivities, at the party! blah", allow_source=False)
    assert not E.leak_check(rec, "The children play in the hall.", allow_source=False)
