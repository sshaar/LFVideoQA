"""``character_presence``: the one-key contract, all three realizations."""

import pytest

from lfvqa.experiments.tools import character_presence as cp
from lfvqa.experiments.tools.spec import Evidence, Range


def name_args(name="Annie", in_range=None):
    return cp.CharacterPresenceArgs(name=name, in_range=in_range)


def window_args(t0=100.0, t1=160.0):
    return cp.CharacterPresenceArgs(t_start=t0, t_end=t1)


SCENES = [
    {"t_start": 0.0, "t_end": 60.0, "characters": ["ANNIE", "SMOKE"]},
    {"t_start": 60.0, "t_end": 120.0, "characters": ["ANNIE"]},
    {"t_start": 300.0, "t_end": 400.0, "characters": ["ANNIE", "SAMMIE"]},
]


def scenes_in(t0, t1):
    return [s for s in SCENES if s["t_end"] > t0 and s["t_start"] < t1]


# --- contract ----------------------------------------------------------------

def test_exactly_one_key():
    with pytest.raises(ValueError, match="exactly one key"):
        cp.CharacterPresenceArgs(name="Annie", t_start=0.0, t_end=10.0)
    with pytest.raises(ValueError, match="exactly one key"):
        cp.CharacterPresenceArgs()


def test_window_cap_names_the_alternative():
    with pytest.raises(ValueError, match="ask by name"):
        cp.SPEC.validate(window_args(0.0, 500.0))
    cp.SPEC.validate(window_args(0.0, 120.0))
    cp.SPEC.validate(name_args())        # name queries have no span to cap


def test_spec_admits_read_class_with_a_waiver():
    # scene membership is read-class: the script lists everyone in the scene,
    # the camera shows a subset.
    assert cp.SPEC.reads(Evidence.read) and cp.SPEC.waiver


# --- name resolution ---------------------------------------------------------

def test_partial_names_resolve_when_unambiguous():
    known = ["SMOKE STACK", "Thelonious 'Monk' Ellison", "ANNIE"]
    assert cp.resolve_name("smoke", known) == "SMOKE STACK"
    assert cp.resolve_name("Monk", known) == "Thelonious 'Monk' Ellison"
    assert cp.resolve_name("annie", known) == "ANNIE"


def test_ambiguous_names_refuse_to_guess():
    known = ["Art Donaldson", "Art's Physiotherapist"]
    assert cp.resolve_name("Art", known) is None


def test_unknown_name_is_an_instructive_error_not_empty_ranges():
    with pytest.raises(ValueError, match="known characters include"):
        cp.from_scenes(SCENES, scenes_in, 400.0, name_args(name="Charlie"))


# --- gold: scene rosters -----------------------------------------------------

def test_gold_name_query_merges_adjacent_scenes():
    obs = cp.from_scenes(SCENES, scenes_in, 400.0, name_args())
    assert obs == {"ranges": [{"t_start": 0.0, "t_end": 120.0},
                              {"t_start": 300.0, "t_end": 400.0}]}


def test_gold_name_query_honours_in_range():
    obs = cp.from_scenes(SCENES, scenes_in, 400.0,
                         name_args(in_range=[Range(t_start=250, t_end=400)]))
    assert obs == {"ranges": [{"t_start": 300.0, "t_end": 400.0}]}


def test_gold_window_query_weights_members_by_overlap():
    obs = cp.from_scenes(SCENES, scenes_in, 400.0, window_args(40.0, 80.0))
    faces = {f["name_or_anon_id"]: f for f in obs["faces"]}
    assert faces["ANNIE"]["frac_visible"] == 1.0       # in both scenes
    assert faces["SMOKE"]["frac_visible"] == 0.5       # only the first 20s of 40
    assert all(f["face_size"] == 0.0 for f in obs["faces"])   # unknown, not tiny


def test_gold_empty_window_is_an_empty_faces_list():
    obs = cp.from_scenes(SCENES, scenes_in, 400.0, window_args(200.0, 250.0))
    assert obs == {"faces": []}


# --- regular: VLM + character bank -------------------------------------------

ROSTER = ["Annie", "Smoke", "Sammie Moore"]


def test_regular_accepts_only_roster_names():
    reply = "Annie\nSome Stranger\nsammie moore\nNONE"

    def ask(t0, t1, system, user, **kw):
        assert "Annie" in user and "Sammie Moore" in user   # roster in prompt
        return reply

    obs = cp.from_video(ask, ROSTER, window_args())
    names = [f["name_or_anon_id"] for f in obs["faces"]]
    assert names == ["Annie", "Sammie Moore"]              # stranger rejected
    assert all(f["frac_visible"] == 1.0 and f["face_size"] == 0.0
               for f in obs["faces"])


def test_regular_none_reply_is_an_empty_result_not_an_error():
    obs = cp.from_video(lambda *a, **k: "NONE", ROSTER, window_args())
    assert obs == {"faces": []}


def test_regular_without_a_bank_errors_with_the_fix():
    with pytest.raises(ValueError, match="characters.fetch"):
        cp.from_video(lambda *a, **k: "x", [], window_args())


# --- coarsening --------------------------------------------------------------

def test_ranges_coarsen_by_merging_closest_gaps_never_truncating():
    ranges = [(float(i * 10), float(i * 10 + 2)) for i in range(30)]
    out = cp.coarsen(ranges, limit=5)
    assert len(out) == 5
    assert out[0][0] == 0.0 and out[-1][1] == 292.0    # coverage kept exact


def test_an_ambiguous_name_says_so_and_names_the_candidates():
    # Fast smoke 2026-09-10: "Mary" -> "nobody named 'Mary' is known here; known
    # characters include: ... Mary Lamb ..." — a lie the agent could not act on.
    known = ["Paul Hunham", "Mary Lamb", "Mary's Sister Peggy"]
    assert cp.resolve_name("Mary", known) is None
    msg = str(cp.unknown_name_error("Mary", known))
    assert msg.startswith("'Mary' is ambiguous here")
    assert "'Mary Lamb'" in msg and "Peggy" in msg and "full name" in msg
    # a name that matches nothing keeps the old message
    assert str(cp.unknown_name_error("Zed", known)).startswith("nobody named 'Zed'")
