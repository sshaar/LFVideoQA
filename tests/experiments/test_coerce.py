"""Transport repair: what gets fixed, and what must keep failing.

The line these guard is the one that decides whether a zero-shot number measures
the policy or the serialization stack. 79% of the first sweep's failed calls were
the XML tool parser handing back a JSON string; none of them were the policy
misusing a tool.
"""
import pytest

from lfvqa.experiments.schemas import (
    FindClipsArgs, SubtitleSearchArgs, TranscribeArgs, VqaArgs,
)
from lfvqa.experiments.tools.coerce import coerce_args
from lfvqa.experiments.tools.registry import build_tools
from lfvqa.experiments.schemas import ToolName


class _FakeHost:
    def implemented(self, tool):
        return True

    def provenance(self, tool, film_id):
        return "fast", "fake", "m", "v1"

    def handle(self, tool, film_id, args):
        return {}

RANGE = [{"t_start": 10.0, "t_end": 20.0}]


# --- transport damage, repaired ----------------------------------------------

def test_json_string_from_the_xml_parser_is_parsed():
    got = coerce_args(FindClipsArgs, {"query": "q", "in_range": '[{"t_start": 10, "t_end": 20}]'})
    assert got["in_range"] == [{"t_start": 10, "t_end": 20}]


def test_single_object_becomes_a_one_element_list():
    got = coerce_args(SubtitleSearchArgs, {"query": "q", "in_range": '{"t_start": 10, "t_end": 20}'})
    assert got["in_range"] == [{"t_start": 10, "t_end": 20}]


def test_bare_number_pair_becomes_a_span():
    got = coerce_args(FindClipsArgs, {"query": "q", "in_range": "[4700, 5400]"})
    assert got["in_range"] == [{"t_start": 4700.0, "t_end": 5400.0}]


def test_pair_is_ordered_even_if_the_model_reversed_it():
    got = coerce_args(FindClipsArgs, {"query": "q", "in_range": [90, 30]})
    assert got["in_range"] == [{"t_start": 30.0, "t_end": 90.0}]


def test_argument_wrapped_in_its_own_name_is_unwrapped():
    got = coerce_args(SubtitleSearchArgs,
                      {"query": "q", "in_range": '{"in_range": [{"t_start": 5270.0, "t_end": 6630.0}]}'})
    assert got["in_range"] == [{"t_start": 5270.0, "t_end": 6630.0}]


def test_a_well_formed_call_is_returned_unchanged():
    args = {"query": "q", "k": 5, "in_range": RANGE}
    assert coerce_args(FindClipsArgs, args) == args


def test_free_text_is_never_parsed_as_json():
    # A query that happens to look like JSON is still a query.
    args = {"query": "[the bracket scene]", "k": 3}
    assert coerce_args(FindClipsArgs, args)["query"] == "[the bracket scene]"


def test_unparseable_string_is_left_for_the_validator_to_reject():
    got = coerce_args(FindClipsArgs, {"query": "q", "in_range": "{not json"})
    assert got["in_range"] == "{not json"


# --- semantic errors, NOT repaired -------------------------------------------

@pytest.mark.parametrize("tool,args", [
    (ToolName.transcribe, {"t_start": 4100, "t_end": 4920}),          # span > 10s
    (ToolName.vqa, {"t_start": 0, "t_end": 500, "question": "?"}),    # clip > 90s
    (ToolName.character_presence, {"t_start": 0, "t_end": 900}),      # window > 120s
])
def test_span_caps_still_fail(tool, args):
    # These are the agent misusing a tool it was told the limits of. Repairing them
    # would train a policy that never learns them and reward calls a deployed
    # system would reject.
    with pytest.raises(ValueError):
        build_tools(_FakeHost(), enabled=[tool.value])[tool].validate_args(args)


def test_repair_happens_before_validation_end_to_end():
    tool = build_tools(_FakeHost(), enabled=["find_clips"])[ToolName.find_clips]
    v = tool.validate_args({"query": "q", "in_range": "[4700, 5400]"})
    assert v.in_range[0].t_start == 4700.0
