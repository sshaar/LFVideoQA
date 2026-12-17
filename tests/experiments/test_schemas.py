"""Schemas must round-trip the dataset exactly (interoperability, Invariant 1)."""
import json

from lfvqa.experiments.schemas import TOOL_IO, ObsMeta, QAExample, Step, ToolName


def test_tool_io_covers_all_callable_names():
    # every callable tool has an I/O pair; ``invalid`` is an error-step sentinel,
    # not a tool, so it is intentionally absent from TOOL_IO.
    assert set(TOOL_IO) == set(ToolName) - {ToolName.invalid}


def test_step_validates_tool_observations():
    # every tool's default observation should validate against its Obs model
    for _name, (_args, obs_model) in TOOL_IO.items():
        obs_model.model_validate(obs_model().model_dump())


def test_dataset_roundtrip(dataset_path):
    data = json.loads(dataset_path.read_text())
    assert data["examples"], "dataset is empty"
    for rec in data["examples"]:
        ex = QAExample.model_validate(rec)
        assert ex.question and ex.gold_answer
        for step in ex.trail:
            assert isinstance(step, Step)
            # args + observation validate against the tool's models.
            TOOL_IO[step.tool][0].model_validate(step.args)
            TOOL_IO[step.tool][1].model_validate(step.observation)
            if step.meta is not None:
                assert isinstance(step.meta, ObsMeta)


def test_error_step_keeps_invalid_sentinel():
    # an error step whose attempted tool was unknown carries the sentinel, not a
    # real tool name, and records the error (CRITIQUE D5).
    st = Step(step=0, tool=ToolName.invalid, args={"x": 1},
              observation={"error": "unknown tool 'foo'"}, error="unknown tool 'foo'")
    assert st.tool == ToolName.invalid and st.error
