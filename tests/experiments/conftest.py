"""Shared test setup: expose the v2-inventory fixture.

The shipped ``sinners-2025_qa_examples.json`` is the F1-fabricated data written in
the *retired* 9-tool inventory; it is regenerated against real Tier-0 tools in
REFACTOR_PLAN Phase 3. Until then the schema/convert tests exercise the
interoperability invariant against a small hand-authored fixture in the current
Decision-8 inventory (``tests/fixtures/qa_v2/``)."""
from pathlib import Path

import pytest

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "qa_v2"
_DATASET = FIXTURE_DIR / "sinners-2025_qa_examples.json"


@pytest.fixture
def dataset_path() -> Path:
    if not _DATASET.exists():
        pytest.skip(f"v2 fixture not found at {_DATASET}")
    return _DATASET


@pytest.fixture
def v2_examples():
    """The v2 fixture loaded as QAExample objects."""
    from lfvqa.experiments.data.dataset import load_dataset
    return load_dataset(FIXTURE_DIR)


class FakeHost:
    """Duck-typed ToolHost serving canned observations — no sources, no models.

    Lets env/agent/router tests exercise the full dispatch path (validation,
    caps, ObsMeta stamping, budget accounting) without a film on disk.
    """

    def __init__(self, obs_by_tool=None, gran="fast", source="fake"):
        self.obs_by_tool = obs_by_tool or {}
        self.gran = gran
        self.source = source

    def implemented(self, tool) -> bool:
        return True

    def provenance(self, tool, film_id):
        return self.gran, self.source, "m", "v1"

    def handle(self, tool, film_id, args):
        return self.obs_by_tool.get(tool, {})


def fake_router(obs_by_tool=None, enabled=None, **kw):
    from lfvqa.experiments.tools.registry import build_tools
    from lfvqa.experiments.tools.router import ToolRouter

    return ToolRouter(tools=build_tools(FakeHost(obs_by_tool, **kw),
                                        enabled=enabled),
                      use_cache=False)
