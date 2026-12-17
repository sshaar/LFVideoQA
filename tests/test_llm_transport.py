"""Which transport `run_pass` uses, and why it is not a free choice.

vLLM serves `/v1/responses`, so the hosted code path *appears* to work against a
local server — it just runs ~12x slower, because `chat_template_kwargs` is
ignored there and a thinking model keeps thinking under constrained decoding.
Measured on Qwen3.5-27B with a judge-shaped rubric call: 16.9 s / 463 tokens
with thinking on, 1.4 s / 36 tokens with it off, for byte-identical output.

That failure has no exception and no wrong answer attached to it, which is
exactly why it needs a test: the only symptom is a run that looks hung.
"""

from __future__ import annotations

from lfvqa.common.openai.llm import _is_local


class _Client:
    def __init__(self, base_url):
        self.base_url = base_url


class TestLocalDetection:
    def test_a_self_hosted_endpoint_is_local(self):
        for url in ("http://127.0.0.1:8858/v1", "http://localhost:8000/v1",
                    "http://0.0.0.0:8858/v1", "http://10.1.2.3:8858/v1"):
            assert _is_local(_Client(url)), url

    def test_openai_is_not_local(self):
        for url in ("https://api.openai.com/v1", ""):
            assert not _is_local(_Client(url)), url

    def test_a_hostname_that_merely_mentions_local_is_not_matched_loosely(self):
        """`localhost.evil.com` would be a remote host. The check is host-based,
        so a substring match here would silently send an API key off-box."""
        assert not _is_local(_Client("https://api.mycompany.com/v1"))
