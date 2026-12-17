# `lfvqa.experiments.agent`: the agent loop and model client

The loop that drives the LF-VideoQA agent (paper §4.3): the model reads the
question and the tool list, then repeats *think → call one tool → read the
observation* until it answers or its tool budget is spent.

How one question runs (`VideoAgent.run` in [`loop.py`](loop.py)):

1. The system prompt is [`prompts/system.txt`](prompts/system.txt) plus the
   live tool list and limits. The user turn is the film id and the question.
2. Each turn the model either calls a tool or gives a final answer. Calls are
   executed by the environment ([`../env.py`](../env.py)) through the tool
   router; each executed or failed call costs one unit of budget (default 16),
   and `browse_timeline` is limited to 6 calls per question. Before each
   decision the model is told how many calls it has left.
3. When the budget is spent the tools are removed and the model is asked for
   its answer (with one retry if the reply is not an answer).
4. The model's final reply (an answer plus its supporting evidence) is kept as
   `long_answer`; a second call with only the question and that reply, and no
   trail, rewrites it into a short answer of at most about 90 words. The short
   answer is the one that is graded.

The model's native reasoning, when thinking mode is on (`lfvqa zeroshot
--thinking`), is recorded on each step but not fed back into later turns.

## Inputs and outputs

- Model endpoint: an OpenAI-compatible vLLM server with tool calling, at
  `LFVQA_MAIN_BASE_URL` (model name `LFVQA_MAIN_MODEL`, key `LFVQA_MAIN_API_KEY`,
  default `EMPTY`). `lfvqa zeroshot --policy-base-url / --policy-model` set the same.
- Output: a `Rollout` record ([`../schemas.py`](../schemas.py)): the trail of
  steps, the answer, the stop reason and model metadata. `lfvqa zeroshot`
  writes these to `rollouts.jsonl`; `lfvqa agent --out FILE` writes one.

No `lfvqa` stage lives here; the loop is run by `lfvqa agent`, `lfvqa zeroshot`
and `lfvqa eval` (see [the experiments README](../README.md)), for example:

```bash
export LFVQA_MAIN_BASE_URL=http://<host>:8000/v1
lfvqa agent --film sinners-2025 --question "..." --gran fast --max-steps 16
```

## Modules

| File | Description |
|---|---|
| [`loop.py`](loop.py) | `VideoAgent`: asks the client for each turn, steps the environment, forces and shortens the final answer |
| [`client.py`](client.py) | `OpenAIToolsClient`: formats the trail as chat messages, sends them with the tool schemas, parses the reply into a tool call or an answer; also the forced-answer and answer-shortening prompts |
| [`model.py`](model.py) | `MainModel` / `GenerationParams`: HTTP client for the vLLM server with Qwen's thinking and instruct sampling presets |
| [`messages.py`](messages.py) | turns a trail into the chat conversation: system prompt from the live tool list, remaining-budget line, caps on replayed thoughts, truncation notes |
| [`session.py`](session.py) | `RolloutSession`: per-question state (film, tool-call budget, `browse_timeline` count) |
| [`prompts/system.txt`](prompts/system.txt) | the agent's system prompt (tool-use guidance and answer format) |
