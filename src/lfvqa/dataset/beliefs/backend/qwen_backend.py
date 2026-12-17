"""Qwen (vLLM) natural-language backend.

The mirror image of ``openai_backend.py``: instead of structured JSON output,
every operation prompts a local vLLM Qwen server in natural language (prompts in
``prompts/qwen/*.jinja``, each ``*_system`` defining a strict regex-friendly
PLAIN-TEXT format), strips the ``<think>`` trace, regex-parses the prose
(``qwen_parsers.py``), and assembles the SAME schema objects the OpenAI backend
returns. The ops that are one structured call there are 2-3 focused NL calls here:

  canonical_scene     summary call -> events call
  first_order_update  presence -> beliefs -> emotional (chained; each sees the last)
  meta_belief_update  first_order_about_d / about_self / about_third_party (disjoint)

Prior-scene context is threaded as a COMPACT belief state (current beliefs +
active false beliefs + emotion) plus the last 1-2 scenes in full
(``rendering.render_belief_state`` / ``render_meta_state``) — not the whole
per-scene log, which grew unboundedly and is too long for a 27B model.

Caching: the RAW model text (thinking + answer) is stored under each call's
``cache_key`` as ``{"text": ...}``. ``set_active_model(model)`` namespaces every
Qwen cache entry by model so they never collide with the OpenAI backend's
unprefixed keys.
"""

from __future__ import annotations

import os
import re
import threading
from dataclasses import replace
from pathlib import Path

from openai import BadRequestError

from lfvqa.common.cache import get_cached_response, save_to_cache, set_active_model
from lfvqa.common.jinja import make_renderer
from lfvqa.common.qwen.client import DEFAULT_BASE_URL, GenerationParams, VLLMClient

from lfvqa.common.concurrency import parallel_map
from lfvqa.common.logging import get_logger
from ..schemas import (
    CanonicalEvent, CanonicalTimeline, FirstOrderTimeline,
    FirstOrderUpdate, Inference, MetaBelief, MetaBeliefTimeline, MetaBeliefUpdate,
    Revision, Scene, ToldProposition,
)
from ..screenplay import render_scene, scene_context
from ..rendering import (
    belief_tag_map, render_belief_state, render_canonical_events,
    render_first_order_update, render_meta_state, resolve_belief_tag,
)
from .. import qwen_parsers as qp

log = get_logger("qwen.backend")

_PROMPTS = Path(__file__).resolve().parent.parent / "prompts" / "qwen"
_render = make_renderer(_PROMPTS)

# Static system prompts (no template vars; the *_system files {% include %} their
# shared preamble partial).
SYS = {name: _render(name) for name in (
    "pass1_summary_system", "pass1_events_system",
    "pass2a_call1_system", "pass2a_call2_system", "pass2a_call3_system",
    "pass2b_system", "pass2b_gate_system",
    "pass0_salience_system", "pass0_identity_system",
    "passV_verify_system",
)}

# Pass 2a v5 template set. It lives in its own self-contained directory so each
# template's ``{% include %}`` of the shared preamble/body resolves WITHIN v5/
# (FileSystemLoader roots at the renderer's dir). v5/ starts as a verbatim copy of
# the root (=v4) 2a templates; prompt edits land ONLY under v5/, leaving the v4 set
# byte-identical so already-cached scenes replay exactly (see PASS2A_V5_PLAN.md).
_render_v5 = make_renderer(_PROMPTS / "v5")
SYS_V5 = {name: _render_v5(name) for name in (
    "pass2a_call1_system", "pass2a_call2_system", "pass2a_call3_system",
    "pass2a_consolidate_system")}

# Targets modeled per Pass 2b call. The bounded target set is chunked into groups
# of this size — small enough that the 27B holds each mind clearly, large enough
# to amortize call overhead. Tunable knob (5-8 is the sweet spot).
META_GROUP_SIZE = 6

# How many of a (character, scene)'s groups to run at once. The groups are fully
# independent — each reads the same ``base`` plus its own target list, and nothing
# threads between them — so serializing them only ever added latency. That cost is
# invisible mid-run (the in-flight semaphore is already saturated by other chains)
# and dominant at the END of 2b, where a handful of long chains are the only work
# left: a lead with 19 targets is 4 groups, and 4 sequential ~3.5k-token thinking
# calls is ~15-20 min for ONE scene on a GPU that is no longer full.
# 4 covers the observed worst case (max 19 targets -> 4 groups); the backend's
# global ``_sem`` remains the real cap on server load, so this only decides how
# many threads may queue for it. Set to 1 to restore the old sequential walk.
_META_GROUP_CONCURRENCY = int(os.environ.get("BELIEF_META_GROUP_CONCURRENCY", "4"))

# Warn (don't fail) when a prompt is very long, so it's easy to spot which units
# blow up the context. WORD count (whitespace split) is a cheap proxy for tokens —
# a real tokenizer would add per-call overhead. Override with the env var.
_PROMPT_WORD_LIMIT = int(os.environ.get("BELIEF_PROMPT_WORD_LIMIT", "10000"))

# Salvaging a truncated thinking call. When a reasoning call spends its entire budget
# inside <think> and never writes an answer, `strip_thinking` yields "" and the unit is
# lost. Empty answers are deliberately never cached (see `_generate`), so EVERY resume
# re-sends the same prompt and truncates the same way — ~12k tokens of decode, ~10 min
# at the 2b tail's per-stream rate, for nothing, forever. Raising the budget is not an
# escape: `_prefit_max_tokens` clamps it to the context window, which leaves only a few
# thousand tokens of headroom over the current cap.
#
# The reasoning that WOULD have produced the answer is sitting in the truncated trace.
# So rather than re-thinking, we hand the trace back to the model in a no-think
# extractive call and ask only for the conclusion — a few hundred output tokens instead
# of a whole second thinking pass. Set BELIEF_SALVAGE_TRUNCATED=0 for the old behavior.
_SALVAGE_ON = os.environ.get(
    "BELIEF_SALVAGE_TRUNCATED", "1") not in ("0", "false", "False", "")
_SALVAGE_MAX_TOKENS = int(os.environ.get("BELIEF_SALVAGE_MAX_TOKENS", "2048"))
# Below this many tokens of room there isn't space for a usable answer, so we don't
# spend a call finding that out.
_SALVAGE_MIN_ROOM = 256
_SALVAGE_INSTRUCTION = (
    "[INSTRUCTION] Your previous attempt ran out of output budget while it was still "
    "reasoning, so it never wrote an answer. The reasoning above is your own and is "
    "sound — do NOT redo it and do NOT reason further. Using it, output ONLY the final "
    "answer now, in exactly the format the system prompt requires, with no preamble "
    "and no explanation.")


# vLLM rejects a request whose ``input_tokens + max_tokens > max_model_len`` with a
# 400 BEFORE generating anything, reporting the exact numbers, e.g.:
#   "You passed 5617 input tokens and requested 16384 output tokens. However, the
#    model's context length is only 22000 tokens, resulting in a maximum input
#    length of 5616 tokens."
# A long prompt against a generous thinking budget therefore loses the WHOLE unit —
# and, since a failed call isn't cached, fails identically on every resume (this is
# what produced the repeated 5617-token 400s and killed entire movies in Pass 1).
# We parse the reported numbers and retry once with a fitted budget.
_OVERFLOW_RE = re.compile(
    r"passed\s+(\d+)\s+input tokens.*?context length is only\s+(\d+)\s+tokens",
    re.IGNORECASE | re.DOTALL)
_OVERFLOW_MARGIN = 64  # slack below the hard ceiling so the refit can't re-overflow

# Server context length (max_model_len). Used to PRE-FIT the generation budget
# before sending, so a large-input late-scene call never trips the context-400 in
# the first place (see `_prefit_max_tokens`). `_chat_fit` stays as the reactive
# fallback for the rare estimate miss. Override to match the deployed vLLM server.
_CTX_LEN = int(os.environ.get("BELIEF_CTX_LEN", "22000"))
# Chars-per-token for the cheap input-size estimate. Deliberately LOW (English
# prose with structured labels runs ~3.5-3.8) so the estimate OVER-counts tokens
# and the pre-fit errs toward a slightly smaller budget — it can never under-fit
# and re-overflow. Tunable, but there is no reason to unless the tokenizer changes.
_CHARS_PER_TOKEN = float(os.environ.get("BELIEF_CHARS_PER_TOKEN", "3.2"))


def _fit_max_tokens(message: str) -> int | None:
    """A context-overflow 400 message → a ``max_tokens`` that fits, or None if the
    message isn't a recognizable overflow (then the caller re-raises)."""
    m = _OVERFLOW_RE.search(message)
    if not m:
        return None
    input_tokens, context_len = int(m.group(1)), int(m.group(2))
    fitted = context_len - input_tokens - _OVERFLOW_MARGIN
    return fitted if fitted > 0 else None


def _prefit_max_tokens(system: str, user: str, want: int) -> int:
    """Shrink the generation budget up-front so ``input + output`` can't exceed the
    context window — the proactive twin of ``_chat_fit``'s reactive retry.

    Before this, every late-scene Pass 2a Call 2 (input ~6-7k tokens against a
    16384 budget in a 22000-token context) tripped a context-400 and paid a wasted
    round trip before ``_chat_fit`` refit it. Estimating the input up front and
    capping ``max_tokens`` to what fits removes that round trip entirely. The
    estimate intentionally over-counts tokens (`_CHARS_PER_TOKEN` is low), so the
    fitted budget stays safely under the ceiling; `_chat_fit` still backs us up if
    the estimate ever misses. Returns ``want`` unchanged when it already fits — so
    short-input calls keep the full thinking budget (this never truncates the 2a
    reasoning, whose observed max is ~11k, nor 2b's ~12k, given typical inputs)."""
    est_input = int((len(system) + len(user)) / _CHARS_PER_TOKEN)
    fitted = _CTX_LEN - est_input - _OVERFLOW_MARGIN
    return want if fitted >= want else max(fitted, 1)


def _warn_if_long_prompt(system: str, user: str, cache_key: str) -> None:
    """Log a warning if system+user exceeds the word limit. Reports the unit
    (movie / pass / character / scene from the cache_key) but NOT the prompt text."""
    words = len(system.split()) + len(user.split())
    if words <= _PROMPT_WORD_LIMIT:
        return
    # cache_key shape: "[movie]:[pass-namespace]:char:scene[:group]" (rest varies
    # by pass — film-level for Pass 0, scene-only for Pass 1).
    m = re.match(r"\[(?P<movie>.*?)\]:\[(?P<pass>.*?)\](?::(?P<rest>.*))?$", cache_key)
    if m:
        log.warning("LONG PROMPT: %d words (limit %d) — movie=%s | pass=%s | "
                    "inputs=%s (prompt not shown)", words, _PROMPT_WORD_LIMIT,
                    m.group("movie"), m.group("pass"), m.group("rest") or "(film-level)")
    else:
        log.warning("LONG PROMPT: %d words (limit %d) — key=%s (prompt not shown)",
                    words, _PROMPT_WORD_LIMIT, cache_key)

# Cache namespaces. "v3" invalidates the v2 (legacy-structure) entries where the
# call changed: Pass 2a calls 1/3 now run no-think, and Pass 2b is ONE unified
# per-group call instead of three per-type calls. Pass 1 events is unchanged (v2);
# the Pass 1 summary call is now a rarely-hit fallback (the upstream summary is
# reused), so its namespace stays v2.
_NS_SUMMARY = "Pass1 Scene Summary (qwen NL v2)"
_NS_EVENTS = "Pass1 Scene Events (qwen NL v2)"
_NS_2A = {  # call label -> namespace (v4: belief state now carries [Bk]/[Fk] tags)
    1: "Pass2a Call1 Presence+Witnessed (qwen NL v4)",
    2: "Pass2a Call2 Told+Inferred+FalseBeliefs+Revisions (qwen NL v4)",
    3: "Pass2a Call3 Emotional (qwen NL v4)",
}
# v5: leaner belief state (consolidated checkpoints) + tightened Call-2 prompt. A
# separate namespace so v5 calls never collide with the ~50%-cached v4 corpus; a
# movie replays its v4-cached prefix, then flips to v5 at its first uncached scene
# (the seam — see run_pass2a). Bumping all three together mirrors the v3->v4 bump:
# Calls 1/3 share the body/belief-state that Call 2 and consolidation reshape.
_NS_2A_V5 = {
    1: "Pass2a Call1 Presence+Witnessed (qwen NL v5)",
    2: "Pass2a Call2 Told+Inferred+FalseBeliefs+Revisions (qwen NL v5)",
    3: "Pass2a Call3 Emotional (qwen NL v5)",
}
# Which templates/namespaces a given prompt_version uses. Keyed off the version
# string threaded down from the runner's seam logic.
_V2A = {
    "v4": (_render, SYS, _NS_2A),
    "v5": (_render_v5, SYS_V5, _NS_2A_V5),
}
# Belief consolidation ("GC"), v5-only: periodically rewrites an overgrown belief
# list into <=40 deduped, contradiction-resolved items so the state stops growing
# with film length. Its own namespace (own cache key) so it replays for free.
_NS_2A_GC = "Pass2a BeliefGC (qwen NL v5)"
_NS_2B = "Pass2b Meta-beliefs grouped all-types (qwen NL v3)"
# Cheap no-think pre-filter that decides whether a 2b group is worth the expensive
# thinking call. Its OWN namespace/cache key, disjoint from _NS_2B, so it never
# touches (or invalidates) an already-computed meta-belief answer and resumed runs
# replay the gate decision for free. See ``QwenBackend._meta_gate``.
_NS_2B_GATE = "Pass2b Gate has-new (qwen NL v1)"
_NS_0_SALIENCE = "Pass0 Roster Salience (qwen NL v3)"
_NS_0_IDENTITY = "Pass0 Identity Repair (qwen NL v3)"
_NS_V = "PassV Verify Meta-beliefs (qwen NL v3)"


def _has_cached_text(cache_key: str) -> bool:
    """True iff a NON-EMPTY answer is already cached under ``cache_key``.

    Reads the same model-namespaced entry ``_generate`` would, so the two agree on
    what counts as "already computed". Used by Pass 2b to guarantee an existing
    cached answer is reused verbatim and the (new) gate never runs for it — the gate
    can only ever gate a call that would otherwise be a fresh, uncached computation.
    """
    cached = get_cached_response(cache_key)
    return isinstance(cached, dict) and bool(cached.get("text") or cached.get("raw"))


class QwenBackend:
    """Natural-language vLLM backend. See module docstring."""

    name = "qwen"

    def __init__(self, model: str, max_tokens: int = 16384,
                 max_inflight: int | None = None):
        self.model = model
        self._client = VLLMClient(model=model)
        # Global in-flight cap shared across ALL callers of this backend instance —
        # the corpus runner runs many movies concurrently against one client, so
        # this (not per-movie concurrency) is what bounds total requests to the
        # vLLM server's capacity. None = unbounded (single-movie runs).
        self._sem = threading.BoundedSemaphore(max_inflight) if max_inflight else None
        # `max_tokens` is the THINKING budget — the dominant runtime cost, since the
        # reasoning calls (2a-call2, 2b, identity, verify) generate a long <think>
        # trace up toward this cap. Lower it to trade some reasoning depth for speed;
        # watch for "hit max_tokens cap" / "ALL thinking" warnings (truncation).
        self._params = GenerationParams(max_tokens=max_tokens)  # thinking-mode preset
        # No-think preset for mechanical, format-bound calls (presence, emotional
        # phrase, roster salience): direct answers, no <think> trace — avoids the
        # "all-thinking, empty answer" failure and saves tokens. These emit short,
        # bounded output and stop on their own, so they get a much tighter ceiling
        # (a pure runaway guard, no quality cost) regardless of the thinking budget.
        self._instruct_params = GenerationParams.instruct(max_tokens=min(max_tokens, 2048))
        # Belief-consolidation (v5 GC) preset: no-think, mechanical rewrite; a ~40-item
        # list needs more room than the 2048 instruct cap, so give it 4096.
        self._gc_params = GenerationParams.instruct(max_tokens=4096)
        # Dedicated Pass 2b thinking budget (#1). Measured 2b <think> traces are much
        # shorter than the shared 16384 budget (median ~4.6k tokens, p90 ~7.2k) and
        # never hit that cap, so 16384 is pure headroom for a runaway tail that stalls
        # the serial per-character chain. A tighter cap bounds that tail. This changes
        # only max_tokens, which is NOT part of the cache key, so every already-cached
        # 2b answer still replays byte-for-byte. NOTE: lowering the cap does not shorten
        # a call that stops on its own — it truncates the tail that would exceed it
        # (a truncated answer strips to empty and is NOT cached, so it recomputes next
        # run). Default 8192 covers ~p90; if the "hit max_tokens cap" warning fires on
        # many 2b calls, raise BELIEF_META_MAX_TOKENS.
        meta_cap = int(os.environ.get("BELIEF_META_MAX_TOKENS", str(min(max_tokens, 8192))))
        self._2b_params = GenerationParams(max_tokens=meta_cap)  # thinking preset, tighter cap
        # No-think GATE preset (#2): a one-word YES/NO pre-filter that decides whether a
        # 2b group is worth its expensive thinking call. Tiny output ceiling.
        self._gate_params = GenerationParams.instruct(max_tokens=256)
        # Gate on by default; BELIEF_META_GATE=0 disables it (A/B: every group takes the
        # full thinking call, as before). Disabling the gate changes NEITHER cache key,
        # so it is purely a compute decision — cached answers replay identically either way.
        self._meta_gate_on = os.environ.get("BELIEF_META_GATE", "1") not in ("0", "false", "False", "")
        # Harvested <think> traces from the inferential calls (Pass 2a beliefs,
        # Pass 2b meta-beliefs), keyed "film|pass|char|sid[|group]". The runner pops
        # them per film into rationale.json — candidate seeds for QA reasoning traces.
        # Captured from the raw text on BOTH cache hit and miss, so resumed runs keep
        # their rationale.
        self._rationale: dict[str, str] = {}
        self._rationale_lock = threading.Lock()
        base_url = os.environ.get("VLLM_BASE_URL", DEFAULT_BASE_URL)
        api_key = os.environ.get("VLLM_API_KEY", "EMPTY")
        log.info("QwenBackend ready: model=%s base_url=%s api_key=%s max_tokens=%d "
                 "| 2b: meta_max_tokens=%d gate=%s",
                 model, base_url,
                 "EMPTY (default)" if api_key == "EMPTY" else "<set>", max_tokens,
                 meta_cap, "on" if self._meta_gate_on else "off")
        set_active_model(model)

    # ---- internal: cache-aware single chat call returning post-strip text ----

    def _generate(self, *, system: str, user: str, cache_key: str,
                  params: GenerationParams | None = None,
                  rationale_key: str | None = None) -> str:
        """Return the model's post-``<think>``-strip answer for one call.

        ``params`` selects the sampling preset (default: the thinking preset;
        pass ``self._instruct_params`` for no-think extractive calls). Reads/writes
        the RAW response under ``cache_key`` as ``{"text": ...}`` (also reads legacy
        ``{"raw": ...}``). When ``rationale_key`` is given, the call's ``<think>``
        trace is recorded under it (works on cache hit and miss). Exceptions
        propagate to the runner, which catches them per character.
        """
        _warn_if_long_prompt(system, user, cache_key)
        raw: str | None = None
        cached = get_cached_response(cache_key)
        if isinstance(cached, dict):
            if "text" in cached:
                raw = cached["text"]
            elif "raw" in cached:
                raw = cached["raw"]
        fresh = raw is None
        if fresh:
            msgs = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
            eff = params or self._params
            # Proactively fit the budget to the context window so a long prompt can't
            # trip vLLM's context-400 (see `_prefit_max_tokens`). No-op when it fits.
            fit = _prefit_max_tokens(system, user, eff.max_tokens)
            if fit < eff.max_tokens:
                eff = replace(eff, max_tokens=fit)
            if self._sem is not None:
                with self._sem:  # bound total concurrent server requests
                    raw, usage = self._chat_fit(msgs, eff, cache_key)
            else:
                raw, usage = self._chat_fit(msgs, eff, cache_key)
            # vLLM reports completion_tokens == max_tokens exactly when it stopped on
            # length, not an end token — i.e. the output was truncated. A truncated
            # thinking call loses its final answer (the "ALL thinking" warning below);
            # a truncated answer is silently short. Surface it so --max-tokens can be
            # tuned: if these fire often, the budget is too low.
            if usage and usage.get("completion_tokens", 0) >= eff.max_tokens:
                log.warning("%s: hit max_tokens cap (%d) — output truncated; raise "
                            "--max-tokens if answers look cut off.", cache_key,
                            eff.max_tokens)
        answer = qp.strip_thinking(raw)
        # A fresh call that burned its whole budget inside <think> has no answer to
        # strip. Recover it from the trace instead of discarding the unit and paying
        # for the identical truncation again on the next resume (`_salvage_truncated`
        # returns a repaired raw, so the cache save and rationale harvest below are
        # unchanged). A cache HIT never lands here: it either already strips to an
        # answer or was never saved in the first place.
        if fresh and raw and not answer and _SALVAGE_ON:
            repaired = self._salvage_truncated(system=system, user=user, raw=raw,
                                               cache_key=cache_key)
            if repaired:
                raw, answer = repaired, qp.strip_thinking(repaired)
        if rationale_key is not None:
            think = qp.extract_thinking(raw)
            if think:
                with self._rationale_lock:
                    self._rationale[rationale_key] = think
        if raw and not answer:
            log.warning("%s: response was ALL thinking, empty answer after strip "
                        "(raw %d chars) — bump max_tokens or check the prompt.",
                        cache_key, len(raw))
        # Persist only NON-EMPTY answers. A truncated/degenerate response strips to
        # empty (all <think>, no answer); caching it would POISON the key — the
        # cache_key carries no max_tokens, so a later higher-budget run would still
        # read back the empty entry. Skipping the save lets the call recompute
        # (correctly) on the next run instead of freezing a lost result.
        if fresh and answer:
            save_to_cache(cache_key, {"text": raw})
        return answer

    def _chat_fit(self, msgs: list[dict], eff: GenerationParams,
                  cache_key: str) -> tuple[str, dict | None]:
        """One server call, refitting ``max_tokens`` if the prompt overflows context.

        On a context-overflow 400, retry ONCE with the generation budget shrunk to
        ``context - input - margin`` (parsed from vLLM's error) so the unit still
        produces an answer — with a trimmed thinking budget — instead of dying. Any
        other error, or an overflow we can't parse, propagates to the runner's
        per-(character, scene) guard."""
        try:
            return self._client.chat(msgs, eff)
        except BadRequestError as e:
            fitted = _fit_max_tokens(str(e))
            if fitted is None or fitted >= eff.max_tokens:
                raise
            log.warning("%s: prompt overflows context for max_tokens=%d; retrying "
                        "with max_tokens=%d (thinking budget trimmed to fit).",
                        cache_key, eff.max_tokens, fitted)
            return self._client.chat(msgs, replace(eff, max_tokens=fitted))

    def _salvage_truncated(self, *, system: str, user: str, raw: str,
                           cache_key: str) -> str:
        """Recover the answer from a response that truncated inside its <think> block.

        ``raw`` hit the token cap mid-reasoning, so it has no answer. That reasoning is
        still valid — it simply never reached a conclusion. We replay it to the model
        together with the ORIGINAL system+user and ask, in no-think mode, for just the
        final answer. Passing the original system prompt back is what keeps the salvaged
        answer in the exact format the caller's parser expects, which is why this can
        live in generic `_generate` rather than in each pass.

        Returns a well-formed ``<think>…</think>\\n\\nanswer`` string — the response the
        first call would have produced had it not run out of room — so the caller caches
        it under the ORIGINAL key and future resumes read the answer back for free. On
        any failure returns "", and the caller falls back to the existing
        lose-and-recompute path (never a wrong answer, just the old cost).

        The salvage call is deliberately not itself cached: it is a repair step, and its
        result reaches the cache folded into the repaired raw above.
        """
        think = qp.extract_thinking(raw)
        if not think:
            return ""  # truncated before even opening <think>; nothing to work from
        # Budget the trace by what's left of the context once the original prompt and
        # the answer have their room. Keep the TAIL: the response was cut off while
        # converging, so the reasoning nearest the end is what the answer follows from.
        room = (_CTX_LEN - int((len(system) + len(user)) / _CHARS_PER_TOKEN)
                - _SALVAGE_MAX_TOKENS - _OVERFLOW_MARGIN)
        if room < _SALVAGE_MIN_ROOM:
            log.warning("%s: no context room to salvage (%d tokens); unit will "
                        "recompute next run", cache_key, room)
            return ""
        keep = int(room * _CHARS_PER_TOKEN)
        trace = (think if len(think) <= keep
                 else "…(earlier reasoning elided)…\n" + think[-keep:])
        salvage_user = (f"{user}\n\n[YOUR REASONING SO FAR]\n{trace}\n\n"
                        f"{_SALVAGE_INSTRUCTION}")
        params = replace(self._instruct_params, max_tokens=_SALVAGE_MAX_TOKENS)
        fit = _prefit_max_tokens(system, salvage_user, params.max_tokens)
        if fit < _SALVAGE_MIN_ROOM:
            log.warning("%s: salvage prompt leaves only %d output tokens; skipping",
                        cache_key, fit)
            return ""
        if fit < params.max_tokens:
            params = replace(params, max_tokens=fit)
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": salvage_user}]
        try:
            if self._sem is not None:
                with self._sem:  # same in-flight budget as any other call
                    out, _usage = self._chat_fit(msgs, params, f"{cache_key}:salvage")
            else:
                out, _usage = self._chat_fit(msgs, params, f"{cache_key}:salvage")
        except Exception as e:  # noqa: BLE001 — a failed repair must not kill the unit
            log.warning("%s: salvage call failed (%s: %s); unit will recompute next run",
                        cache_key, type(e).__name__, e)
            return ""
        answer = qp.strip_thinking(out)
        if not answer:
            log.warning("%s: salvage produced no answer; unit will recompute next run",
                        cache_key)
            return ""
        log.info("%s: SALVAGED a %d-char answer from a truncated %d-char trace "
                 "(no re-think needed)", cache_key, len(answer), len(think))
        return f"<think>\n{think}\n</think>\n\n{answer}"

    def pop_rationale(self, film_title: str) -> list[dict]:
        """Remove and return this film's harvested ``<think>`` traces (training-trace
        seeds): a list of ``{pass, character, scene_id[, group], rationale}``."""
        prefix = f"{film_title}|"
        out: list[dict] = []
        with self._rationale_lock:
            for k in [k for k in self._rationale if k.startswith(prefix)]:
                think = self._rationale.pop(k)
                parts = k.split("|")
                rec = {"pass": parts[1], "character": parts[2], "scene_id": parts[3],
                       "rationale": think}
                if len(parts) > 4:
                    rec["group"] = parts[4]
                out.append(rec)
        return out

    # ---- Pass 1 ----

    def canonical_scene(self, *, film_title: str, character_roster: list[str],
                        scene: dict, scene_number: int, prev_ctx: str,
                        next_ctx: str, recap_summary: str) -> Scene:
        # recap_summary / prev_ctx / next_ctx unused by the NL pass-1 prompts
        # (Pass 1 is per-scene); kept for protocol parity.
        scene_id = f"s_{scene_number:03d}"
        chars = ", ".join(scene.get("characters") or []) or "(none listed)"
        scene_text = render_scene(scene) or "(empty scene — no direction or dialogue events)"
        # Reuse the upstream script-parsing scene summary (richer, already computed);
        # only generate one as a fallback when the input screenplay lacks it.
        summary = (scene.get("summary") or "").strip()
        if not summary:
            summary = self._generate(
                system=SYS["pass1_summary_system"],
                user=_render("pass1_summary_user", scene_number=scene.get("scene_number", scene_number),
                             heading=scene.get("heading") or "", location=scene.get("location") or "",
                             characters=chars, scene_text=scene_text),
                cache_key=f"[{film_title}]:[{_NS_SUMMARY}]:{scene_id}",
                params=self._instruct_params).strip()
        events_text = self._generate(
            system=SYS["pass1_events_system"],
            user=_render("pass1_events_user", scene_number=scene.get("scene_number", scene_number),
                         heading=scene.get("heading") or "", location=scene.get("location") or "",
                         characters=chars, summary=summary or "(no summary available)",
                         scene_text=scene_text),
            cache_key=f"[{film_title}]:[{_NS_EVENTS}]:{scene_id}")
        canonical_events = [
            CanonicalEvent(event_id=f"e_{scene_number:03d}_{i + 1}",
                           description=ev["description"], participants=ev["participants"],
                           witnesses=ev["witnesses"], recap_grounded=False)
            for i, ev in enumerate(qp.parse_events(events_text))
        ]
        return Scene(scene_id=scene_id, location=scene.get("location") or "",
                     summary=summary, characters_present=scene.get("characters") or [],
                     canonical_events=canonical_events)

    # ---- Pass 2a ----

    def first_order_prefix_cached(self, *, film_title: str, character: str,
                                  scene_id: str, prompt_version: str = "v4") -> bool:
        """True if this unit's FIRST 2a call (presence) is already cached under
        ``prompt_version``. The runner probes this to locate the v4/v5 seam — the
        first scene not fully replayable from the v4 cache (see run_pass2a)."""
        _, _, ns = _V2A[prompt_version]
        key = f"[{film_title}]:[{ns[1]}]:{character}:{scene_id}"
        return get_cached_response(key) is not None

    def first_order_update(self, *, film_title: str, character: str,
                           scene_canonical: Scene, scene_raw: dict,
                           prev_ctx: str, next_ctx: str,
                           prior_history: list[FirstOrderUpdate],
                           prompt_version: str = "v4",
                           checkpoint: dict | None = None) -> FirstOrderUpdate:
        # ``checkpoint`` (v5 belief consolidation): when set, ``prior_history`` holds
        # only the scenes AFTER the checkpoint and the belief state is seeded from it,
        # so the prompt stops growing with film length. None ⇒ original behavior
        # (v4 passes the full history and no checkpoint).
        sid = scene_canonical.scene_id
        render, sysmap, ns = _V2A[prompt_version]
        common = dict(
            film_title=film_title, prev_scene_context=prev_ctx,
            current_scene_block=scene_context(scene_raw, scene_canonical.summary),
            canonical_events=render_canonical_events(
                [e.model_dump() for e in scene_canonical.canonical_events]),
            scene_screenplay=render_scene(scene_raw) or "(empty scene)",
            next_scene_context=next_ctx, character=character,
            belief_state=render_belief_state(
                [u.model_dump() for u in prior_history], checkpoint=checkpoint),
        )

        valid_event_ids = {e.event_id for e in scene_canonical.canonical_events}

        # Call 1 (presence/witnessed) is extractive -> no-think.
        ans1 = self._generate(
            system=sysmap["pass2a_call1_system"],
            user=render("pass2a_call1_user", **common),
            cache_key=f"[{film_title}]:[{ns[1]}]:{character}:{sid}",
            params=self._instruct_params)
        p1 = qp.parse_presence(ans1)

        # Short-circuit absent characters: an unrelated-storyline scene reached c
        # with nothing, so there are no beliefs to extract — skip the expensive
        # thinking call (call 2) and the emotional call (call 3) entirely. The
        # renderer treats absent_unmentioned as a no-op for the carried state, so
        # this is lossless, and it mirrors the Pass 2b skip-on-absent. Most
        # (character, scene) pairs are absent, so this is the main 2a speedup.
        # offscreen_aware/offscreen_unaware still run (they can infer / be told).
        if p1["presence"] == "absent_unmentioned":
            return FirstOrderUpdate(
                scene_id=sid, presence="absent_unmentioned", witnessed_event_ids=[],
                told=[], inferred=[], false_beliefs_held=[], revisions=[],
                emotional_state="")

        # Call 2 (told/inferred/false/revisions) is inferential -> thinking.
        ans2 = self._generate(
            system=sysmap["pass2a_call2_system"],
            user=render("pass2a_call2_user", **common, call1_text=ans1 or "(no call1 output)"),
            cache_key=f"[{film_title}]:[{ns[2]}]:{character}:{sid}",
            rationale_key=f"{film_title}|2a|{character}|{sid}")
        p2 = qp.parse_first_order(ans2)

        # Call 3 (emotional phrase) is a short format-bound call -> no-think.
        ans3 = self._generate(
            system=sysmap["pass2a_call3_system"],
            user=render("pass2a_call3_user", **common, call1_text=ans1 or "(no call1 output)",
                        call2_text=ans2 or "(no call2 output)"),
            cache_key=f"[{film_title}]:[{ns[3]}]:{character}:{sid}",
            params=self._instruct_params)
        emotional = qp.parse_emotional(ans3)

        told = [ToldProposition(proposition=t["proposition"],
                                source_character=t["source_character"],
                                scene_id=sid, believed_by_c=t["believed_by_c"])
                for t in p2["told"]]
        # Grounding gate (training-data precision): an inferred claim must cite a
        # resolving basis; a revision is kept unless its event-id triggers all fail.
        # Belief-tag resolution: a revision's Prior (and any carried false belief) may
        # come back as a bare [Bk]/[Fk] tag — resolve it to the belief text the prompt
        # showed, so the stored state never contains a dangling tag.
        tag_map = belief_tag_map([u.model_dump() for u in prior_history], checkpoint=checkpoint)
        inferred = [Inference(**i) for i in p2["inferred"]
                    if qp.is_grounded(i["basis"], valid_event_ids)]
        revisions = [Revision(prior_belief=resolve_belief_tag(r["prior_belief"], tag_map),
                              revised_to=r["revised_to"],
                              trigger_event_ids=r["trigger_event_ids"])
                     for r in p2["revisions"]
                     if qp.revision_grounded(r["trigger_event_ids"], valid_event_ids)]
        false_beliefs = [resolve_belief_tag(fb, tag_map) for fb in p2["false_beliefs_held"]]
        return FirstOrderUpdate(
            scene_id=sid, presence=p1["presence"],
            witnessed_event_ids=p1["witnessed_event_ids"], told=told,
            inferred=inferred, false_beliefs_held=false_beliefs,
            revisions=revisions, emotional_state=emotional)

    def consolidate_beliefs(self, *, film_title: str, character: str, scene_id: str,
                            beliefs: list[str], false_beliefs: list[str],
                            prompt_version: str = "v5") -> tuple[list[str], list[str]]:
        """Rewrite an overgrown belief list into a compact, current one (Pass 2a v5
        "GC"): merge dupes, resolve contradictions (newer wins), drop expired facts,
        cap at ~40. No-think, cached per (character, scene). On empty/failed parse,
        return the inputs UNCHANGED so a bad call never drops beliefs. v4 never calls
        this (guarded here too)."""
        if prompt_version != "v5" or not beliefs:
            return beliefs, false_beliefs
        # Numbered oldest->newest: the prompt keeps the higher number on contradiction.
        beliefs_block = "\n".join(f"{i}. {b}" for i, b in enumerate(beliefs, 1))
        fb_block = "\n".join(f"- {b}" for b in false_beliefs) or "(none)"
        ans = self._generate(
            system=SYS_V5["pass2a_consolidate_system"],
            user=_render_v5("pass2a_consolidate_user", character=character,
                            beliefs=beliefs_block, false_beliefs=fb_block),
            cache_key=f"[{film_title}]:[{_NS_2A_GC}]:{character}:{scene_id}",
            params=self._gc_params)
        new_beliefs, new_false = qp.parse_consolidation(ans)
        if not new_beliefs:
            log.warning("consolidate_beliefs: empty parse for %s %s; keeping %d beliefs",
                        character, scene_id, len(beliefs))
            return beliefs, false_beliefs
        return new_beliefs, new_false

    # ---- Pass 2b ----

    def _meta_gate(self, base: dict, group: list[str], film_title: str,
                   character: str, sid: str, gi: int) -> bool:
        """No-think pre-filter: could ``character`` gain ANY new/changed meta-belief
        about THIS ``group`` of targets in this scene?

        Returns True  → the full (expensive, thinking) 2b call is worth running.
        Returns False → skip it; the group contributes no meta-beliefs this scene.

        It reuses the expensive call's own context fields (scene summary + canonical
        events + c's first-order update + meta-state) minus the bulky screenplay/
        neighbor text, so it is much cheaper to DECODE (a one-word answer vs a
        ~4.6k-token <think> trace) while still seeing what it needs to judge. Its
        answer is cached under ``_NS_2B_GATE`` (disjoint from the meta-belief key), so
        resumes replay the decision for free.

        FAIL-OPEN: only an explicit "no" skips. An empty/ambiguous/errored answer
        returns True, so a gate miss can never suppress a real extraction — the gate
        only ever removes work it is confident is empty.
        """
        try:
            ans = self._generate(
                system=SYS["pass2b_gate_system"],
                user=_render("pass2b_gate_user",
                             film_title=film_title, scene_id=sid,
                             current_scene_block=base["current_scene_block"],
                             canonical_events=base["canonical_events"],
                             character=character, target_set=", ".join(group),
                             c_first_order_update=base["c_first_order_update"],
                             meta_state=base["meta_state"]),
                cache_key=f"[{film_title}]:[{_NS_2B_GATE}]:{character}:{sid}:g{gi}",
                params=self._gate_params)
        except Exception as e:  # noqa: BLE001 — a gate failure must not drop the call
            log.warning("2b gate FAILED for %s %s g%d: %s: %s — running full call",
                        character, sid, gi, type(e).__name__, e)
            return True
        low = ans.strip().lower()
        if "yes" in low:
            return True
        if low.startswith("no"):  # "no", "none", "no." ...
            return False
        return True  # fail-open on anything unparseable

    def meta_belief_update(self, *, film_title: str, character: str,
                           target_set: list[str], scene_canonical: Scene,
                           scene_raw: dict, c_first_order_update: FirstOrderUpdate,
                           prev_ctx: str, next_ctx: str,
                           prior_history: list[MetaBeliefUpdate]) -> MetaBeliefUpdate:
        sid = scene_canonical.scene_id
        if not target_set:
            return MetaBeliefUpdate(scene_id=sid, new_or_changed=[])
        valid_event_ids = {e.event_id for e in scene_canonical.canonical_events}
        base = dict(
            film_title=film_title, scene_id=sid, prev_scene_context=prev_ctx,
            current_scene_block=scene_context(scene_raw, scene_canonical.summary),
            canonical_events=render_canonical_events(
                [e.model_dump() for e in scene_canonical.canonical_events]),
            scene_screenplay=render_scene(scene_raw) or "(empty scene)",
            next_scene_context=next_ctx, character=character,
            c_first_order_update=render_first_order_update(c_first_order_update.model_dump()),
            meta_state=render_meta_state([u.model_dump() for u in prior_history]),
        )
        # Chunk the (already bounded) target set into small groups so the 27B models
        # only a handful of other minds per call. One call per group, all 3 types;
        # the model tags each item's Type and cites a Basis (grounding-gated below).
        groups = [target_set[i:i + META_GROUP_SIZE]
                  for i in range(0, len(target_set), META_GROUP_SIZE)]

        def run_group(indexed: tuple[int, list[str]]) -> list[MetaBelief]:
            gi, group = indexed
            allowed = set(group)
            cache_key = f"[{film_title}]:[{_NS_2B}]:{character}:{sid}:g{gi}"
            # Cache-first, then gate. An already-computed group is used verbatim and
            # NEVER re-gated (the expensive call below is a pure cache hit), so every
            # existing cached 2b answer replays exactly. Only a fresh, uncached group
            # consults the no-think gate; a NO there skips the expensive thinking call
            # entirely — equivalent to the all-"(none)" result it would almost always
            # have produced. The gate never alters the expensive call's prompt or key,
            # so gate-on and gate-off differ only in which fresh calls get spent.
            if (self._meta_gate_on and not _has_cached_text(cache_key)
                    and not self._meta_gate(base, group, film_title, character, sid, gi)):
                log.debug("2b gate SKIP %s %s g%d (targets: %s)",
                          character, sid, gi, ", ".join(group))
                return []
            ans = self._generate(
                system=SYS["pass2b_system"],
                user=_render("pass2b_user", **base, target_set=", ".join(group)),
                cache_key=cache_key, params=self._2b_params,
                rationale_key=f"{film_title}|2b|{character}|{sid}|g{gi}")
            out: list[MetaBelief] = []
            for it in qp.parse_meta_beliefs(ans):
                if it["about"] not in allowed:
                    continue
                if not qp.is_grounded(it["basis"], valid_event_ids):
                    continue
                out.append(MetaBelief(
                    about=it["about"], claim=it["claim"], type=it["type"],
                    source=it["source"], basis=it["basis"],
                    confidence=it["confidence"]))
            return out

        # ``parallel_map`` returns in INPUT order, so the flattened result is
        # group-0-first exactly as the sequential loop appended it. That is what keeps
        # this change invisible to the artifact: same prompts, same cache keys, same
        # item order — only the wall-clock differs, so nothing needs recomputing and
        # a cached film replays byte-for-byte.
        per_group = parallel_map(run_group, list(enumerate(groups)),
                                 concurrency=min(len(groups), _META_GROUP_CONCURRENCY))
        return MetaBeliefUpdate(scene_id=sid,
                                new_or_changed=[it for g in per_group for it in g])

    # ---- Pass 0 (roster) ----

    def classify_salience(self, *, film_title: str, roster_block: str) -> dict[str, dict]:
        """Classify each roster entry -> {NAME: {salience, is_collective}} (no-think)."""
        ans = self._generate(
            system=SYS["pass0_salience_system"],
            user=_render("pass0_salience_user", film_title=film_title,
                         roster_block=roster_block),
            cache_key=f"[{film_title}]:[{_NS_0_SALIENCE}]",
            params=self._instruct_params)
        return qp.parse_salience(ans)

    def propose_identity_repairs(self, *, film_title: str,
                                 roster_block: str) -> list[dict]:
        """Propose missed same-person merges -> [{merge_into, alias, confidence, reason}]."""
        ans = self._generate(
            system=SYS["pass0_identity_system"],
            user=_render("pass0_identity_user", film_title=film_title,
                         roster_block=roster_block),
            cache_key=f"[{film_title}]:[{_NS_0_IDENTITY}]")
        return qp.parse_identity_repairs(ans)

    # ---- Pass V (optional meta-belief verification) ----

    def verify_meta_beliefs(self, *, film_title: str, character: str,
                            scene_canonical, items) -> dict[int, bool]:
        """Audit one (character, scene) set of meta-beliefs for semantic grounding.

        ``items`` is a list of MetaBelief. Returns {1-based index -> keep?}; an item
        with no verdict defaults to keep (don't drop on a parse miss). Thinking on —
        this is a judgement call.
        """
        if not items:
            return {}
        lines = [f"{i}. c believes {m.about} believes: {m.claim}  "
                 f"[basis: {', '.join(m.basis) or '(none)'}]"
                 for i, m in enumerate(items, 1)]
        sid = scene_canonical.scene_id
        ans = self._generate(
            system=SYS["passV_verify_system"],
            user=_render("passV_verify_user", film_title=film_title, scene_id=sid,
                         character=character,
                         canonical_events=render_canonical_events(
                             [e.model_dump() for e in scene_canonical.canonical_events]),
                         items_block="\n".join(lines)),
            cache_key=f"[{film_title}]:[{_NS_V}]:{character}:{sid}")
        verdicts = qp.parse_verify(ans)
        return {i: verdicts.get(i, {"supported": True})["supported"]
                for i in range(1, len(items) + 1)}
