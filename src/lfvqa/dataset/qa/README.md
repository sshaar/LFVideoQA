# Questions, reference answers and rubrics

Turns the [belief records](../beliefs/README.md) into LF-VideoQA's questions,
reference answers and claim rubrics (paper §3.2), and implements the claim-level
grading behind the metric (§3.3).

Each question is built from a *context pack*: the belief records it is about,
the scenes that support them, and each scene's time span from the
[alignment](../align/README.md). The writing model sees only the pack, never the
full screenplay. A question is anchored to a moment in the film and refers to
characters only by names spoken aloud by that point. There are eleven question
types (`Q1`–`Q8`, `N1`–`N3` in the code), from in-scene false beliefs and source
attribution to higher-order theory of mind and whole-film belief arcs.

Free, deterministic filters run before each paid stage they protect:

1. **gate**: keep films whose belief records pass integrity checks (references, presence, timing).
2. **pack**, **packgate**: build context packs; refuse packs no viewer could answer.
3. **draft** (paid): a question, an answer outline and a distractor, from a pack. Packs with no real gap in what the characters know are refused.
4. **lints**, **curate**: shape checks, near-duplicate removal, per-scene caps. Every drop is recorded with its reason.
5. **answer** (paid): an 80–160 word reference answer plus its claim set.
6. **claims** (paid): verify each claim against the belief record and tag it *core* or *context*; with `--selftest`, retire any question whose reference answer does not assert all of its own core claims.
7. **scriptgate** (paid): check every kept claim against the screenplay text of the relevant scenes and retire questions whose core claims the film contradicts.

## Inputs and outputs

- Reads: `data/beliefs/<film>/<model>/`, `data/scripts/<film>/<model>/` and `data/index/<film>/`.
- Writes under `data/qa/`:

| Path | Written by |
|---|---|
| `data/qa/extraction_gate_report.json` | `qa.gate` (read by `qa.pack`) |
| `data/qa/packs/<film>.jsonl` | `qa.pack` |
| `data/qa/drafts/drafts.jsonl`, `curated.jsonl`, `curated.dropped.jsonl` | `qa.draft`, `qa.curate` |
| `data/qa/answers/answers.jsonl` | `qa.answer` |
| `data/qa/claims/claims.jsonl` | `qa.claims`; replaced by `qa.scriptgate --promote` (the released grading key) |
| `data/qa/scriptgate/` | `qa.scriptgate` (`gate.jsonl` verdicts and the gated `claims.jsonl`) |
| `data/qa/batch/` | `qa.batch` request and result files |

## Commands

Prompts are defined inside the modules (e.g. the judge prompt `PJ_SYSTEM` in
`claims.py`). Every paid stage takes `--max-calls` and refuses rather than
overspends; all calls are cached, so re-running is free.

```bash
lfvqa qa.gate                                   # free
lfvqa qa.pack                                   # free; --film X for one film
lfvqa qa.packgate --report                      # free
lfvqa qa.draft --sample 400 --max-calls 400     # paid; --dry-run to preview the selection
lfvqa qa.lints --path data/qa/drafts/drafts.jsonl
lfvqa qa.curate --drafts data/qa/drafts/drafts.jsonl --max-per-scene 5 --drop-linted
lfvqa qa.answer --all --drafts data/qa/drafts/curated.jsonl
lfvqa qa.claims --all --selftest
lfvqa qa.scriptgate --all --dry-run             # render prompts and count tokens, no calls
lfvqa qa.scriptgate --all --promote             # after the batch below: install the gated claims
```

Any paid stage can go through the OpenAI Batch API at half price. Submit, wait,
then re-run the ordinary command, which replays from the cache:

```bash
lfvqa qa.batch create --stage s1 --sample 400   # s1 = draft, s2 = answer, verify = claims,
lfvqa qa.batch check                            # scriptgate = scriptgate, cgrade = claims --grade
lfvqa qa.batch download && lfvqa qa.batch process
```

`qa.scriptgate` makes model calls only through `qa.batch create --stage scriptgate`
(or with `--live`); otherwise it reads the cache.

Grading a set of answers against the rubrics (§3.3): `lfvqa qa.claims --grade <run>/answers.jsonl`
writes `claim_grades.jsonl` beside it (`lfvqa evaluate` in `src/lfvqa/metric/` is the
user-facing wrapper). `lfvqa qa.lexical` and `lfvqa qa.semantic` compute free lexical
and embedding-based proxies for an answer set without a judge.

## Files

| File | Description |
|---|---|
| `gate.py` | Film eligibility: integrity violations per belief record; writes the gate report. |
| `integrity.py` | Deterministic integrity checks on the belief records (references, presence, timing). |
| `records.py` | Load one film's belief outputs into a queryable object. |
| `timeline.py` | Read the alignment index: scene time spans and when each name is first spoken. |
| `context.py` | Build one context pack for a (film, question type, belief record) sample. |
| `pack.py` | Build and save context packs for every eligible film (seeded, deterministic). |
| `packgate.py` | Refuse packs that cannot support an answerable question. |
| `select.py` | Rank packs and choose which to draft (coverage over scenes, characters and runtime). |
| `exemplars.py` | Load the worked examples inserted into the drafting prompt. |
| `draft.py` | Draft questions, answer outlines and claims from packs (`lfvqa qa.draft`). |
| `lints.py` | Mechanical shape checks on drafted questions (e.g. answer words leaking into the question). |
| `curate.py` | Corpus-level curation: near-duplicates, editorial exclusions, per-scene caps. |
| `answer.py` | Write the reference answer and claim set for each curated question. |
| `claims.py` | Verify and role-tag claim sets, gate the reference answer against them, and grade answer sets (the metric's judge). |
| `scriptgate.py` | Verify kept claims against the screenplay text; retire, revise or promote. |
| `summarygate.py` | Alternative claim check against whole-film scene summaries instead of screenplay text. |
| `factuality.py` | Check an answer's own statements against the whole screenplay (batch only). |
| `lexical.py` | Free lexical proxy scores (ROUGE-L, claim coverage, hedging) for an answer set. |
| `semantic.py` | Free embedding proxy scores (BERTScore, per-claim cosine); needs a GPU. |
| `textsim.py` | Shared text-overlap measures used by `lexical.py`, `semantic.py` and `claims.py`. |
| `batch.py` | OpenAI Batch API path for the paid stages: create, submit, check, download, process. |
| `gate_g1.py` | Closed-book check: flag questions a model answers well from the film title alone. |
| `trace.py` | Teacher tool-use trails over the agent's oracle (screenplay-grounded) tools. |
| `ids.py` | Canonical, unique example ids for drafts, answers and rubrics. |
| `holder_labels.py` | Display labels for belief holders whose internal key is not a readable name. |
| `rubric.py`, `selftest.py`, `grading.py`, `conformance.py` | Earlier weighted-rubric format and its checks; superseded by `claims.py` and not used for the released rubrics. |
| `prompts/` | Hand-written example questions and answers used as in-context exemplars when drafting. |
