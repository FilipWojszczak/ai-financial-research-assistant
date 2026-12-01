# Chat golden-set eval (draft)

> **Status: draft.** Decisions 1–6 below come from the review of
> [hybrid-rag-chat](hybrid-rag-chat.md). Items marked *(proposal)* were chosen by Claude
> and are open for pushback.

## Goal

Measure the quality of the hybrid RAG chat on the real documents in the dev database:

- **retrieval quality:** does hybrid retrieval find the passage that answers the
  question?
- **answer quality:** is the answer correct, grounded in the cited sources, and does
  it decline when the documents don't contain the answer?

The eval is a script with pass/fail thresholds. It replaces the fictional Northwind
golden set planned in `hybrid-rag-chat`. It also calibrates
`retrieval_community_min_similarity`, which is open question 3 there.

## Background: why the real corpus

The original plan was a ~10-page fictional 10-K. That gives ~15 parent chunks and no
distractors, so hit@5 would be close to 100% whatever the retrieval quality.

The dev corpus (checked 2026-11-30) has 10 completed documents, all owned by one active
user (id 1246):

| Ticker | Type | Parents | Children | Communities |
| --- | --- | --- | --- | --- |
| AAPL | 10-K | 180 | 898 | 30 |
| BRK.B | other | 39 | 169 | 21 |
| GOOGL | earnings_call_transcript | 53 | 244 | 33 |
| JPM | other | 119 | 581 | 48 |
| META | earnings_call_transcript | 41 | 201 | 17 |
| NVDA | 8-K | 21 | 99 | 20 |
| NVDA | 10-Q | 108 | 599 | 40 |
| NVDA | 10-K | 231 | 1330 | 63 |
| TSLA | 8-K | 47 | 171 | 20 |
| TSLA | other | 45 | 152 | 20 |

This corpus has the hard cases: similar NVDA 10-K/10-Q/8-K tables with different
figures, the same sections across companies, and transcripts next to filings.

**Alternatives rejected:**

| Alternative | Why not |
| --- | --- |
| Commit the SEC PDFs and ingest them into the test DB on every run | ~880 graph-extraction calls and ~300 community summaries per run. Earnings-call transcripts likely can't be committed (copyright) |
| Real corpus plus a small Northwind end-to-end test | Not needed: the e2e test already covers ingestion → answer with fake models |
| A pytest test over the dev DB | `CLAUDE.md`: DB tests never touch the dev database. It also isn't reproducible on a fresh checkout. A script that is run on purpose fits better |

**Model memory:** the documents are real, so the model may know some figures from
training. Three things limit the impact:
- hit@k doesn't depend on the model;
- the judge checks that the answer is supported by the *cited sources*, not just
  correct;
- the documents are from 2026, likely after the Gemini models' training cutoff
  (not verified).

## Decisions

| # | Topic | Decision |
| --- | --- | --- |
| 1 | Questions | Claude drafts the golden set from the dev DB chunk content; Filip reviews every entry before the thresholds are trusted |
| 2 | Location | `financial_assistant/evals/` |
| 3 | Form | A script with thresholds: exit code 0 when all pass, 1 when any fails, 2 when the corpus doesn't match the golden set |
| 4 | Answer scoring | LLM-as-judge with structured output |
| 5 | User | The owner of the referenced documents. The real `accessible_documents` path is exercised; nothing bypasses `owner_id` |
| 6 | Tracing | Yes, in Langfuse, tagged `eval` |

## Non-goals

- Running in CI or in pytest. The script needs the dev DB and paid APIs.
- Writing to the database: no `chat_thread`/`chat_turn` rows, no checkpoints, no
  ingestion.
- Langfuse datasets, Langfuse-hosted evaluators or prompt management. The non-goals of
  `hybrid-rag-chat` still apply; scores are computed locally.
- Tuning retrieval or prompts. The eval reports results; changing settings is separate
  work. The community-floor calibration only produces data for that decision.
- Comparing runs automatically. The JSON report makes manual diffs possible.

## Design

### Modules

```
financial_assistant/evals/
  __init__.py
  golden_set.py      # Pydantic models + loader for golden_set.json
  golden_set.json    # the questions (data, reviewed by Filip)
  corpus.py          # resolve DocumentRef → document id, read-only session
  retrieval.py       # direct retrieval metrics (hit@k, MRR, community similarities)
  answers.py         # run one question through the chat graph, collect sources/answer
  judge.py           # judge model, JudgeVerdict, ai_request call
  prompts.py         # judge prompt (kept apart, per the LLM rules)
  report.py          # aggregate metrics, thresholds, console table + JSON report
  __main__.py        # CLI: python -m financial_assistant.evals
```

### Golden set (`golden_set.json`, `golden_set.py`)

```python
class DocumentRef(BaseModel):
    company_ticker: str
    document_type: DocumentType
    year: int

class GoldenQuestion(BaseModel):
    id: str                                  # stable slug, e.g. "nvda-10k-dc-revenue"
    question: str
    kind: Literal["single", "disambiguation", "comparison", "filtered", "unanswerable"]
    # Thread filters, as POST /chat/threads would set them (optional).
    thread_documents: list[DocumentRef] | None = None
    thread_ticker: str | None = None
    expected_answer: str | None              # None only for "unanswerable"
    # Verbatim substrings of the parent chunk(s) that answer the question.
    # Any one of them counts. Empty for "unanswerable".
    evidence: list[EvidenceRef]

class EvidenceRef(BaseModel):
    document: DocumentRef
    substring: str                           # ≥ 20 chars, whitespace-normalized match
```

- Documents are referenced by `(ticker, type, year)`, never by `id`. Ids change when a
  document is re-uploaded.
- Matching normalizes whitespace (collapse runs, strip) and case on both sides.
  PDF extraction often splits lines inside numbers and table cells. This is a
  deterministic substring check on our own data, not parsing of LLM output.
- `_validate` rules:
  - `id`s are unique;
  - `unanswerable` ⇔ `expected_answer is None` and `evidence == []`;
  - every other question has at least one piece of evidence.

**Composition** *(proposal)*, about 24 questions:

| Kind | Count | Example of what it tests |
| --- | --- | --- |
| `single` | 10 | One fact from one document, spread over all 10 documents |
| `disambiguation` | 4 | NVDA 10-K vs 10-Q vs 8-K: same metric, different period or figure |
| `comparison` | 4 | Two companies, or NVDA quarter vs year; needs ≥ 2 searches |
| `filtered` | 3 | Thread scoped by `thread_ticker` / `thread_documents`, where the unfiltered answer would differ |
| `unanswerable` | 3 | A company or period absent from the corpus, or a fact not in the document |

**Drafting procedure (decision 1):**
1. Claude reads parent chunks from the dev DB, read-only, a few per document, chosen to
   cover tables, prose and transcripts.
2. Claude writes questions whose answer is in one passage (or two for `comparison`),
   with the evidence copied verbatim.
3. `python -m financial_assistant.evals --check` validates the file and confirms that
   every evidence substring is found in exactly the referenced document. It makes no
   model calls.
4. Filip reviews the file and edits or removes entries. Only then are the thresholds
   meaningful.

Evidence substrings from transcripts are short quotes (≤ 200 chars). The full
transcripts are never committed.

### Corpus access (`corpus.py`)

- **Database:** the configured dev DB (`settings.database_url`). Every session runs
  in a read-only transaction (`SET TRANSACTION READ ONLY` on begin, through an engine
  `begin` event). An accidental write fails instead of changing dev data, and the
  retrievers' `SET LOCAL hnsw.*` still works.
- **Document resolution:** each `DocumentRef` resolves to exactly one `completed`
  document. Missing, ambiguous or not completed → exit code 2, listing the problems.
  That is a corpus problem, not a quality failure.
- **User:** the owner of the referenced documents, checked to be a single, active,
  non-tombstoned user. If they differ, the script exits with code 2. `--user-id`
  overrides it; the override is printed in the report.

### Retrieval metrics (`retrieval.py`)

This part makes no LLM calls, only one query embedding per question. Each question's
text goes directly to the retrievers, with the scope built from the thread filters as
the API would build it.

- **Chunk ranking:** `ChunkRetriever(settings.model_copy(update=…))`, with
  `retrieval_max_parents` raised to `--k` (default 10) and `retrieval_fused_children`
  to `2 × k`, so that a rank beyond 5 is visible.
  - Parents come from the fused children, so 8 children would cap them at 8.
  - Parents are ordered by their best child's position. Raising both caps therefore
    only appends parents and doesn't reorder the first 5 that production returns, so
    hit@5 measures the production ranking.
  - `hit@5` = an evidence substring is in one of the first 5 parents.
  - `MRR@10` = 1 / rank of the first parent containing evidence, else 0.
  - Unanswerable questions are excluded.
- **Communities:** `CommunityRetriever` with `retrieval_community_min_similarity=0`
  (same `model_copy`), recording
  the top-`retrieval_community_k` similarities and whether each community belongs to
  an evidence document. The report prints both distributions (relevant vs. not) to
  inform the choice of `retrieval_community_min_similarity`. No threshold.

Measuring the retriever on the raw question isolates it from the agent's query
rewriting. The agent-level number is *context recall* below.

### Answer run (`answers.py`)

Each question runs through the production turn code, minus turn recording.

**Where the runner is split.** `ChatTurnRunner` already separates the two parts:

| Method | Does | Writes to the DB |
| --- | --- | --- |
| `stream` / `_run` | `turn` event, `trace_scope("chat_turn", tags=["chat"])`, turn deadline, `finish_turn`, error mapping | Yes (`chat_turn`) |
| `_execute` / `_run_graph` | scope → `load_scope_documents` → `ChatContext` → `graph.astream` with the production config (callbacks, `recursion_limit`, `durability="exit"`, `stream_mode="custom"`) → `status`/`sources`/`token` events | No |

`claim_turn` runs in the API, before the runner.

**The only change to `agents/chat/`:** rename `_execute` to the public `execute`, with a
docstring saying it runs one turn without recording it: no `chat_turn` writes, no
tracing scope, no deadline, and `stream` adds those. No test references `_execute`.

**Rejected alternatives:**
- Copying the context construction and the `astream` call into the eval (~40 lines).
  The eval would silently keep measuring an old configuration after a change to the
  runner (e.g. `recursion_limit` or event mapping), and type checking wouldn't catch
  it.
- Extracting only the context builder. The eval would still have to copy the
  `astream` part.

**Usage in `answers.py`:**

```python
runner = ChatTurnRunner(
    build_chat_graph(create_chat_models(settings), checkpointer=InMemorySaver()),
    read_only_sessions, default_retriever(settings), settings,
)
queue: asyncio.Queue[ChatEvent | None] = asyncio.Queue()
usage = UsageMetadataCallbackHandler()
# A transient ChatThread, never added to a session: it only carries the filters.
thread = ChatThread(id=uuid4(), document_ids=..., company_ticker=...)
with trace_scope("chat_eval", session_id=f"eval-{run_id}", tags=["eval"], ...):
    async with asyncio.timeout(settings.chat_turn_timeout_seconds):
        answer = await runner.execute(
            queue, usage, user_id=owner_id, thread=thread, turn_id=uuid4(), question=q
        )
```

- Every question gets a fresh `thread_id` and `turn_id`, so no history carries over.
- `InMemorySaver` keeps checkpoints out of the dev DB.
- The read-only sessions make any accidental write fail.
- An empty scope can't happen for a valid golden set, because resolution has already
  checked the documents.

Collected per question:
- from the queue: the `sources` events, which give the sources retrieved during the
  turn, and the number of retrieval rounds (`status` events with stage `searching`);
- from `answer`: the content, citations and cited sources;
- from `usage`: the token usage per model.

Questions run sequentially *(proposal)*: simpler, deterministic order, and ~24 turns
take a few minutes. A question that raises (timeout, provider error) is recorded as
`error` and counts as a failure. The run continues.

**Context recall** = an evidence substring is in any source retrieved during the turn.
It is a deterministic check (answerable questions only).

### Judge (`judge.py`, `prompts.py`)

```python
class JudgeVerdict(BaseModel):
    reasoning: str          # first, so the verdict follows the reasoning
    correct: bool           # answer states the expected answer (equivalent figures/units ok)
    grounded: bool          # every factual claim is supported by the cited sources
    declined: bool          # answer says the documents don't contain the information
```

- **Model:** `gemini-3.8-flash` at temperature 0, with the model's default thinking
  level *(proposal: judging benefits from reasoning and the cost is small)*.
  - It is a stable release, not a preview, so the judge doesn't change under the eval
    and runs stay comparable over time.
  - It is a newer version than the answer model (`gemini-3.6-flash`), which reduces
    self-preference. The risk doesn't go away, because both are the same family. The
    judge also sees the expected answer, which limits it further.
  - `gemini-3.1-pro-preview` was considered and rejected for now: it is a preview and
    its standard price couldn't be confirmed.
  - The model name is a module constant overridable with `--judge-model`, not a
    `Settings` field: the app never uses it. The report records the judge model, so
    runs with different judges aren't compared by mistake.
- **Call:** through `ai_request` (deadline `chat_agent_timeout_seconds`, normal
  retries), with `with_structured_output(JudgeVerdict)`. Model name and token usage go
  to the log and the report.
- **Input:**
  - the question and the expected answer (or "not answerable");
  - the generated answer;
  - the **cited** sources' full content, rendered with the same `<source>` escaping as
    `render_sources`.

  The answer and the sources are untrusted content. The prompt keeps them in delimited
  blocks and tells the judge to treat them as data.
- **Per kind:**
  - answerable questions pass when `correct and grounded`;
  - unanswerable questions pass when `declined` (`grounded` must hold if the answer
    still makes claims).
- An answer with no citations is never `grounded` unless it is a refusal. This is
  checked in code, not left to the judge.

### Thresholds and exit code (`report.py`)

Defaults, agreed with Filip on 2026-12-01. They may be adjusted after the first reviewed
run. Each one is a CLI option.

| Metric | Over | Threshold |
| --- | --- | --- |
| `hit@5` (direct retrieval) | answerable | ≥ 0.80 |
| `context_recall` (agent) | answerable | ≥ 0.85 |
| `answer_pass_rate` (`correct and grounded`) | answerable | ≥ 0.80 |
| `grounded_rate` | answerable | ≥ 0.90 |
| `decline_rate` | unanswerable | = 1.0 |
| `errors` | all | = 0 |

MRR@10 and the community distributions are reported without a threshold.

The output has three parts:
- a per-question table on the console (id, kind, rank, recall, judge flags, rounds,
  tokens);
- the summary with pass/fail per threshold;
- the full JSON report in `--output` (default
  `eval-results/<UTC timestamp>.json`, git-ignored). It contains the answers, retrieved
  and cited source ids, verdicts with reasoning, usage, the git commit and the
  retrieval and model settings, so runs can be compared by hand.

Exit codes: `0` when all thresholds pass, `1` when any fails, `2` on a corpus or golden-set
validation problem.

### Tracing (decision 6)

- **Trace scope per question:** `trace_scope("chat_eval", session_id=f"eval-{run_id}",
  user_id=str(user_id), tags=["eval"], metadata={"question_id": …, "kind": …,
  "git_commit": …})`.
- The graph's and the judge's LangChain calls pass `langchain_callbacks()`, so each
  question is one trace with the agent, grader, answer and judge spans.
- After scoring, `record_event("eval_verdict", {...flags as strings})` puts the verdict
  on the trace.
- `shutdown_tracing()` runs at exit so the batch is flushed.
- Without Langfuse keys everything still works, untraced (existing no-op behaviour).

### CLI

```
uv run python -m financial_assistant.evals [--check] [--only ID ...] [--kind KIND ...]
    [--skip-answers] [--k 10] [--judge-model NAME] [--user-id N] [--output PATH]
    [--min-hit-at-5 0.8] [--min-context-recall 0.85] [--min-answer-pass 0.8]
    [--min-grounded 0.9]
```

- `--check`: validate and resolve only, with no model calls (decision 1, step 3).
- `--skip-answers`: retrieval metrics only, costing about 24 embedding calls.
- `--only` / `--kind`: run a subset. Thresholds are still evaluated over the subset.

## External calls & cost

Per answerable question:
- one chat turn: ~$0.011–0.017 (from `hybrid-rag-chat`);
- the judge: ~5k input and ~300 output tokens on `gemini-3.8-flash`, plus thinking
  tokens. At $1.50 / $7.50 per 1M tokens from 2027-01-01 (an introductory
  $0.75 / $3.75 until 2026-12-31) that is about $0.01, or about $0.02 with ~1k thinking
  tokens;
- one or two query embeddings, negligible.

A full run of ~24 questions costs about **$0.50–0.90** and ~400–500k tokens. The run
doesn't count against the per-user daily budget, because that is enforced only by the
API and the eval bypasses the API. `--skip-answers` costs almost nothing.

## Edge cases

- **The dev corpus changes** (document re-uploaded or deleted): resolution fails and
  the script exits with 2. Re-chunking with the same settings gives the same text, so
  evidence substrings keep matching.
- **Evidence split across a parent boundary:** `--check` reports a substring found in
  no parent. Shorten it or pick another passage.
- **The same substring in several documents** (boilerplate): `--check` flags evidence
  that also matches outside the referenced document. A hit counts only in the
  referenced document.
- **Non-determinism:** the answer model runs at temperature 0.2, so pass rates can move
  by a question between runs. The thresholds leave that margin. Repeating runs is a
  possible later addition.
- **Judge failure** (parse or timeout after retries): recorded as `error`, the question
  fails, and the run continues.

## Test plan

Unit tests (`tests/unit/evals/`, fakes only, no DB):
- golden-set validation rules;
- whitespace and case normalization in evidence matching;
- hit@k and MRR on hand-built rankings;
- threshold evaluation and exit codes;
- the judge pass rules per kind, including "no citations → not grounded";
- the JSON report shape.

Integration (`tests/integration/evals/`, `private_database`):
- `corpus.py` resolves refs and rejects missing or ambiguous ones;
- the read-only session refuses an `INSERT`;
- `retrieval.py` computes ranks over seeded chunks (reusing
  `tests/integration/retrieval/seeding.py`).

The answer run and the judge are covered with fake models in a unit test of
`answers.py`, using the same graph fakes as `tests/unit/agents/chat/test_graph.py`
through `ChatTurnRunner.execute`. The test also checks that no `chat_turn` row is
written: no `finish_turn` call. The existing runner tests cover `stream` and don't change
with the rename.

No `llm` test. The script itself is the paid check, run by hand.

## Verification steps

1. `uv run python -m financial_assistant.evals --check`: the golden set validates and
   every document and evidence resolves (exit 0).
2. `uv run python -m financial_assistant.evals --skip-answers`: retrieval metrics only.
   Record hit@5, MRR@10 and the community similarity distributions.
3. A full run, after Filip's OK because it uses paid APIs. Record every metric, the
   cost and the exit code. Open one trace in Langfuse: tag `eval`, the question id in
   metadata, agent/grader/answer/judge spans.
4. Confirm that no rows changed: `chat_turn`, `chat_thread` and `checkpoints` counts
   in the dev DB are the same before and after.
5. Quality gates: ruff, pyright, the fast suite and `-m integration`.

## Documentation to update

- `CLAUDE.md`:
  - Commands: the eval commands (`--check`, `--skip-answers`, full run) and a note that
    the full run costs money;
  - Architecture: `evals/`;
  - remove "the golden-set eval" from "Not implemented yet".
- `.claude/rules/llm-pipeline.md`: replace "no eval command or dataset exists yet" with
  the eval command. Changes to retrieval settings are then verified with
  `--skip-answers` (and a full run for prompt or model changes).
- `hybrid-rag-chat.md`: point its open question 3 to the calibration results.
- `.gitignore`: `eval-results/`.

## Open questions

1. **Judge model: resolved.** `gemini-3.8-flash`, a stable release and a newer version
   than the answer model (see Judge).
2. **Threshold values: resolved.** The defaults in Thresholds and exit code are agreed.
   They may still be adjusted after the first reviewed run.
3. **Reusing the runner: resolved.** Make `ChatTurnRunner._execute` public as
   `execute` and call it from the eval (see Answer run). Copying ~40 lines of turn
   execution and extracting only the context builder were rejected.
4. **Branch base: resolved.** `feat/chat-golden-set-eval` branches from `main` after
   `hybrid-rag-chat` merged (PR #26).
