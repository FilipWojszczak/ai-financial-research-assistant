# ai-financial-research-assistant

GraphRAG research assistant for financial documents. Pipeline: document ingestion → chunking → LLM entity/relationship extraction → knowledge graph in PostgreSQL + pgvector → Louvain community detection → hybrid retrieval (BM25 + dense) → LangGraph agent answering questions.

<!--
Notatki dla Filipa (komentarze HTML są usuwane, zanim plik trafi do Claude, więc nie zużywają kontekstu):
- Trzymaj ten plik poniżej ~150 linii. Dopisuj regułę dopiero wtedy, gdy Claude drugi raz popełni ten sam błąd.
- Reguły dla konkretnych katalogów są w .claude/rules/ (ładują się tylko przy pracy z pasującymi plikami).
- Procedury (checklisty, workflowy) trzymaj w .claude/skills/, nie tutaj.
-->

## Environment

- Postgres + pgvector: compose service `db` (ParadeDB pg17, which provides pgvector and BM25), host port 5433 → container 5432. The app builds the URL from `POSTGRES_*` in `.env` (or `DATABASE_URL_OVERRIDE`), see `database_url` in `financial_assistant/core/config.py`. RabbitMQ (`rabbitmq` service) is configured the same way via `RABBITMQ_*`.
- When adding a new setting, update `.env.example` and the settings model together.
- `<POSTGRES_DB>_eval` (same server, next to `_test`): the golden-set eval's corpus, restored from a local, git-ignored `pg_dump` file in `eval-snapshots/`. The eval only opens read-only transactions on it and refuses any database name without `_eval`.

## MCP servers

Registered per machine by `scripts/install_mcp.sh` (local scope, credentials from `.env`). Use them instead of ad hoc Python/SQL scripts or CLI clients; if a server is missing, ask the user to run the script and restart Claude Code.

- `postgres` (Postgres MCP Pro, `--access-mode=restricted`, dev database): read-only transactions, 30 s per query. Schema and indexes: `list_objects`, `get_object_details`; read-only queries: `execute_sql`; estimated plans: `EXPLAIN …` through `execute_sql` (names the index used; `explain_query` omits index names). Restricted mode rejects `pdb.score`, so explain BM25 queries through the app's session. It also rejects `EXPLAIN ANALYZE` (also `analyze=true`) and `SET` (e.g. `hnsw.ef_search`), so measure real row counts and timings through the app's session (`uv run python …`), calling `configure_dense_search` (`retrieval/chunks.py`) in the same transaction, as retrieval does. `pg_stat_statements` is loaded (`get_top_queries`); `hypopg` is not, so hypothetical indexes and `analyze_*_indexes` don't work. It cannot write: schema changes go through Alembic, data changes through the app or admin scripts. It does not reach `_test` (recreated by pytest) or `_eval`.
- `langfuse` (langfuse-mcp, `--read-only`): traces of chat turns (tag `chat`, session = thread id, user = user id), ingestion (tag `ingestion`, session `document-<id>`) and eval runs (tag `eval`). `fetch_traces`/`fetch_trace` for a run's steps, model calls and token usage, `find_exceptions` for errors. Searches look back at most 7 days, so an empty result may only mean older traces; `query_metrics` with `from_timestamp` reaches further (aggregates only), and `fetch_trace` takes a trace ID of any age. Traces capture full inputs and outputs, but the default `compact` output cuts long fields and `fetch_trace` omits observations: pass `include_observations=true` and, for full text, `output_mode="full_json_string"`.
- Both return real document content and user data: use it for diagnosis, never copy it into code, tests, fixtures, commits or specs.

## Commands

- Sync dependencies: `uv sync`
- Register the project's MCP servers (dev container, once per machine or after changing `.env`): `scripts/install_mcp.sh`
- Unit tests: `uv run pytest -m unit -q`
- Fast tests (no network, no DB): `uv run pytest -m "not llm and not db" -x -q` (unit tests plus env-gated tests that skip without services)
- Integration tests (Postgres must be running; also RabbitMQ with `RUN_RABBITMQ_TESTS=1`): `uv run pytest -m integration -x -q`
- E2E tests (Postgres + RabbitMQ): `RUN_INGESTION_TESTS=1 uv run pytest -m e2e -x -q`
- Single test: `uv run pytest tests/path/test_file.py::test_name -x -q`
- DB tests (Postgres must be running): `uv run pytest -m db -x -q`
- Lint & format: `uv run ruff check --fix . && uv run ruff format .`
- Type check: `uv run pyright`
- Run the API: `uv run uvicorn financial_assistant.api.server:app --reload --host 0.0.0.0 --port 8000`
- Run ingestion / graph build: `docker compose up -d` starts the `migrate`, `broker-init`, `worker`, `outbox`, `failure-reconciler` and `storage-cleanup` services; ingestion is triggered by uploading a PDF through the API.
- Admin scripts (orphaned documents, purging deleted users): see "Admin scripts" in `README.md`.
- Migrations: `uv run alembic revision --autogenerate -m "<msg>"`, `uv run alembic upgrade head`, then `uv run python -m financial_assistant.services.setup_checkpointer` (LangGraph checkpointer tables, not managed by Alembic; idempotent)
- Golden-set eval (`financial_assistant/evals/`, spec `docs/specs/chat-golden-set-eval.md`; exit 0 pass, 1 threshold failed, 2 corpus/golden-set problem, 3 crash):
  - validate and resolve, no model calls: `uv run python -m financial_assistant.evals --check`
  - retrieval metrics only (~1 embedding call per question): `... --skip-answers`
  - full run: `uv run python -m financial_assistant.evals`. **Costs money (~$0.50–0.90, chat + judge): ask the user first.** Reports go to `eval-results/`.
  - snapshot, **on the host** (needs the Docker CLI): `scripts/eval_snapshot.sh create` (dump dev → `eval-snapshots/eval-<date>.dump` → `_eval`), `scripts/eval_snapshot.sh restore <file>` (recreate `_eval` from a dump). After a migration: `DATABASE_URL_OVERRIDE=<eval URL> uv run alembic upgrade head`, or a new snapshot.
- Test tiers (`unit`, `integration`, `e2e`, `llm`), markers, fixtures and env gates are described in `.claude/rules/tests.md`.
- DB tests never touch the dev database: `tests/conftest.py` points `DATABASE_URL_OVERRIDE` at `<POSTGRES_DB>_test` on the same server and migrates it once per session. If that migration fails after a branch switch (the test DB is at a revision missing from the branch), ask user to run `DROP DATABASE "<POSTGRES_DB>_test" WITH (FORCE)` and rerun pytest.

## Architecture

- `financial_assistant/api`: FastAPI app (`server.py`), routers for auth, documents and chat. The lifespan builds the checkpointer, chat graph and `ChatTurnRunner` and stores them on `app.state`, read through `api/dependencies/chat.py`. `core`: settings, DB session/pools, Celery app, RabbitMQ messaging, outbox, document storage, auth (`security.py`: password hashing, JWT), Langfuse tracing (`tracing.py`: no-op without keys). `models`/`schemas`: SQLAlchemy and Pydantic. `services`: `python -m` process entrypoints run by compose (`configure_broker`, `setup_checkpointer`, `publish_outbox`, `reconcile_ingestion`, `cleanup_storage`) and admin scripts (`publish_orphaned_documents`, `purge_deleted_users`). `alembic/`: migrations.
- Upload flow is transactional-outbox based: the API stores the PDF and a `document_outbox` row, `services/publish_outbox.py` publishes it to RabbitMQ, and the Celery task in `tasks/document_ingestion.py` runs `ai/document_ingestion.py` (acks late, one document locked with `FOR NO KEY UPDATE NOWAIT`). `services/reconcile_ingestion.py` and `services/cleanup_storage.py` are loop services.
- Account deletion (`core/accounts.py`): `owner_id IS NULL` means public, so a user who still owns documents is tombstoned (anonymized, inactive, `user.deleted_at` set) instead of deleted; `User.documents` uses `passive_deletes="all"`, so deleting such a user raises `IntegrityError` rather than publishing the documents. Chat threads, turns and checkpoints are deleted explicitly in both cases.
- `ai/`: `document_ingestion` (PDF → parent/child chunks → embeddings), `graph_extraction` (LLM entities/relationships), `community_detection` (networkx, Louvain, plus LLM community summaries), `checkpoints` (reuse AI results of failed attempts), `requests` (timeouts/retries for model calls, `embed_texts`/`embed_query`), `embeddings` (the single embedding model).
- `retrieval/`: hybrid search. `chunks` runs BM25 (ParadeDB, `child_chunk_bm25_idx`) and dense (`<=>`, HNSW `ix_child_chunk_embedding`) over `child_chunk`, fuses them with RRF (`fusion`) and expands to `parent_chunk`. `communities` runs dense search over `graph_community` summaries. `hybrid` embeds the query once and runs the retrievers in sequence. `scope.accessible_documents` is the only place that encodes access control.
- `agents/chat/`: LangGraph agent `prepare → agent → tools → grade → … → generate`, with at most `chat_max_retrieval_rounds` retrieval rounds and a streamed, cited answer. `runner.ChatTurnRunner` runs a turn in its own task and feeds SSE events to `POST /chat/threads/{id}/messages`. `turns`: the one-running-turn-per-thread guard (partial unique index on `chat_turn`), the daily per-user token budget and usage accounting. State is checkpointed by `AsyncPostgresSaver` on the pool from `init_langgraph_pool`. Prompts live in `prompts.py`.
- Models: Gemini via `langchain-google-genai`; chat models are settings (`chat_agent_model`, `chat_grader_model`, `chat_answer_model`); embeddings `models/gemini-embedding-001` at 768 dims (`Vector(768)` in `models/document.py` and `models/graph.py`).
- `evals/`: golden-set eval of the chat on the `_eval` snapshot. `golden_set.json` holds the questions with verbatim evidence (reviewed by hand); `retrieval` ranks parents directly (hit@5, MRR@10, community similarities); `answers` runs each question through `ChatTurnRunner.execute` (no `chat_turn` writes, in-memory checkpoints) with a recording retriever for context recall; `judge` scores answers with `gemini-3.8-flash` (prompt in `prompts.py`; changing it or the model needs recalibration, see the spec).
- Not implemented yet: web search and entity retrievers.

## Compact instructions

When compacting, keep: the current branch, the list of modified files, the verification commands used, and any failing tests with their error messages.
