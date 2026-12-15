---
paths:
  - "alembic/**"
  - "financial_assistant/models/**"
  - "financial_assistant/core/db.py"
  - "financial_assistant/core/outbox.py"
---

# Database rules (project-specific)

- Migrations: `uv run alembic revision --autogenerate -m "<msg>"`, then review the generated file, then `uv run alembic upgrade head`. Indexes that are not declared in the SQLAlchemy models (like the ParadeDB BM25 index, `USING bm25`) are invisible to autogenerate: write them by hand with `op.execute`, with a matching `DROP INDEX IF EXISTS` in `downgrade` (see `95900fffcf36`).
- The LangGraph checkpointer tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`) are created by `python -m financial_assistant.services.setup_checkpointer` (run by the compose `migrate` service after `alembic upgrade head`), never by Alembic: `alembic/env.py` ignores them.
- Vector indexes: `ix_child_chunk_embedding` (HNSW, `vector_cosine_ops`, declared on `ChildChunk`) is the only one, so dense queries over `child_chunk` must order by `<=>`. `graph_community.embedding` and `entity.embedding` have none.
- Inspect the live schema with the `postgres` MCP server (see `CLAUDE.md`), not by reading old migrations: after `alembic upgrade head`, check the new tables, constraints and hand-written indexes with `get_object_details`; for a changed dense query, check with `EXPLAIN` through `execute_sql` that it still hits `ix_child_chunk_embedding`. The server rejects `pdb.score`, so explain BM25 queries (`child_chunk_bm25_idx`) through the app's session (`uv run python …`).
- Naming: singular snake_case tables (`document`, `child_chunk`, `entity_relationship`); indexes `ix_<table>_<column>`, BM25 indexes `<table>_bm25_idx`; unique constraints `uix_<…>`; Postgres enums `<name>_enum`.
