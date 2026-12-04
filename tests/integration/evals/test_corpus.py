"""corpus.py against Postgres: resolution, the snapshot checks, read-only sessions."""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from financial_assistant.evals.corpus import (
    CorpusError,
    alembic_head,
    create_read_only_engine,
    load_parents,
    prepare_corpus,
    read_snapshot_info,
    resolve_documents,
    resolve_user,
    snapshot_problems,
)
from financial_assistant.evals.golden_set import DocumentRef
from financial_assistant.models.document import DocumentStatus, DocumentType
from tests.integration.retrieval.seeding import Seeder, axis
from tests.utils import EVIDENCE, golden_question

pytestmark = pytest.mark.integration


def ref(ticker: str, document_type: DocumentType, year: int = 2025) -> DocumentRef:
    return DocumentRef(company_ticker=ticker, document_type=document_type, year=year)


ACME_10K = ref("ACME", DocumentType.ANNUAL_REPORT)
ACME_10Q = ref("ACME", DocumentType.QUARTERLY_REPORT)
ACME_8K = ref("ACME", DocumentType.CURRENT_REPORT)
BETA_10K = ref("BETA", DocumentType.ANNUAL_REPORT)


async def _document(seed: Seeder, document_ref: DocumentRef, **kwargs) -> int:
    seeded = await seed.document(
        [[("Some text.", axis(0))]],
        company_ticker=document_ref.company_ticker,
        document_type=document_ref.document_type,
        year=document_ref.year,
        **kwargs,
    )
    return seeded.id


async def test_refs_resolve_to_their_completed_document(seed, private_database):
    owner = await seed.user("owner@example.com")
    acme = await _document(seed, ACME_10K, owner_id=owner)
    # A failed upload of the same document doesn't make it ambiguous.
    await _document(seed, ACME_10K, owner_id=owner, status=DocumentStatus.FAILED)
    lower = ref("acme", DocumentType.ANNUAL_REPORT)
    async with private_database.factory() as session:
        resolved = await resolve_documents(session, [ACME_10K])
        assert (await resolve_documents(session, [lower]))[lower].id == acme
    assert resolved[ACME_10K].id == acme
    assert resolved[ACME_10K].owner_id == owner


async def test_missing_ambiguous_and_unfinished_refs_are_all_reported(
    seed, private_database
):
    first = await _document(seed, ACME_10Q)
    second = await _document(seed, ACME_10Q)
    processing = await _document(seed, ACME_8K, status=DocumentStatus.PROCESSING)
    async with private_database.factory() as session:
        with pytest.raises(CorpusError) as error:
            await resolve_documents(session, [ACME_10Q, ACME_8K, BETA_10K])
    assert error.value.problems == [
        f"ACME 10-Q 2025: ambiguous, completed documents {first}, {second}",
        f"ACME 8-K 2025: not completed: {processing} (processing)",
        "BETA 10-K 2025: no such document",
    ]


async def test_the_user_is_the_single_owner(seed, private_database):
    owner = await seed.user("owner@example.com")
    await _document(seed, ACME_10K, owner_id=owner)
    await _document(seed, BETA_10K)  # Public: readable by the owner too.
    async with private_database.factory() as session:
        resolved = await resolve_documents(session, [ACME_10K, BETA_10K])
        assert await resolve_user(session, resolved.values()) == owner


async def test_several_owners_need_an_override(seed, private_database):
    first = await seed.user("first@example.com")
    second = await seed.user("second@example.com")
    await _document(seed, ACME_10K, owner_id=first)
    await _document(seed, BETA_10K, owner_id=second)
    async with private_database.factory() as session:
        resolved = await resolve_documents(session, [ACME_10K, BETA_10K])
        with pytest.raises(CorpusError, match="several owners"):
            await resolve_user(session, resolved.values())
        # The override can't read the other user's document either.
        with pytest.raises(CorpusError) as error:
            await resolve_user(session, resolved.values(), override=first)
    assert error.value.problems == [
        f"BETA 10-K 2025: owned by user {second}, not readable by user {first}"
    ]


async def test_a_tombstoned_owner_is_refused(seed, private_database):
    owner = await seed.user("gone@example.com", tombstoned=True)
    await _document(seed, ACME_10K, owner_id=owner)
    async with private_database.factory() as session:
        resolved = await resolve_documents(session, [ACME_10K])
        with pytest.raises(CorpusError, match="inactive or deleted"):
            await resolve_user(session, resolved.values())


async def test_load_parents_covers_only_what_the_user_can_read(seed, private_database):
    owner = await seed.user("owner@example.com")
    other = await seed.user("other@example.com")
    mine = await _document(seed, ACME_10K, owner_id=owner)
    await _document(seed, ACME_10Q, owner_id=other)
    async with private_database.factory() as session:
        parents = await load_parents(session, owner)
    assert [(parent.document_id, parent.text) for parent in parents] == [
        (mine, "some text.")
    ]


async def test_snapshot_info_of_a_database_without_a_comment(session: AsyncSession):
    # The test database: migrated to head, never restored by the snapshot script.
    info = await read_snapshot_info(session)
    assert info.database.endswith("_test")
    assert info.snapshot is None
    assert info.revision == alembic_head()

    problems = snapshot_problems(info, alembic_head())
    assert len(problems) == 1
    assert "no snapshot comment" in problems[0]
    assert len(snapshot_problems(info, "another-head")) == 2


async def test_prepare_corpus_stops_at_the_snapshot_checks(session: AsyncSession):
    with pytest.raises(CorpusError, match="no snapshot comment"):
        await prepare_corpus(
            session, all_questions=[golden_question()], selected=[golden_question()]
        )


async def test_read_only_sessions_refuse_writes(migrated_database: str):
    engine = create_read_only_engine(migrated_database)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with factory() as session:
            # The retrievers' transaction-local HNSW settings still work.
            await session.execute(
                text("SELECT set_config('hnsw.ef_search', '50', true)")
            )
            assert await session.scalar(text("SHOW transaction_read_only")) == "on"
        async with factory() as session:
            with pytest.raises(DBAPIError, match="read-only transaction"):
                await session.execute(
                    text(
                        'INSERT INTO "user" (email, hashed_password, is_active) '
                        "VALUES ('eval@example.com', 'x', true)"
                    )
                )
    finally:
        await engine.dispose()


async def test_evidence_resolves_in_its_document_through_the_whole_check(
    seed, private_database
):
    """prepare_corpus minus the snapshot checks, which the test DB can't pass."""
    owner = await seed.user("owner@example.com")
    acme = await seed.document(
        [[(f"Results. {EVIDENCE}.", axis(0))]], owner_id=owner, company_ticker="ACME"
    )
    async with private_database.factory() as session:
        resolved = await resolve_documents(session, [ACME_10K])
        user_id = await resolve_user(session, resolved.values())
        parents = await load_parents(session, user_id)
    assert resolved[ACME_10K].id == acme.id
    assert any(EVIDENCE.lower() in parent.text for parent in parents)
