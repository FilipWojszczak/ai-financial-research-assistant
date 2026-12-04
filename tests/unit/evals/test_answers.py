"""The eval's answer run through ChatTurnRunner.execute, with fake models."""

from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from financial_assistant.agents.chat.context import ScopeDocument
from financial_assistant.agents.chat.graph import build_chat_graph
from financial_assistant.agents.chat.state import chat_serializer, merge_sources
from financial_assistant.evals.answers import (
    AnswerRunner,
    RecordingRetriever,
    SearchCall,
    citation_hit,
    context_recall,
)
from financial_assistant.evals.golden_set import DocumentRef
from financial_assistant.models.document import DocumentType
from financial_assistant.retrieval.types import RetrievalScope
from tests.utils import (
    ACME_10K,
    EVIDENCE,
    FakeHybridRetriever,
    chat_settings,
    chunk_source,
    community_source,
    fake_chat_models,
    fake_session_factory,
    golden_question,
    tool_call_message,
)

pytestmark = pytest.mark.unit

_RUNNER = "financial_assistant.agents.chat.runner"
ACME = DocumentRef.model_validate(ACME_10K)
ACME_10Q = DocumentRef(
    company_ticker="ACME", document_type=DocumentType.QUARTERLY_REPORT, year=2025
)
# chunk_source() and community_source() put everything in document 1.
DOCUMENTS = {ACME: 1, ACME_10Q: 2}
EVIDENCE_CHUNK = chunk_source(11, content=f"Results. {EVIDENCE}, up 10%.")
OTHER_CHUNK = chunk_source(12, content="Margins were stable.")
ANSWER = [{"answer": "Revenue was $5 billion [2].", "cited_refs": [2]}]


@pytest.fixture
def finish():
    with patch(f"{_RUNNER}.finish_turn", new_callable=AsyncMock) as mock:
        yield mock


@pytest.fixture(autouse=True)
def scope_documents():
    document = ScopeDocument(
        id=1,
        filename="a.pdf",
        company_ticker="ACME",
        document_type=DocumentType.ANNUAL_REPORT,
        year=2025,
    )
    with patch(
        f"{_RUNNER}.load_scope_documents",
        new=AsyncMock(return_value=((document,), 0)),
    ) as mock:
        yield mock


def _runner(models, retriever: FakeHybridRetriever) -> AnswerRunner:
    graph = build_chat_graph(
        models, checkpointer=InMemorySaver(serde=chat_serializer())
    )
    return AnswerRunner(
        graph, fake_session_factory(), cast(Any, retriever), chat_settings()
    )


async def test_a_turn_is_collected_without_being_recorded(finish):
    models = fake_chat_models([tool_call_message("revenue", "margins")], answer=ANSWER)
    retriever = FakeHybridRetriever([OTHER_CHUNK, EVIDENCE_CHUNK, community_source(3)])
    question = golden_question()

    run = await _runner(models, retriever).run(
        question, user_id=7, document_ids=DOCUMENTS
    )

    assert run.content == "Revenue was $5 billion [2]."
    assert run.citations == [2]
    assert [item["source"] for item in run.cited] == [EVIDENCE_CHUNK]
    # Two searches in one round, each returning the scripted sources.
    assert (run.rounds, run.searches) == (1, 2)
    # Parallel tool calls are recorded as they finish, in no fixed order.
    assert sorted((call.query, call.chunks) for call in run.search_calls) == [
        ("margins", 2),
        ("revenue", 2),
    ]
    assert run.retrieved == 2 * [OTHER_CHUNK, EVIDENCE_CHUNK, community_source(3)]
    assert context_recall(question, run.retrieved, DOCUMENTS)
    assert citation_hit(question, run.cited, DOCUMENTS)
    finish.assert_not_called()


async def test_the_thread_filters_reach_the_search_scope(finish):
    models = fake_chat_models([tool_call_message("revenue")], answer=ANSWER)
    retriever = FakeHybridRetriever([EVIDENCE_CHUNK])
    question = golden_question(
        kind="filtered", thread_documents=[ACME_10Q.model_dump()], thread_ticker="ACME"
    )

    await _runner(models, retriever).run(question, user_id=7, document_ids=DOCUMENTS)

    [(_, scope)] = retriever.calls
    assert scope == RetrievalScope(user_id=7, document_ids=(2,), company_ticker="ACME")


async def test_the_agents_filters_are_recorded_with_each_search(finish):
    models = fake_chat_models(
        [tool_call_message("revenue", document_type="10-K", year=2025)], answer=ANSWER
    )
    question = golden_question(thread_ticker="ACME")

    run = await _runner(models, FakeHybridRetriever([EVIDENCE_CHUNK])).run(
        question, user_id=7, document_ids=DOCUMENTS
    )

    assert run.search_calls == [
        SearchCall(
            query="revenue",
            company_ticker="ACME",
            document_type=DocumentType.ANNUAL_REPORT,
            year=2025,
            chunks=1,
        )
    ]


async def test_a_search_with_conflicting_filters_is_counted_but_not_recorded(finish):
    # The thread is scoped to ACME; the agent asks for BETA: nothing to search.
    models = fake_chat_models(
        [tool_call_message("revenue", company_ticker="BETA")], answer=ANSWER
    )
    question = golden_question(thread_ticker="ACME")

    run = await _runner(models, FakeHybridRetriever([EVIDENCE_CHUNK])).run(
        question, user_id=7, document_ids=DOCUMENTS
    )

    assert run.searches == 1
    assert run.search_calls == []


async def test_each_run_starts_a_new_conversation(finish):
    models = fake_chat_models([tool_call_message("revenue")], answer=ANSWER)
    runner = _runner(models, FakeHybridRetriever([EVIDENCE_CHUNK]))
    for _ in range(2):
        run = await runner.run(golden_question(), user_id=7, document_ids=DOCUMENTS)
        assert run.retrieved == [EVIDENCE_CHUNK]
    # No history: the second turn's agent prompt holds only the system prompt and
    # the question.
    agent_requests = cast(Any, models.agent).requests
    assert len(agent_requests[-1]) == 2


async def test_the_recording_retriever_returns_what_it_delegates_to():
    inner = FakeHybridRetriever([EVIDENCE_CHUNK], [OTHER_CHUNK])
    recorder = RecordingRetriever(cast(Any, inner))
    scope = RetrievalScope(user_id=1)
    assert await recorder.search(cast(Any, None), "a", scope) == [EVIDENCE_CHUNK]
    assert await recorder.search(cast(Any, None), "b", scope) == [OTHER_CHUNK]
    assert recorder.retrieved == [EVIDENCE_CHUNK, OTHER_CHUNK]


def test_context_recall_counts_only_chunks_of_the_evidence_document():
    question = golden_question()
    assert not context_recall(question, [OTHER_CHUNK], DOCUMENTS)
    # Same text, but the chunk belongs to document 1 and the evidence to document 2.
    assert not context_recall(question, [EVIDENCE_CHUNK], {ACME: 2})


def test_evidence_only_in_an_uncited_source_is_no_citation_hit():
    question = golden_question()
    cited = merge_sources([], [OTHER_CHUNK])
    assert context_recall(question, [OTHER_CHUNK, EVIDENCE_CHUNK], DOCUMENTS)
    assert not citation_hit(question, cited, DOCUMENTS)


def test_a_comparison_needs_every_fact_retrieved_and_cited():
    question = golden_question(
        kind="comparison",
        evidence=[
            {"fact": "annual", "document": ACME_10K, "substring": EVIDENCE},
            {
                "fact": "quarter",
                "document": ACME_10Q.model_dump(),
                "substring": "Margins were stable.",
            },
        ],
    )
    quarter_chunk = OTHER_CHUNK.model_copy(update={"document_id": 2})
    assert not context_recall(question, [EVIDENCE_CHUNK], DOCUMENTS)
    assert context_recall(question, [EVIDENCE_CHUNK, quarter_chunk], DOCUMENTS)
    cited_one = merge_sources([], [EVIDENCE_CHUNK])
    assert not citation_hit(question, cited_one, DOCUMENTS)
    cited_both = merge_sources([], [EVIDENCE_CHUNK, quarter_chunk])
    assert citation_hit(question, cited_both, DOCUMENTS)


def test_evidence_in_a_cited_source_of_another_document_is_no_citation_hit():
    other_document = EVIDENCE_CHUNK.model_copy(update={"document_id": 2})
    cited = merge_sources([], [other_document])
    assert not citation_hit(golden_question(), cited, DOCUMENTS)
