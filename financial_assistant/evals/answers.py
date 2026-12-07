"""Run one golden question through the production turn code, minus turn recording."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from uuid import uuid4

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages.ai import UsageMetadata
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..agents.chat.graph import ChatGraph
from ..agents.chat.runner import ChatTurnRunner
from ..agents.chat.state import NumberedSource
from ..core.config import Settings
from ..models import ChatThread
from ..models.document import DocumentType
from ..retrieval.hybrid import HybridRetriever
from ..retrieval.types import ChunkSource, CommunitySource, RetrievalScope
from ..schemas.chat import ChatEvent, StatusEvent
from .golden_set import DocumentRef, GoldenQuestion, covers_evidence


class SearchCall(BaseModel):
    """One search_documents call as it reached the retriever."""

    query: str
    # The scope's filters: the thread's ticker or what the agent narrowed to.
    company_ticker: str | None
    document_type: DocumentType | None
    year: int | None
    # Chunk sources it returned.
    chunks: int


class RecordingRetriever(HybridRetriever):
    """
    Delegates every search and keeps what it returned. The `sources` events in the
    queue carry 300-character excerpts without chunk ids, too little for an evidence
    check, so context recall is measured here instead.
    """

    def __init__(self, inner: HybridRetriever) -> None:
        # The parent's state is unused: every search goes to `inner`.
        self._inner = inner
        self.retrieved: list[ChunkSource | CommunitySource] = []
        self.searches: list[SearchCall] = []

    async def search(
        self, session: AsyncSession, query: str, scope: RetrievalScope
    ) -> list[ChunkSource | CommunitySource]:
        found = await self._inner.search(session, query, scope)
        # Parallel tool calls share one event loop, so these can't interleave.
        self.retrieved.extend(found)
        self.searches.append(
            SearchCall(
                query=query,
                company_ticker=scope.company_ticker,
                document_type=scope.document_type,
                year=scope.year,
                chunks=sum(isinstance(source, ChunkSource) for source in found),
            )
        )
        return found


@dataclass(frozen=True)
class AnswerRun:
    content: str
    citations: list[int]
    # The cited sources, with full content.
    cited: list[NumberedSource]
    # Every source any search of the turn returned, duplicates included.
    retrieved: list[ChunkSource | CommunitySource]
    # tools → grade passes; one `grading` status event each.
    rounds: int
    # search_documents calls; one `searching` status event each. Includes calls
    # whose filters left nothing to search, which never reach the retriever.
    searches: int
    # The calls that reached the retriever, with their filters.
    search_calls: list[SearchCall]
    usage: dict[str, UsageMetadata]


def _drain(queue: asyncio.Queue[ChatEvent | None]) -> list[ChatEvent]:
    events = []
    while not queue.empty():
        event = queue.get_nowait()
        if event is not None:
            events.append(event)
    return events


def _stages(events: Sequence[ChatEvent]) -> list[str]:
    return [event.data.stage for event in events if isinstance(event.data, StatusEvent)]


@dataclass(frozen=True)
class AnswerRunner:
    # Its checkpointer must not write to the eval database: InMemorySaver.
    graph: ChatGraph
    # Read-only sessions on the eval database.
    session_factory: async_sessionmaker[AsyncSession]
    retriever: HybridRetriever
    settings: Settings

    async def run(
        self,
        question: GoldenQuestion,
        *,
        user_id: int,
        document_ids: Mapping[DocumentRef, int],
    ) -> AnswerRun:
        """A fresh thread and turn id per question, so no history carries over."""
        recorder = RecordingRetriever(self.retriever)
        runner = ChatTurnRunner(
            self.graph, self.session_factory, recorder, self.settings
        )
        queue: asyncio.Queue[ChatEvent | None] = asyncio.Queue()
        usage = UsageMetadataCallbackHandler()
        thread_documents = question.thread_documents
        # Transient, never added to a session: it only carries the thread filters.
        thread = ChatThread(
            id=uuid4(),
            document_ids=(
                None
                if thread_documents is None
                else [document_ids[ref] for ref in thread_documents]
            ),
            company_ticker=question.thread_ticker,
        )
        async with asyncio.timeout(self.settings.chat_turn_timeout_seconds):
            answer = await runner.execute(
                queue,
                usage,
                user_id=user_id,
                thread=thread,
                turn_id=uuid4(),
                question=question.question,
            )
        stages = _stages(_drain(queue))
        return AnswerRun(
            content=answer["content"],
            citations=list(answer["citations"]),
            cited=list(answer["sources"]),
            retrieved=list(recorder.retrieved),
            rounds=stages.count("grading"),
            searches=stages.count("searching"),
            search_calls=list(recorder.searches),
            usage=dict(usage.usage_metadata),
        )


def context_recall(
    question: GoldenQuestion,
    retrieved: Sequence[ChunkSource | CommunitySource],
    document_ids: Mapping[DocumentRef, int],
) -> bool:
    """Every fact's evidence in some chunk retrieved during the turn, each quote in
    its own document."""
    return covers_evidence(
        question,
        (
            (source.content, source.document_id)
            for source in retrieved
            if isinstance(source, ChunkSource)
        ),
        document_ids,
    )


def citation_hit(
    question: GoldenQuestion,
    cited: Sequence[NumberedSource],
    document_ids: Mapping[DocumentRef, int],
) -> bool:
    """Every fact's evidence in some cited chunk, each quote in its own document."""
    return context_recall(question, [item["source"] for item in cited], document_ids)
