"""
Direct retrieval metrics: the question text goes straight to the retrievers, which
isolates them from the agent's query rewriting. No LLM calls, one query embedding.
"""

from collections.abc import Mapping, Sequence

from langchain_core.embeddings import Embeddings
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..ai.requests import embed_query
from ..core.config import Settings
from ..retrieval.chunks import ChunkRetriever
from ..retrieval.communities import CommunityRetriever
from ..retrieval.types import ChunkSource, RetrievalScope
from .golden_set import DocumentRef, GoldenQuestion, matched_facts


class CommunityHit(BaseModel):
    community_id: int
    document_id: int
    similarity: float
    # The community belongs to a document the question's evidence comes from.
    evidence_document: bool


class RetrievalMeasurement(BaseModel):
    # Ranked parent chunks, best first (at most k).
    parent_ids: list[int]
    # 1-based rank of the first parent with evidence; None if none of the k has it.
    rank: int | None
    # The same, over the parents the production settings return (for hit@5).
    production_rank: int | None
    communities: list[CommunityHit]


def question_scope(
    question: GoldenQuestion, user_id: int, document_ids: Mapping[DocumentRef, int]
) -> RetrievalScope:
    """The scope POST /chat/threads would give a thread with the question's filters."""
    thread_documents = question.thread_documents
    return RetrievalScope(
        user_id=user_id,
        document_ids=(
            None
            if thread_documents is None
            else tuple(document_ids[ref] for ref in thread_documents)
        ),
        company_ticker=question.thread_ticker,
    )


def first_evidence_rank(
    question: GoldenQuestion,
    parents: Sequence[ChunkSource],
    document_ids: Mapping[DocumentRef, int],
) -> int | None:
    """The rank at which the parents so far hold every fact of the question, so a
    comparison only counts once both of its figures have been found."""
    found: set[str | None] = set()
    for rank, parent in enumerate(parents, start=1):
        found |= matched_facts(
            question, parent.content, parent.document_id, document_ids
        )
        if question.evidence and found == question.facts:
            return rank
    return None


def hit_at(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def reciprocal_rank(rank: int | None, k: int) -> float:
    """1 / rank within the first k, else 0 (one question's share of MRR@k)."""
    return 1 / rank if rank is not None and rank <= k else 0.0


async def measure_retrieval(
    session_factory: async_sessionmaker[AsyncSession],
    embeddings: Embeddings,
    settings: Settings,
    question: GoldenQuestion,
    scope: RetrievalScope,
    document_ids: Mapping[DocumentRef, int],
    *,
    k: int,
) -> RetrievalMeasurement:
    # Production keeps only the parents of its first retrieval_fused_children fused
    # children, which may be fewer than retrieval_max_parents. The extended list
    # reaches further, so its first 5 can hold parents production never returns:
    # hit@5 uses the production list, MRR@10 the extended one.
    production = ChunkRetriever(settings)
    extended = ChunkRetriever(
        settings.model_copy(
            update={"retrieval_max_parents": k, "retrieval_fused_children": 2 * k}
        )
    )
    # Floor 0: every top-k summary is recorded, to calibrate the floor.
    communities = CommunityRetriever(
        settings.model_copy(update={"retrieval_community_min_similarity": 0.0})
    )
    query_embedding = await embed_query(embeddings, question.question)
    async with session_factory() as session:
        returned = await production.search(
            session, question.question, query_embedding, scope
        )
        parents = await extended.search(
            session, question.question, query_embedding, scope
        )
        summaries = await communities.search(
            session, question.question, query_embedding, scope
        )
    evidence_documents = {
        document_ids[evidence.document] for evidence in question.evidence
    }
    return RetrievalMeasurement(
        parent_ids=[parent.parent_chunk_id for parent in parents],
        rank=first_evidence_rank(question, parents, document_ids),
        production_rank=first_evidence_rank(question, returned, document_ids),
        communities=[
            CommunityHit(
                community_id=summary.community_id,
                document_id=summary.document_id,
                similarity=summary.similarity,
                evidence_document=summary.document_id in evidence_documents,
            )
            for summary in summaries
        ],
    )
