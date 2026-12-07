"""measure_retrieval over seeded chunks and communities, with a fixed query vector."""

import pytest
from langchain_core.embeddings import Embeddings

from financial_assistant.core.config import get_settings
from financial_assistant.evals.golden_set import DocumentRef
from financial_assistant.evals.retrieval import measure_retrieval
from financial_assistant.models.document import DocumentType
from financial_assistant.retrieval.types import RetrievalScope
from tests.integration.retrieval.seeding import vector
from tests.utils import ACME_10K, EVIDENCE, golden_question

pytestmark = pytest.mark.integration

ACME = DocumentRef.model_validate(ACME_10K)
QUERY = vector(1.0)


class FixedEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [QUERY for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return QUERY


def near(closeness: float) -> list[float]:
    """Cosine similarity to QUERY decreases as `closeness` decreases."""
    return vector(closeness, 1 - closeness)


async def test_ranks_communities_and_the_evidence_document(seed, private_database):
    owner = await seed.user("owner@example.com")
    # The same sentence in the 10-Q ranks first, but only the 10-K's counts.
    quarterly = await seed.document(
        [[(EVIDENCE, near(1.0))]],
        owner_id=owner,
        company_ticker="ACME",
        document_type=DocumentType.QUARTERLY_REPORT,
    )
    annual = await seed.document(
        [
            [("Margins were stable.", near(0.9))],
            [(f"Highlights: {EVIDENCE}.", near(0.8))],
            [("Unrelated risk factors.", near(0.1))],
        ],
        owner_id=owner,
        company_ticker="ACME",
    )
    annual_community = await seed.community(annual.id, "Revenue", near(0.95))
    quarterly_community = await seed.community(quarterly.id, "Quarter", near(0.2))
    # Words BM25 finds nowhere, so the ranking is the dense one.
    question = golden_question(question="Zyx qwv?")

    measurement = await measure_retrieval(
        private_database.factory,
        FixedEmbeddings(),
        get_settings(),
        question,
        RetrievalScope(user_id=owner),
        {ACME: annual.id},
        k=10,
    )

    assert measurement.parent_ids == [
        quarterly.parent_ids[0],
        *annual.parent_ids,
    ]
    assert measurement.rank == 3
    assert measurement.production_rank == 3
    assert [
        (hit.community_id, hit.evidence_document) for hit in measurement.communities
    ] == [(annual_community, True), (quarterly_community, False)]
    assert measurement.communities[0].similarity > measurement.communities[1].similarity


async def test_k_raises_the_parent_cap_beyond_production(seed, private_database):
    owner = await seed.user("owner@example.com")
    parents = [[(f"Passage {index}.", near(1 - index / 20))] for index in range(8)]
    parents.append([(EVIDENCE, near(0.5))])
    annual = await seed.document(parents, owner_id=owner, company_ticker="ACME")
    question = golden_question(question="Zyx qwv?")

    measurement = await measure_retrieval(
        private_database.factory,
        FixedEmbeddings(),
        get_settings(),
        question,
        RetrievalScope(user_id=owner),
        {ACME: annual.id},
        k=10,
    )

    # Production stops at 5 parents; the eval sees the evidence at rank 9.
    assert get_settings().retrieval_max_parents == 5
    assert measurement.parent_ids == annual.parent_ids
    assert measurement.rank == 9
    assert measurement.production_rank is None


async def test_hit_at_5_uses_the_parents_production_returns(seed, private_database):
    owner = await seed.user("owner@example.com")

    # Two parents with 4 close children each fill production's 8 fused children,
    # so production returns 2 parents; the extended list reaches the evidence.
    def children(parent: int) -> list[tuple[str, list[float]]]:
        return [
            (f"Passage {parent}.{child}.", near(1 - (4 * parent + child) / 100))
            for child in range(4)
        ]

    annual = await seed.document(
        [children(0), children(1), [(EVIDENCE, near(0.5))]],
        owner_id=owner,
        company_ticker="ACME",
    )
    settings = get_settings()
    assert settings.retrieval_fused_children == 8

    measurement = await measure_retrieval(
        private_database.factory,
        FixedEmbeddings(),
        settings,
        golden_question(question="Zyx qwv?"),
        RetrievalScope(user_id=owner),
        {ACME: annual.id},
        k=10,
    )

    assert measurement.parent_ids == annual.parent_ids
    assert measurement.rank == 3
    assert measurement.production_rank is None


async def test_the_scope_limits_the_ranking(seed, private_database):
    owner = await seed.user("owner@example.com")
    other = await seed.user("other@example.com")
    await seed.document(
        [[(EVIDENCE, near(1.0))]], owner_id=other, company_ticker="ACME"
    )

    measurement = await measure_retrieval(
        private_database.factory,
        FixedEmbeddings(),
        get_settings(),
        golden_question(question="Zyx qwv?"),
        RetrievalScope(user_id=owner),
        {ACME: -1},
        k=10,
    )

    assert measurement.parent_ids == []
    assert measurement.rank is None
    assert measurement.communities == []
