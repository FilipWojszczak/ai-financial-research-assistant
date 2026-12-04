import pytest

from financial_assistant.evals.golden_set import DocumentRef
from financial_assistant.evals.retrieval import (
    first_evidence_rank,
    hit_at,
    question_scope,
    reciprocal_rank,
)
from financial_assistant.retrieval.types import RetrievalScope
from tests.utils import ACME_10K, EVIDENCE, chunk_source, golden_question

pytestmark = pytest.mark.unit

ACME = DocumentRef.model_validate(ACME_10K)
# chunk_source() puts every chunk in document 1.
DOCUMENTS = {ACME: 1}


def test_the_rank_is_the_first_parent_with_evidence():
    parents = [
        chunk_source(10, content="Nothing here"),
        chunk_source(11, content=f"Results: {EVIDENCE}."),
        chunk_source(12, content=EVIDENCE),
    ]
    assert first_evidence_rank(golden_question(), parents, DOCUMENTS) == 2


def test_a_comparison_ranks_where_its_last_fact_is_found():
    quarter = "Quarterly revenue was $1.4 billion in Q3"
    question = golden_question(
        kind="comparison",
        evidence=[
            {"fact": "year", "document": ACME_10K, "substring": EVIDENCE},
            {"fact": "quarter", "document": ACME_10K, "substring": quarter},
        ],
    )
    parents = [
        chunk_source(10, content=EVIDENCE),
        chunk_source(11, content="Nothing here"),
        chunk_source(12, content=quarter),
    ]
    assert first_evidence_rank(question, parents, DOCUMENTS) == 3
    assert first_evidence_rank(question, parents[:2], DOCUMENTS) is None


def test_evidence_in_another_document_has_no_rank():
    parents = [chunk_source(10, content=EVIDENCE)]
    assert first_evidence_rank(golden_question(), parents, {ACME: 2}) is None


@pytest.mark.parametrize(
    ("rank", "hit", "rr"),
    [
        (1, True, 1.0),
        (5, True, 0.2),
        (6, False, 1 / 6),
        (10, False, 0.1),
        # Past the MRR cutoff: no credit, like a miss.
        (11, False, 0.0),
        (None, False, 0.0),
    ],
)
def test_hit_at_5_and_reciprocal_rank_at_10(rank, hit, rr):
    assert hit_at(rank, 5) is hit
    assert reciprocal_rank(rank, 10) == pytest.approx(rr)


def test_the_scope_carries_the_thread_filters():
    thread = {"company_ticker": "ACME", "document_type": "10-Q", "year": 2025}
    question = golden_question(
        kind="filtered", thread_documents=[thread], thread_ticker="ACME"
    )
    documents = {ACME: 1, DocumentRef.model_validate(thread): 4}
    assert question_scope(question, 9, documents) == RetrievalScope(
        user_id=9, document_ids=(4,), company_ticker="ACME"
    )


def test_a_question_without_filters_searches_everything_the_user_can_read():
    assert question_scope(golden_question(), 9, DOCUMENTS) == RetrievalScope(user_id=9)
