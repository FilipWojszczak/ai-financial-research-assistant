import json

import pytest
from pydantic import ValidationError

from financial_assistant.evals.golden_set import (
    GOLDEN_SET_PATH,
    DocumentRef,
    GoldenSet,
    GoldenSetError,
    covers_evidence,
    load_golden_set,
    matched_facts,
    normalize,
    select_questions,
)
from financial_assistant.models.document import DocumentType
from tests.utils import ACME_10K, EVIDENCE, golden_question

pytestmark = pytest.mark.unit

ACME = DocumentRef.model_validate(ACME_10K)
TRANSCRIPT = {
    "company_ticker": "ACME",
    "document_type": "earnings_call_transcript",
    "year": 2025,
}


def test_normalize_collapses_whitespace_and_case():
    assert normalize("  Revenue\n was  $5\tBILLION ") == "revenue was $5 billion"


def test_a_valid_question_and_its_document_refs():
    thread = {"company_ticker": "ACME", "document_type": "10-Q", "year": 2025}
    question = golden_question(kind="filtered", thread_documents=[thread])
    assert question.answerable
    assert question.document_refs() == {ACME, DocumentRef.model_validate(thread)}


def test_document_refs_are_hashable_and_equal_by_value():
    assert {ACME, DocumentRef.model_validate(ACME_10K)} == {ACME}
    assert str(ACME) == "ACME 10-K 2025"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"expected_answer": None}, "answerable question needs"),
        ({"evidence": []}, "answerable question needs"),
        (
            {"kind": "unanswerable", "expected_answer": "x", "evidence": []},
            "unanswerable question has no",
        ),
        ({"kind": "filtered"}, "filtered question needs"),
        (
            {"evidence": [{"document": ACME_10K, "substring": "  too   short  "}]},
            "at least 20",
        ),
        (
            {"evidence": [{"document": TRANSCRIPT, "substring": "x" * 201}]},
            "at most 200",
        ),
        ({"unknown_field": 1}, "Extra inputs"),
    ],
)
def test_validation_rules(overrides, message):
    with pytest.raises(ValidationError, match=message):
        golden_question(**overrides)


def test_an_unanswerable_question_without_evidence_is_valid():
    question = golden_question(kind="unanswerable")
    assert not question.answerable
    assert question.document_refs() == set()


def test_a_long_quote_from_a_filing_is_allowed():
    golden_question(evidence=[{"document": ACME_10K, "substring": "y" * 500}])


def test_question_ids_must_be_unique():
    question = golden_question().model_dump()
    with pytest.raises(ValidationError, match="duplicate question ids: acme-revenue"):
        GoldenSet.model_validate({"questions": [question, question]})


def test_select_questions_by_id_and_kind():
    golden_set = GoldenSet(
        questions=[
            golden_question(id="a"),
            golden_question(id="b", kind="unanswerable"),
            golden_question(id="c"),
        ]
    )
    assert [q.id for q in select_questions(golden_set, only=["a", "b"])] == ["a", "b"]
    assert [q.id for q in select_questions(golden_set, kinds=["single"])] == ["a", "c"]
    assert [q.id for q in select_questions(golden_set)] == ["a", "b", "c"]


def test_select_questions_rejects_unknown_ids():
    with pytest.raises(GoldenSetError) as error:
        select_questions(GoldenSet(questions=[golden_question()]), only=["nope"])
    assert error.value.problems == ["Unknown question id: nope"]


def test_evidence_matches_normalized_text_in_its_own_document_only():
    question = golden_question()
    content = f"Highlights.\n{EVIDENCE.upper().replace(' ', '\n  ')}, up 10%."
    assert matched_facts(question, content, 7, {ACME: 7}) == {None}
    assert matched_facts(question, content, 8, {ACME: 7}) == set()
    assert matched_facts(question, "Revenue was $4 billion", 7, {ACME: 7}) == set()


ACME_10Q = {"company_ticker": "ACME", "document_type": "10-Q", "year": 2025}
QUARTER = "Quarterly revenue was $1.4 billion in Q3"
COMPARISON = {
    "kind": "comparison",
    "evidence": [
        {"fact": "year", "document": ACME_10K, "substring": EVIDENCE},
        {
            "fact": "year",
            "document": ACME_10K,
            "substring": "Annual revenue: $5.0 billion",
        },
        {"fact": "quarter", "document": ACME_10Q, "substring": QUARTER},
    ],
}
DOCUMENTS = {ACME: 7, DocumentRef.model_validate(ACME_10Q): 8}


def test_unlabelled_quotes_are_alternatives_for_one_fact():
    question = golden_question(
        evidence=[
            {"document": ACME_10K, "substring": EVIDENCE},
            {"document": ACME_10K, "substring": "Annual revenue: $5.0 billion"},
        ]
    )
    assert question.facts == {None}
    assert covers_evidence(question, [("Annual revenue: $5.0 billion", 7)], DOCUMENTS)


def test_every_fact_needs_one_of_its_quotes():
    question = golden_question(**COMPARISON)
    assert question.facts == {"year", "quarter"}
    # Either alternative of "year" works, but "quarter" is needed too.
    assert not covers_evidence(question, [(EVIDENCE, 7)], DOCUMENTS)
    assert covers_evidence(question, [(EVIDENCE, 7), (QUARTER, 8)], DOCUMENTS)
    assert covers_evidence(
        question, [("Annual revenue: $5.0 billion", 7), (QUARTER, 8)], DOCUMENTS
    )
    # The quarter's quote counts only in the 10-Q.
    assert not covers_evidence(question, [(EVIDENCE, 7), (QUARTER, 7)], DOCUMENTS)


def test_an_unanswerable_question_is_never_covered():
    question = golden_question(kind="unanswerable")
    assert not covers_evidence(question, [(EVIDENCE, 7)], DOCUMENTS)


def test_fact_labels_are_all_or_nothing():
    evidence = [
        {"fact": "year", "document": ACME_10K, "substring": EVIDENCE},
        {"document": ACME_10Q, "substring": QUARTER},
    ]
    with pytest.raises(ValidationError, match="every evidence quote has a fact"):
        golden_question(kind="comparison", evidence=evidence)


def test_load_golden_set_reads_the_file(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps({"questions": [golden_question().model_dump()]}))
    loaded = load_golden_set(path)
    assert loaded.questions[0].evidence[0].document.document_type == (
        DocumentType.ANNUAL_REPORT
    )


def test_the_committed_golden_set_is_valid():
    load_golden_set(GOLDEN_SET_PATH)
