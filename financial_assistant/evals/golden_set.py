"""The golden questions (golden_set.json) and evidence matching."""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from ..models.document import DocumentType

GOLDEN_SET_PATH = Path(__file__).with_name("golden_set.json")
MIN_EVIDENCE_CHARS = 20
# Transcripts can't be committed (copyright): only short quotes.
MAX_TRANSCRIPT_EVIDENCE_CHARS = 200

QuestionKind = Literal[
    "single", "disambiguation", "comparison", "filtered", "unanswerable"
]


def normalize(text: str) -> str:
    """
    Collapse whitespace and fold case. PDF extraction often splits lines inside
    numbers and table cells, so evidence is matched on this form on both sides.
    """
    return " ".join(text.split()).casefold()


class GoldenSetError(Exception):
    """The golden set is invalid or a selection names unknown questions."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = list(problems)


class DocumentRef(BaseModel):
    """A document by what it is, never by id: ids change when it is re-uploaded."""

    company_ticker: str
    document_type: DocumentType
    year: int

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Pydantic hashes frozen models already; explicit, so type checkers know it.
    def __hash__(self) -> int:
        return hash((self.company_ticker, self.document_type, self.year))

    def __str__(self) -> str:
        return f"{self.company_ticker} {self.document_type.value} {self.year}"


class EvidenceRef(BaseModel):
    document: DocumentRef
    # Verbatim substring of a parent chunk of `document`.
    substring: str
    # The fact this quote supports. Quotes of one fact are alternatives, and every
    # fact must be found (e.g. both figures of a comparison). Unlabelled quotes
    # are all alternatives for a single fact.
    fact: str | None = None

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _check_length(self) -> Self:
        length = len(normalize(self.substring))
        if length < MIN_EVIDENCE_CHARS:
            raise ValueError(
                f"evidence must have at least {MIN_EVIDENCE_CHARS} characters"
            )
        if (
            self.document.document_type == DocumentType.EARNINGS_CALL_TRANSCRIPT
            and length > MAX_TRANSCRIPT_EVIDENCE_CHARS
        ):
            raise ValueError(
                "transcript evidence must have at most "
                f"{MAX_TRANSCRIPT_EVIDENCE_CHARS} characters"
            )
        return self


class GoldenQuestion(BaseModel):
    id: str
    question: str
    kind: QuestionKind
    # Thread filters, as POST /chat/threads would set them.
    thread_documents: list[DocumentRef] | None = None
    thread_ticker: str | None = None
    # None only for "unanswerable".
    expected_answer: str | None
    # One quote per fact must be found (see EvidenceRef.fact). Empty for
    # "unanswerable".
    evidence: list[EvidenceRef]

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _check_kind(self) -> Self:
        if self.kind == "unanswerable":
            if self.expected_answer is not None or self.evidence:
                raise ValueError(
                    "an unanswerable question has no expected_answer and no evidence"
                )
        elif self.expected_answer is None or not self.evidence:
            raise ValueError(
                "an answerable question needs an expected_answer and evidence"
            )
        if self.kind == "filtered" and not (
            self.thread_documents or self.thread_ticker
        ):
            raise ValueError(
                "a filtered question needs thread_documents or thread_ticker"
            )
        labelled = {evidence.fact is not None for evidence in self.evidence}
        if len(labelled) > 1:
            # A missing label would silently form a fact of its own.
            raise ValueError("either every evidence quote has a fact or none has")
        return self

    @property
    def answerable(self) -> bool:
        return self.kind != "unanswerable"

    @property
    def facts(self) -> set[str | None]:
        """The facts an answer needs; {None} when the quotes are unlabelled."""
        return {evidence.fact for evidence in self.evidence}

    def document_refs(self) -> set[DocumentRef]:
        """Every document the question references (thread filters and evidence)."""
        refs = {evidence.document for evidence in self.evidence}
        refs.update(self.thread_documents or ())
        return refs


class GoldenSet(BaseModel):
    questions: list[GoldenQuestion]

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        duplicates = sorted(
            question_id
            for question_id, count in Counter(q.id for q in self.questions).items()
            if count > 1
        )
        if duplicates:
            raise ValueError(f"duplicate question ids: {', '.join(duplicates)}")
        return self


def matched_facts(
    question: GoldenQuestion,
    content: str,
    document_id: int,
    document_ids: Mapping[DocumentRef, int],
) -> set[str | None]:
    """The facts whose quotes `content` of `document_id` holds. A quote only counts
    in the document it refers to, never in another one."""
    text = normalize(content)
    return {
        evidence.fact
        for evidence in question.evidence
        if document_ids[evidence.document] == document_id
        and normalize(evidence.substring) in text
    }


def covers_evidence(
    question: GoldenQuestion,
    passages: Iterable[tuple[str, int]],
    document_ids: Mapping[DocumentRef, int],
) -> bool:
    """True if the (content, document id) passages together hold every fact."""
    found: set[str | None] = set()
    for content, document_id in passages:
        found |= matched_facts(question, content, document_id, document_ids)
    return bool(question.evidence) and found == question.facts


def load_golden_set(path: Path = GOLDEN_SET_PATH) -> GoldenSet:
    return GoldenSet.model_validate_json(path.read_text(encoding="utf-8"))


def select_questions(
    golden_set: GoldenSet,
    *,
    only: Iterable[str] | None = None,
    kinds: Iterable[str] | None = None,
) -> list[GoldenQuestion]:
    """The questions matching --only and --kind; unknown ids are an error."""
    questions = golden_set.questions
    if only:
        wanted = set(only)
        unknown = sorted(wanted - {question.id for question in questions})
        if unknown:
            raise GoldenSetError([f"Unknown question id: {qid}" for qid in unknown])
        questions = [question for question in questions if question.id in wanted]
    if kinds:
        allowed = set(kinds)
        questions = [question for question in questions if question.kind in allowed]
    return questions
