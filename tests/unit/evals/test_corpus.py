import pytest
from sqlalchemy.engine import make_url

from financial_assistant.evals.corpus import (
    CorpusError,
    ParentText,
    SnapshotInfo,
    check_evidence,
    eval_database_url,
    require_eval_database,
    snapshot_problems,
)
from financial_assistant.evals.golden_set import DocumentRef, normalize
from tests.utils import ACME_10K, EVIDENCE, golden_question

pytestmark = pytest.mark.unit

ACME = DocumentRef.model_validate(ACME_10K)


def test_eval_url_appends_suffix_and_keeps_other_url_parts():
    url = make_url("postgresql+psycopg://app:x@db:5433/finance?sslmode=disable").set(
        password="p@ss:w/rd%#"
    )

    derived = make_url(eval_database_url(url.render_as_string(False)))

    assert derived.database == "finance_eval"
    assert derived.drivername == "postgresql+psycopg"
    assert derived.username == "app"
    assert derived.password == "p@ss:w/rd%#"
    assert (derived.host, derived.port) == ("db", 5433)
    assert derived.query == {"sslmode": "disable"}


def test_eval_url_is_idempotent():
    url = eval_database_url("postgresql+psycopg://app:secret@db:5432/finance")
    assert eval_database_url(url) == url


def test_eval_url_needs_a_database_name():
    with pytest.raises(ValueError, match="no database name"):
        eval_database_url("postgresql+psycopg://app:secret@db:5432")


@pytest.mark.parametrize("database", ["finance", "finance_test", "finance_eval_x"])
def test_a_database_without_the_eval_suffix_is_refused(database):
    with pytest.raises(CorpusError, match="Refusing to run"):
        require_eval_database(f"postgresql+psycopg://app:secret@db/{database}")


def test_an_eval_database_is_accepted():
    require_eval_database("postgresql+psycopg://app:secret@db/finance_eval")


def test_a_restored_snapshot_at_head_has_no_problems():
    info = SnapshotInfo("finance_eval", "eval-2026-12-02.dump", "abc")
    assert snapshot_problems(info, "abc") == []


def test_a_missing_comment_and_another_revision_are_problems():
    problems = snapshot_problems(SnapshotInfo("finance_eval", None, "old"), "new")
    assert len(problems) == 2
    assert "no snapshot comment" in problems[0]
    assert "eval_snapshot.sh restore" in problems[0]
    assert "'old'" in problems[1]
    assert "alembic upgrade head" in problems[1]


def _parent(parent_id: int, document_id: int, content: str) -> ParentText:
    return ParentText(id=parent_id, document_id=document_id, text=normalize(content))


def test_evidence_found_in_its_document_passes_the_check():
    parents = [_parent(1, 7, f"Intro. {EVIDENCE}."), _parent(2, 8, "Other text")]
    assert check_evidence([golden_question()], {ACME: 7}, parents) == ([], [])


def test_evidence_found_nowhere_in_its_document_is_an_error():
    parents = [_parent(1, 8, EVIDENCE)]
    errors, warnings = check_evidence([golden_question()], {ACME: 7}, parents)
    assert errors == [
        "acme-revenue evidence[0]: not found in any parent of ACME 10-K 2025"
    ]
    assert warnings == ["acme-revenue evidence[0]: also found in documents 8"]


def test_evidence_also_found_in_another_document_is_a_warning():
    parents = [
        _parent(1, 7, EVIDENCE),
        _parent(2, 9, EVIDENCE),
        _parent(3, 8, EVIDENCE),
    ]
    errors, warnings = check_evidence([golden_question()], {ACME: 7}, parents)
    assert errors == []
    assert warnings == ["acme-revenue evidence[0]: also found in documents 8, 9"]
