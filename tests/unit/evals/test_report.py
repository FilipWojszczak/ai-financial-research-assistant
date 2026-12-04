import json
from datetime import UTC, datetime
from types import EllipsisType

import pytest

from financial_assistant.evals.judge import JudgeVerdict
from financial_assistant.evals.report import (
    EvalReport,
    JudgeResult,
    QuestionResult,
    SourceId,
    Thresholds,
    community_similarities,
    compute_metrics,
    evaluate_thresholds,
    exit_code,
    format_console,
    report_settings,
    write_report,
)
from financial_assistant.evals.retrieval import CommunityHit, RetrievalMeasurement
from tests.utils import chat_settings, chunk_source, community_source

pytestmark = pytest.mark.unit


def judged(passed: bool, grounded: bool = True) -> JudgeResult:
    return JudgeResult(
        verdict=JudgeVerdict(
            reasoning="r", correct=passed, grounded=grounded, declined=False
        ),
        grounded=grounded,
        passed=passed,
        usage={"judge-model": {"input_tokens": 100, "output_tokens": 10}},
    )


def result(
    question_id: str,
    *,
    kind: str = "single",
    rank: int | None = 1,
    production_rank: int | None | EllipsisType = ...,
    recall: bool | None = True,
    judge: JudgeResult | None = None,
    errors: list[str] | None = None,
    communities: list[CommunityHit] | None = None,
) -> QuestionResult:
    answerable = kind != "unanswerable"
    return QuestionResult(
        id=question_id,
        kind=kind,  # pyright: ignore[reportArgumentType]
        question="Q?",
        expected_answer="A" if answerable else None,
        retrieval=RetrievalMeasurement(
            parent_ids=[1, 2],
            rank=rank,
            # By default production returns the evidence at the same rank, if within 5.
            production_rank=(
                (rank if rank is not None and rank <= 5 else None)
                if production_rank is ...
                else production_rank
            ),
            communities=communities or [],
        ),
        answer="A [1]",
        citations=[1],
        rounds=1,
        searches=1,
        context_recall=recall if answerable else None,
        citation_hit=recall if answerable else None,
        chat_usage={"chat-model": {"input_tokens": 1000, "output_tokens": 50}},
        judge=judge,
        errors=errors or [],
    )


RESULTS = [
    result("a", rank=1, judge=judged(True)),
    result("b", rank=3, judge=judged(True)),
    result("c", rank=None, recall=False, judge=judged(False, grounded=False)),
    result("d", rank=6, judge=judged(True)),
    result("e", kind="unanswerable", rank=None, judge=judged(True)),
]


def test_metrics_over_answerable_and_unanswerable_questions():
    metrics = compute_metrics(RESULTS, answers_ran=True)
    assert metrics["hit_at_5"].value == pytest.approx(2 / 4)
    assert metrics["mrr_at_10"].value == pytest.approx((1 + 1 / 3 + 1 / 6) / 4)
    assert metrics["context_recall"].value == pytest.approx(3 / 4)
    assert metrics["citation_hit"].value == pytest.approx(3 / 4)
    assert metrics["answer_pass_rate"].value == pytest.approx(3 / 4)
    assert metrics["grounded_rate"].value == pytest.approx(3 / 4)
    assert metrics["decline_rate"].value == 1.0
    assert metrics["errors"].value == 0


def test_hit_at_5_counts_only_what_production_returns():
    # Rank 4 in the extended list, but production's 8 fused children covered only
    # 3 parents, so the user never sees the evidence.
    metrics = compute_metrics(
        [result("a", rank=4, production_rank=None), result("b", rank=2)],
        answers_ran=False,
    )
    assert metrics["hit_at_5"].value == pytest.approx(1 / 2)
    assert metrics["mrr_at_10"].value == pytest.approx((1 / 4 + 1 / 2) / 2)


def test_mrr_at_10_ignores_ranks_past_10():
    # With --k 20 a rank past 10 is possible; MRR@10 counts it as a miss.
    metrics = compute_metrics(
        [result("a", rank=1), result("b", rank=12)], answers_ran=False
    )
    assert metrics["mrr_at_10"].value == pytest.approx(1 / 2)
    assert metrics["mrr_at_10"].numerator == pytest.approx(1)


def test_an_errored_question_counts_as_a_miss_and_an_error():
    errored = result("x", rank=None, recall=None, errors=["answer: TimeoutError: "])
    metrics = compute_metrics([*RESULTS[:2], errored], answers_ran=True)
    assert metrics["hit_at_5"].denominator == 3
    assert metrics["answer_pass_rate"].value == pytest.approx(2 / 3)
    assert metrics["errors"].value == 1


def test_thresholds_pass_fail_and_skip():
    metrics = compute_metrics(RESULTS, answers_ran=True)
    checks = {
        check.metric: check for check in evaluate_thresholds(metrics, Thresholds())
    }
    assert checks["hit_at_5"].status == "fail"
    assert checks["context_recall"].status == "fail"
    assert checks["decline_rate"].status == "pass"
    assert checks["errors"].status == "pass"
    assert exit_code(list(checks.values())) == 1

    lenient = Thresholds(
        min_hit_at_5=0.5,
        min_context_recall=0.75,
        min_answer_pass=0.75,
        min_grounded=0.75,
    )
    assert exit_code(evaluate_thresholds(metrics, lenient)) == 0


def test_answer_thresholds_are_skipped_with_skip_answers():
    metrics = compute_metrics(RESULTS, answers_ran=False)
    assert "answer_pass_rate" not in metrics
    statuses = {
        check.metric: check.status
        for check in evaluate_thresholds(metrics, Thresholds(min_hit_at_5=0.5))
    }
    assert statuses == {
        "hit_at_5": "pass",
        "context_recall": "skipped",
        "answer_pass_rate": "skipped",
        "grounded_rate": "skipped",
        "decline_rate": "skipped",
        "errors": "pass",
    }


def test_a_subset_without_unanswerable_questions_skips_the_decline_rate():
    metrics = compute_metrics(RESULTS[:2], answers_ran=True)
    assert metrics["decline_rate"].value is None
    checks = evaluate_thresholds(metrics, Thresholds())
    assert {c.metric: c.status for c in checks}["decline_rate"] == "skipped"


def test_community_similarities_are_split_by_evidence_document():
    hits = [
        CommunityHit(
            community_id=1, document_id=1, similarity=0.8, evidence_document=True
        ),
        CommunityHit(
            community_id=2, document_id=2, similarity=0.4, evidence_document=False
        ),
        CommunityHit(
            community_id=3, document_id=2, similarity=0.6, evidence_document=False
        ),
    ]
    summary = community_similarities([result("a", communities=hits)])
    assert summary["relevant"].values == [0.8]
    assert (summary["other"].min, summary["other"].median, summary["other"].max) == (
        0.4,
        0.5,
        0.6,
    )


def test_source_ids():
    assert SourceId.of(chunk_source(5)) == SourceId(kind="chunk", id=5, document_id=1)
    assert SourceId.of(community_source(6)) == SourceId(
        kind="community", id=6, document_id=1
    )


def test_report_settings_hold_no_secrets():
    settings = report_settings(chat_settings())
    assert settings["retrieval_max_parents"] == 5
    assert settings["chat_answer_model"]
    assert not any("secret" in name or "password" in name for name in settings)


def test_report_settings_need_no_rabbitmq_configuration():
    # broker_url raises without RabbitMQ settings; the eval must not depend on it.
    settings = chat_settings(
        rabbitmq_user=None,
        rabbitmq_password=None,
        rabbitmq_vhost=None,
        rabbitmq_host=None,
        rabbitmq_url_override=None,
    )
    assert report_settings(settings)["retrieval_max_parents"] == 5


def _report(results: list[QuestionResult]) -> EvalReport:
    metrics = compute_metrics(results, answers_ran=True)
    thresholds = evaluate_thresholds(metrics, Thresholds())
    now = datetime(2026, 12, 2, tzinfo=UTC)
    return EvalReport(
        run_id="20261202T000000Z",
        started_at=now,
        finished_at=now,
        git_commit="abc",
        git_dirty=False,
        snapshot="eval-2026-12-02.dump",
        alembic_revision="ba807050d3e4",
        user_id=1246,
        user_id_overridden=False,
        judge_model="judge-model",
        k=10,
        skip_answers=False,
        only=None,
        kinds=None,
        settings={"retrieval_max_parents": 5},
        metrics=metrics,
        thresholds=thresholds,
        community_similarities=community_similarities(results),
        disagreements=["c"],
        questions=results,
        exit_code=exit_code(thresholds),
    )


def test_the_json_report_shape(tmp_path):
    path = tmp_path / "nested" / "report.json"
    write_report(_report(RESULTS), path)

    data = json.loads(path.read_text())
    assert {
        "run_id",
        "git_commit",
        "snapshot",
        "alembic_revision",
        "judge_model",
        "settings",
        "metrics",
        "thresholds",
        "community_similarities",
        "disagreements",
        "questions",
        "exit_code",
    } <= data.keys()
    question = data["questions"][0]
    assert question["retrieval"]["rank"] == 1
    assert question["judge"]["verdict"]["reasoning"] == "r"
    assert question["chat_usage"]["chat-model"]["input_tokens"] == 1000
    assert data["metrics"]["hit_at_5"] == {
        "value": 0.5,
        "numerator": 2,
        "denominator": 4,
    }
    assert EvalReport.model_validate(data) == _report(RESULTS)


def test_the_console_output_lists_questions_thresholds_and_disagreements():
    errored = result("x", errors=["judge: ValueError: bad"])
    output = format_console(_report([*RESULTS, errored]))
    lines = output.splitlines()
    assert lines[0].split()[:3] == ["id", "kind", "rank"]
    assert any(line.startswith("a ") and "1160" in line for line in lines)
    assert any(line.startswith("x ") and "ERR" in line for line in lines)
    assert "  FAIL    hit_at_5" in output
    assert "Judge/citation disagreements (review by hand): c" in output
    assert "Error in x: judge: ValueError: bad" in output
    assert output.endswith("Exit code 1")
