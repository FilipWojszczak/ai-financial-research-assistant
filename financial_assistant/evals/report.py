"""Per-question results, aggregate metrics, thresholds, console output and JSON."""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, Field

from ..core.config import Settings
from ..retrieval.types import ChunkSource, CommunitySource
from .answers import SearchCall
from .golden_set import QuestionKind
from .judge import JudgeVerdict
from .retrieval import RetrievalMeasurement, hit_at, reciprocal_rank

type Usage = dict[str, dict[str, Any]]

MRR_CUTOFF = 10


class SourceId(BaseModel):
    kind: Literal["chunk", "community"]
    # Parent chunk id or community id.
    id: int
    document_id: int

    @classmethod
    def of(cls, source: ChunkSource | CommunitySource) -> Self:
        if isinstance(source, ChunkSource):
            return cls(
                kind="chunk", id=source.parent_chunk_id, document_id=source.document_id
            )
        return cls(
            kind="community", id=source.community_id, document_id=source.document_id
        )


class JudgeResult(BaseModel):
    verdict: JudgeVerdict
    # The verdict's `grounded` after the "no citations → not grounded" rule.
    grounded: bool
    passed: bool
    usage: Usage


class QuestionResult(BaseModel):
    id: str
    kind: QuestionKind
    question: str
    expected_answer: str | None
    retrieval: RetrievalMeasurement | None = None
    answer: str | None = None
    citations: list[int] = Field(default_factory=list)
    cited_sources: list[SourceId] = Field(default_factory=list)
    retrieved_sources: list[SourceId] = Field(default_factory=list)
    rounds: int | None = None
    searches: int | None = None
    # The agent's queries and filters, as they finished (parallel calls in no fixed
    # order): why a passage was or wasn't found.
    search_calls: list[SearchCall] = Field(default_factory=list)
    context_recall: bool | None = None
    citation_hit: bool | None = None
    chat_usage: Usage = Field(default_factory=dict)
    judge: JudgeResult | None = None
    # The judge and citation_hit disagree; listed for manual review.
    disagreement: bool = False
    # "<stage>: <exception>"; any error fails the question.
    errors: list[str] = Field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return self.kind != "unanswerable"

    @property
    def rank(self) -> int | None:
        return None if self.retrieval is None else self.retrieval.rank

    @property
    def production_rank(self) -> int | None:
        return None if self.retrieval is None else self.retrieval.production_rank


class Metric(BaseModel):
    value: float | None
    numerator: float
    denominator: int


class ThresholdResult(BaseModel):
    metric: str
    value: float | None
    comparison: Literal[">=", "=="]
    threshold: float
    status: Literal["pass", "fail", "skipped"]


class SimilaritySummary(BaseModel):
    count: int
    min: float | None
    median: float | None
    max: float | None
    values: list[float]


class EvalReport(BaseModel):
    run_id: str
    started_at: datetime
    finished_at: datetime
    git_commit: str | None
    git_dirty: bool | None
    snapshot: str | None
    alembic_revision: str | None
    user_id: int
    user_id_overridden: bool
    judge_model: str | None
    k: int
    skip_answers: bool
    only: list[str] | None
    kinds: list[str] | None
    settings: dict[str, Any]
    metrics: dict[str, Metric]
    thresholds: list[ThresholdResult]
    # Top community similarities of the evidence documents vs. all others, to
    # calibrate retrieval_community_min_similarity.
    community_similarities: dict[Literal["relevant", "other"], SimilaritySummary]
    disagreements: list[str]
    questions: list[QuestionResult]
    exit_code: int


@dataclass(frozen=True)
class Thresholds:
    min_hit_at_5: float = 0.8
    min_context_recall: float = 0.85
    min_answer_pass: float = 0.8
    min_grounded: float = 0.9


def report_settings(settings: Settings) -> dict[str, Any]:
    """The retrieval and chat settings of the run; no secrets."""
    # Plain fields only: dumping everything evaluates computed fields such as
    # broker_url, which raises without RabbitMQ settings the eval doesn't need.
    names = {
        name
        for name in Settings.model_fields
        if name.startswith(("retrieval_", "chat_"))
    }
    return settings.model_dump(mode="json", include=names)


def _rate(flags: Sequence[bool | None], denominator: int) -> Metric:
    hits = sum(1 for flag in flags if flag)
    return Metric(
        value=hits / denominator if denominator else None,
        numerator=hits,
        denominator=denominator,
    )


def compute_metrics(
    results: Sequence[QuestionResult], *, answers_ran: bool
) -> dict[str, Metric]:
    """
    Errored questions stay in the denominators, so an error counts as a miss. A rate
    over no questions (a --kind subset, --skip-answers) has value None.
    """
    answerable = [result for result in results if result.answerable]
    unanswerable = [result for result in results if not result.answerable]
    ranks = [result.rank for result in answerable]
    # Cut at 10 whatever --k is: a rank past 10 counts as a miss.
    reciprocal_ranks = sum(reciprocal_rank(rank, MRR_CUTOFF) for rank in ranks)
    metrics = {
        "hit_at_5": _rate(
            [hit_at(result.production_rank, 5) for result in answerable],
            len(answerable),
        ),
        "mrr_at_10": Metric(
            value=reciprocal_ranks / len(answerable) if answerable else None,
            numerator=reciprocal_ranks,
            denominator=len(answerable),
        ),
    }
    if answers_ran:
        judged = [result.judge for result in answerable]
        metrics |= {
            "context_recall": _rate(
                [result.context_recall for result in answerable], len(answerable)
            ),
            "citation_hit": _rate(
                [result.citation_hit for result in answerable], len(answerable)
            ),
            "answer_pass_rate": _rate(
                [judge is not None and judge.passed for judge in judged],
                len(answerable),
            ),
            "grounded_rate": _rate(
                [judge is not None and judge.grounded for judge in judged],
                len(answerable),
            ),
            "decline_rate": _rate(
                [
                    result.judge is not None and result.judge.passed
                    for result in unanswerable
                ],
                len(unanswerable),
            ),
        }
    errors = sum(1 for result in results if result.errors)
    metrics["errors"] = Metric(value=errors, numerator=errors, denominator=len(results))
    return metrics


def evaluate_thresholds(
    metrics: dict[str, Metric], thresholds: Thresholds
) -> list[ThresholdResult]:
    checks: list[tuple[str, Literal[">=", "=="], float]] = [
        ("hit_at_5", ">=", thresholds.min_hit_at_5),
        ("context_recall", ">=", thresholds.min_context_recall),
        ("answer_pass_rate", ">=", thresholds.min_answer_pass),
        ("grounded_rate", ">=", thresholds.min_grounded),
        ("decline_rate", "==", 1.0),
        ("errors", "==", 0),
    ]
    results = []
    for name, comparison, threshold in checks:
        metric = metrics.get(name)
        value = None if metric is None else metric.value
        if value is None:
            status = "skipped"
        elif comparison == ">=":
            status = "pass" if value >= threshold else "fail"
        else:
            status = "pass" if value == threshold else "fail"
        results.append(
            ThresholdResult(
                metric=name,
                value=value,
                comparison=comparison,
                threshold=threshold,
                status=status,
            )
        )
    return results


def exit_code(thresholds: Sequence[ThresholdResult]) -> int:
    return 1 if any(result.status == "fail" for result in thresholds) else 0


def _summary(values: list[float]) -> SimilaritySummary:
    values = sorted(values)
    return SimilaritySummary(
        count=len(values),
        min=values[0] if values else None,
        median=statistics.median(values) if values else None,
        max=values[-1] if values else None,
        values=values,
    )


def community_similarities(
    results: Sequence[QuestionResult],
) -> dict[Literal["relevant", "other"], SimilaritySummary]:
    """Unanswerable questions have no evidence document: all theirs are "other"."""
    relevant: list[float] = []
    other: list[float] = []
    for result in results:
        if result.retrieval is None:
            continue
        for hit in result.retrieval.communities:
            (relevant if hit.evidence_document else other).append(hit.similarity)
    return {"relevant": _summary(relevant), "other": _summary(other)}


def _flag(value: bool | None, mark: str) -> str:
    if value is None:
        return "?"
    return mark if value else "-"


def _tokens(result: QuestionResult) -> int:
    usages = [result.chat_usage, result.judge.usage if result.judge else {}]
    return sum(
        int(item.get("input_tokens", 0)) + int(item.get("output_tokens", 0))
        for usage in usages
        for item in usage.values()
    )


def format_console(report: EvalReport) -> str:
    """Per-question table, then the summary."""
    header = (
        f"{'id':<32} {'kind':<14} {'rank':>4} {'recall':>6} {'cite':>4} "
        f"{'judge':>5} {'pass':>4} {'flag':>4} {'rounds':>6} {'tokens':>7}"
    )
    lines = [header, "-" * len(header)]
    for result in report.questions:
        judge = result.judge
        verdict = judge.verdict if judge else None
        judge_flags = (
            "?"
            if verdict is None or judge is None
            else _flag(verdict.correct, "C")
            + _flag(judge.grounded, "G")
            + _flag(verdict.declined, "D")
        )
        passed = (
            "ERR"
            if result.errors
            else ("?" if judge is None else _flag(judge.passed, "ok"))
        )
        lines.append(
            f"{result.id[:32]:<32} {result.kind:<14} "
            f"{result.rank if result.rank is not None else '-':>4} "
            f"{_flag(result.context_recall, 'y'):>6} "
            f"{_flag(result.citation_hit, 'y'):>4} "
            f"{judge_flags:>5} {passed:>4} "
            f"{'!' if result.disagreement else '':>4} "
            f"{result.rounds if result.rounds is not None else '-':>6} "
            f"{_tokens(result):>7}"
        )

    lines += [
        "",
        f"Snapshot {report.snapshot}, revision {report.alembic_revision}, "
        f"user {report.user_id}{' (override)' if report.user_id_overridden else ''}, "
        f"judge {report.judge_model or '-'}",
    ]
    lines.append("Metrics:")
    for name, metric in report.metrics.items():
        value = "-" if metric.value is None else f"{metric.value:.3f}"
        lines.append(
            f"  {name:<18} {value:>7}  ({metric.numerator:g}/{metric.denominator})"
        )
    lines.append("Thresholds:")
    for check in report.thresholds:
        value = "-" if check.value is None else f"{check.value:.3f}"
        lines.append(
            f"  {check.status.upper():<7} {check.metric:<18} {value:>7} "
            f"{check.comparison} {check.threshold:g}"
        )
    lines.append("Community similarities (retrieval_community_min_similarity):")
    for group, summary in report.community_similarities.items():
        if summary.count:
            lines.append(
                f"  {group:<8} n={summary.count:<4} min={summary.min:.3f} "
                f"median={summary.median:.3f} max={summary.max:.3f}"
            )
        else:
            lines.append(f"  {group:<8} n=0")
    if report.disagreements:
        lines.append(
            "Judge/citation disagreements (review by hand): "
            + ", ".join(report.disagreements)
        )
    errored = [result for result in report.questions if result.errors]
    for result in errored:
        lines.append(f"Error in {result.id}: {'; '.join(result.errors)}")
    lines.append(f"Exit code {report.exit_code}")
    return "\n".join(lines)


def write_report(report: EvalReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
