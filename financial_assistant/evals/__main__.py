"""
Golden-set eval of the chat on the `<POSTGRES_DB>_eval` snapshot.

Exit codes: 0 all thresholds pass, 1 a threshold fails, 2 the golden set, the
snapshot or the corpus has a problem. A full run calls paid APIs (~$0.50-0.90).
"""

import argparse
import asyncio
import logging
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.embeddings import Embeddings
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..agents.chat.graph import build_chat_graph
from ..agents.chat.models import ChatModels, create_chat_models
from ..agents.chat.state import chat_serializer
from ..ai.embeddings import embeddings_model
from ..core.config import Settings, get_settings
from ..core.tracing import record_event, shutdown_tracing, trace_scope
from ..retrieval.hybrid import default_retriever
from .answers import AnswerRunner, citation_hit, context_recall
from .corpus import (
    Corpus,
    CorpusError,
    create_read_only_engine,
    eval_database_url,
    prepare_corpus,
    require_eval_database,
)
from .golden_set import (
    GoldenQuestion,
    GoldenSetError,
    QuestionKind,
    load_golden_set,
    select_questions,
)
from .judge import (
    JUDGE_MODEL,
    Judge,
    create_judge,
    disagreement,
    effective_grounded,
    judge_answer,
    passes,
)
from .report import (
    MRR_CUTOFF,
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
from .retrieval import measure_retrieval, question_scope

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ERROR_CHARS = 500
# Python's default for an uncaught exception is 1, which here means "a threshold
# failed"; a crash gets its own code.
_CRASHED = 3


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"{value} is not a positive integer")
    return number


def _rate(value: str) -> float:
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError(f"{value} is not between 0 and 1")
    return number


def build_parser() -> argparse.ArgumentParser:
    defaults = Thresholds()
    parser = argparse.ArgumentParser(
        prog="python -m financial_assistant.evals", description=__doc__
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate the golden set and resolve it against the snapshot; no model "
        "calls",
    )
    parser.add_argument(
        "--only", nargs="+", action="extend", metavar="ID", help="Run these questions"
    )
    parser.add_argument(
        "--kind",
        nargs="+",
        action="extend",
        dest="kinds",
        choices=get_args(QuestionKind),
        metavar="KIND",
        help="Run the questions of these kinds",
    )
    parser.add_argument(
        "--skip-answers",
        action="store_true",
        help="Retrieval metrics only (one embedding call per question)",
    )
    parser.add_argument(
        "--k", type=_positive_int, default=10, help="Parents ranked per question"
    )
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    parser.add_argument(
        "--user-id",
        type=_positive_int,
        help="Run as this user instead of the documents' owner",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="JSON report path (default: eval-results/<UTC timestamp>.json)",
    )
    parser.add_argument("--min-hit-at-5", type=_rate, default=defaults.min_hit_at_5)
    parser.add_argument(
        "--min-context-recall", type=_rate, default=defaults.min_context_recall
    )
    parser.add_argument(
        "--min-answer-pass", type=_rate, default=defaults.min_answer_pass
    )
    parser.add_argument("--min-grounded", type=_rate, default=defaults.min_grounded)
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.k < MRR_CUTOFF:
        parser.error(f"--k must be at least {MRR_CUTOFF} (MRR@{MRR_CUTOFF} needs them)")
    return args


def git_state() -> tuple[str | None, bool | None]:
    """The checkout's commit and whether it has uncommitted changes."""
    git = shutil.which("git")
    if git is None:
        return None, None
    try:
        commit = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [git, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=_REPO_ROOT,
        ).stdout.strip()
        status = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [git, "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            cwd=_REPO_ROOT,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, bool(status.strip())


@dataclass(frozen=True)
class EvalModels:
    chat: ChatModels
    judge: Judge


@dataclass(frozen=True)
class EvalContext:
    settings: Settings
    session_factory: async_sessionmaker[AsyncSession]
    embeddings: Embeddings
    corpus: Corpus
    k: int
    # None with --skip-answers.
    answers: AnswerRunner | None
    judge: Judge | None
    judge_model: str


def _record_error(result: QuestionResult, stage: str, exc: Exception) -> None:
    logger.exception("%s: %s failed", result.id, stage)
    result.errors.append(f"{stage}: {type(exc).__name__}: {exc}"[:_ERROR_CHARS])


async def evaluate_question(
    context: EvalContext, question: GoldenQuestion
) -> QuestionResult:
    """One question; a failing stage is recorded as an error and the run continues."""
    corpus = context.corpus
    result = QuestionResult(
        id=question.id,
        kind=question.kind,
        question=question.question,
        expected_answer=question.expected_answer,
    )
    try:
        result.retrieval = await measure_retrieval(
            context.session_factory,
            context.embeddings,
            context.settings,
            question,
            question_scope(question, corpus.user_id, corpus.documents),
            corpus.documents,
            k=context.k,
        )
    except Exception as exc:
        _record_error(result, "retrieval", exc)
    if context.answers is None or context.judge is None:
        return result

    try:
        run = await context.answers.run(
            question, user_id=corpus.user_id, document_ids=corpus.documents
        )
    except Exception as exc:
        _record_error(result, "answer", exc)
        return result
    result.answer = run.content
    result.citations = run.citations
    result.cited_sources = [SourceId.of(item["source"]) for item in run.cited]
    result.retrieved_sources = [SourceId.of(source) for source in run.retrieved]
    result.rounds = run.rounds
    result.searches = run.searches
    result.search_calls = run.search_calls
    result.chat_usage = {model: dict(usage) for model, usage in run.usage.items()}
    if question.answerable:
        result.context_recall = context_recall(
            question, run.retrieved, corpus.documents
        )
        result.citation_hit = citation_hit(question, run.cited, corpus.documents)

    usage = UsageMetadataCallbackHandler()
    try:
        verdict = await judge_answer(
            context.judge,
            model=context.judge_model,
            question=question,
            answer=run.content,
            cited=run.cited,
            settings=context.settings,
            usage=usage,
        )
    except Exception as exc:
        _record_error(result, "judge", exc)
        return result
    has_citations = bool(run.citations)
    result.judge = JudgeResult(
        verdict=verdict,
        grounded=effective_grounded(verdict, has_citations),
        passed=passes(question, verdict, has_citations),
        usage={model: dict(item) for model, item in usage.usage_metadata.items()},
    )
    result.disagreement = disagreement(
        question, verdict, has_citations, bool(result.citation_hit)
    )
    record_event(
        "eval_verdict",
        {
            "question_id": question.id,
            "kind": question.kind,
            "correct": str(verdict.correct),
            "grounded": str(result.judge.grounded),
            "declined": str(verdict.declined),
            "passed": str(result.judge.passed),
            "context_recall": str(result.context_recall),
            "citation_hit": str(result.citation_hit),
            "disagreement": str(result.disagreement),
        },
    )
    return result


async def _evaluate(
    args: argparse.Namespace,
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    corpus: Corpus,
    questions: Sequence[GoldenQuestion],
    started_at: datetime,
    models: EvalModels | None,
) -> int:
    run_id = started_at.strftime("%Y%m%dT%H%M%SZ")
    answers: AnswerRunner | None = None
    judge: Judge | None = None
    if models is not None:
        graph = build_chat_graph(
            models.chat,
            # Checkpoints stay in memory, out of the eval database.
            checkpointer=InMemorySaver(serde=chat_serializer()),
        )
        answers = AnswerRunner(
            graph, session_factory, default_retriever(settings), settings
        )
        judge = models.judge
    context = EvalContext(
        settings=settings,
        session_factory=session_factory,
        embeddings=embeddings_model,
        corpus=corpus,
        k=args.k,
        answers=answers,
        judge=judge,
        judge_model=args.judge_model,
    )
    git_commit, git_dirty = git_state()

    results = []
    for index, question in enumerate(questions, start=1):
        logger.info("[%d/%d] %s", index, len(questions), question.id)
        with trace_scope(
            "chat_eval",
            session_id=f"eval-{run_id}",
            user_id=str(corpus.user_id),
            tags=["eval"],
            metadata={
                "question_id": question.id,
                "kind": question.kind,
                "git_commit": git_commit or "unknown",
            },
        ):
            results.append(await evaluate_question(context, question))

    metrics = compute_metrics(results, answers_ran=answers is not None)
    thresholds = evaluate_thresholds(
        metrics,
        Thresholds(
            min_hit_at_5=args.min_hit_at_5,
            min_context_recall=args.min_context_recall,
            min_answer_pass=args.min_answer_pass,
            min_grounded=args.min_grounded,
        ),
    )
    code = exit_code(thresholds)
    report = EvalReport(
        run_id=run_id,
        started_at=started_at,
        finished_at=datetime.now(UTC),
        git_commit=git_commit,
        git_dirty=git_dirty,
        snapshot=corpus.snapshot.snapshot,
        alembic_revision=corpus.snapshot.revision,
        user_id=corpus.user_id,
        user_id_overridden=corpus.user_overridden,
        judge_model=None if args.skip_answers else args.judge_model,
        k=args.k,
        skip_answers=args.skip_answers,
        only=args.only,
        kinds=args.kinds,
        settings=report_settings(settings),
        metrics=metrics,
        thresholds=thresholds,
        community_similarities=community_similarities(results),
        disagreements=[result.id for result in results if result.disagreement],
        questions=results,
        exit_code=code,
    )
    output = args.output or Path("eval-results") / f"{run_id}.json"
    write_report(report, output)
    print(format_console(report))
    print(f"Report: {output}")
    return code


def _print_problems(problems: Sequence[str]) -> None:
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)


def create_models(args: argparse.Namespace) -> EvalModels | None:
    """The chat models and the judge, or None when no answers are generated."""
    if args.check or args.skip_answers:
        return None
    return EvalModels(
        create_chat_models(get_settings()), create_judge(args.judge_model)
    )


async def run(args: argparse.Namespace, models: EvalModels | None = None) -> int:
    started_at = datetime.now(UTC)
    settings = get_settings()
    try:
        golden_set = load_golden_set()
        questions = select_questions(golden_set, only=args.only, kinds=args.kinds)
    except ValidationError as exc:
        print(f"error: invalid golden set\n{exc}", file=sys.stderr)
        return 2
    except GoldenSetError as exc:
        _print_problems(exc.problems)
        return 2
    if not questions:
        _print_problems(["No questions selected (is the golden set empty?)."])
        return 2

    try:
        url = eval_database_url(settings.database_url)
        require_eval_database(url)
    except CorpusError as exc:
        _print_problems(exc.problems)
        return 2
    engine = create_read_only_engine(url)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with session_factory() as session:
            corpus = await prepare_corpus(
                session,
                all_questions=golden_set.questions,
                selected=questions,
                user_override=args.user_id,
            )
        for warning in corpus.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if args.check:
            print(
                f"OK: {len(questions)} questions, {len(corpus.documents)} documents "
                f"resolved, snapshot {corpus.snapshot.snapshot}, revision "
                f"{corpus.snapshot.revision}, user {corpus.user_id}"
            )
            return 0
        return await _evaluate(
            args, settings, session_factory, corpus, questions, started_at, models
        )
    except CorpusError as exc:
        _print_problems(exc.problems)
        return 2
    finally:
        await engine.dispose()
        shutdown_tracing()


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    # Created before the event loop and referenced until it has closed. A Gemini
    # model freed while the loop runs schedules its client's aclose() as a task;
    # freed during the loop's shutdown (the graph's reference cycles make that
    # timing arbitrary), the task never runs: "Task was destroyed but it is
    # pending". Freed after asyncio.run, it closes the client in a loop of its own.
    try:
        models = create_models(args)
        return asyncio.run(run(args, models))
    except Exception:
        logger.exception("The eval crashed")
        return _CRASHED


if __name__ == "__main__":
    sys.exit(main())
