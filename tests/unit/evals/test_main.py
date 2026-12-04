from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest

from financial_assistant.evals.__main__ import (
    EvalContext,
    create_models,
    evaluate_question,
    main,
    parse_args,
)
from financial_assistant.evals.answers import AnswerRun, SearchCall
from financial_assistant.evals.corpus import Corpus, SnapshotInfo
from financial_assistant.evals.golden_set import DocumentRef
from financial_assistant.evals.judge import JudgeVerdict
from financial_assistant.evals.retrieval import RetrievalMeasurement
from tests.utils import ACME_10K, EVIDENCE, chat_settings, chunk_source, golden_question

pytestmark = pytest.mark.unit

_MAIN = "financial_assistant.evals.__main__"
ACME = DocumentRef.model_validate(ACME_10K)
CORPUS = Corpus(
    snapshot=SnapshotInfo("finance_eval", "eval.dump", "head"),
    documents={ACME: 1},
    user_id=7,
    user_overridden=False,
    warnings=[],
)
MEASUREMENT = RetrievalMeasurement(
    parent_ids=[11], rank=1, production_rank=1, communities=[]
)
SEARCH = SearchCall(
    query="ACME revenue", company_ticker=None, document_type=None, year=None, chunks=1
)


def test_defaults_match_the_spec():
    args = parse_args([])
    assert (args.k, args.min_hit_at_5, args.min_context_recall) == (10, 0.8, 0.85)
    assert (args.min_answer_pass, args.min_grounded) == (0.8, 0.9)
    assert args.judge_model == "gemini-3.8-flash"


def test_selection_options_accumulate():
    args = parse_args(["--only", "a", "b", "--only", "c", "--kind", "single"])
    assert args.only == ["a", "b", "c"]
    assert args.kinds == ["single"]


@pytest.mark.parametrize(
    "argv", [["--k", "9"], ["--kind", "nope"], ["--min-grounded", "1.5"]]
)
def test_invalid_options_are_rejected(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_a_crash_exits_with_its_own_code():
    with patch(f"{_MAIN}.run", new=AsyncMock(side_effect=RuntimeError("boom"))):
        # Not 1 ("a threshold failed") nor 2 (corpus or golden-set problem).
        assert main(["--check"]) == 3


@pytest.mark.parametrize("argv", [["--check"], ["--skip-answers"]])
def test_no_models_are_created_without_answers(argv):
    with (
        patch(f"{_MAIN}.create_chat_models") as chat,
        patch(f"{_MAIN}.create_judge") as judge,
    ):
        assert create_models(parse_args(argv)) is None
    chat.assert_not_called()
    judge.assert_not_called()


def _context(answers=None, judge=None) -> EvalContext:
    return EvalContext(
        settings=chat_settings(),
        session_factory=cast(Any, None),
        embeddings=cast(Any, None),
        corpus=CORPUS,
        k=10,
        answers=answers,
        judge=judge,
        judge_model="fake",
    )


async def test_a_failing_stage_is_recorded_and_the_next_one_still_runs():
    chunk = chunk_source(11, content=EVIDENCE)
    answers = AsyncMock()
    answers.run.return_value = AnswerRun(
        content="Revenue was $5 billion [1].",
        citations=[1],
        cited=[{"ref": 1, "source": chunk}],
        retrieved=[chunk],
        rounds=1,
        searches=1,
        search_calls=[SEARCH],
        usage={},
    )
    verdict = JudgeVerdict(reasoning="r", correct=True, grounded=True, declined=False)
    with (
        patch(f"{_MAIN}.measure_retrieval", side_effect=RuntimeError("db down")),
        patch(f"{_MAIN}.judge_answer", new=AsyncMock(return_value=verdict)),
        patch(f"{_MAIN}.record_event") as record_event,
    ):
        result = await evaluate_question(
            _context(answers, judge=cast(Any, object())), golden_question()
        )

    assert result.errors == ["retrieval: RuntimeError: db down"]
    assert result.retrieval is None
    assert result.search_calls == [SEARCH]
    assert (result.context_recall, result.citation_hit) == (True, True)
    assert result.judge is not None and result.judge.passed
    assert not result.disagreement
    record_event.assert_called_once()
    assert record_event.call_args.args[1]["passed"] == "True"


async def test_skip_answers_measures_retrieval_only():
    with patch(f"{_MAIN}.measure_retrieval", new=AsyncMock(return_value=MEASUREMENT)):
        result = await evaluate_question(_context(), golden_question())
    assert result.rank == 1
    assert result.answer is None and result.judge is None
    assert result.errors == []


async def test_a_judge_failure_leaves_the_answer_and_records_an_error():
    answers = AsyncMock()
    answers.run.return_value = AnswerRun(
        content="Not found.",
        citations=[],
        cited=[],
        retrieved=[],
        rounds=1,
        searches=1,
        search_calls=[],
        usage={},
    )
    with (
        patch(f"{_MAIN}.measure_retrieval", new=AsyncMock(return_value=MEASUREMENT)),
        patch(f"{_MAIN}.judge_answer", side_effect=TimeoutError()),
    ):
        result = await evaluate_question(
            _context(answers, judge=cast(Any, object())), golden_question()
        )
    assert result.answer == "Not found."
    assert result.context_recall is False
    assert result.judge is None
    assert result.errors == ["judge: TimeoutError: "]
