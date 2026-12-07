from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables import RunnableLambda

from financial_assistant.agents.chat.state import merge_sources
from financial_assistant.evals.judge import (
    JudgeVerdict,
    disagreement,
    effective_grounded,
    judge_answer,
    passes,
)
from financial_assistant.evals.prompts import JUDGE_SYSTEM_PROMPT
from tests.utils import chat_settings, chunk_source, golden_question

pytestmark = pytest.mark.unit

ANSWERABLE = golden_question()
UNANSWERABLE = golden_question(kind="unanswerable")


def verdict(correct=False, grounded=False, declined=False) -> JudgeVerdict:
    return JudgeVerdict(
        reasoning="r", correct=correct, grounded=grounded, declined=declined
    )


@pytest.mark.parametrize(
    ("judged", "has_citations", "expected"),
    [
        (verdict(grounded=True), True, True),
        (verdict(grounded=False), True, False),
        # No citations: never grounded, unless the answer is a refusal.
        (verdict(grounded=True), False, False),
        (verdict(grounded=True, declined=True), False, True),
        (verdict(grounded=False, declined=True), False, False),
    ],
)
def test_effective_grounded(judged, has_citations, expected):
    assert effective_grounded(judged, has_citations) is expected


@pytest.mark.parametrize(
    ("question", "judged", "has_citations", "expected"),
    [
        (ANSWERABLE, verdict(correct=True, grounded=True), True, True),
        (ANSWERABLE, verdict(correct=True, grounded=False), True, False),
        (ANSWERABLE, verdict(correct=False, grounded=True), True, False),
        (ANSWERABLE, verdict(correct=True, grounded=True), False, False),
        (UNANSWERABLE, verdict(declined=True, grounded=True), False, True),
        (UNANSWERABLE, verdict(declined=True, grounded=False), True, False),
        (UNANSWERABLE, verdict(correct=True, grounded=True), True, False),
    ],
)
def test_pass_rules_per_kind(question, judged, has_citations, expected):
    assert passes(question, judged, has_citations) is expected


@pytest.mark.parametrize(
    ("judged", "hit", "expected"),
    [
        (verdict(correct=True, grounded=True), True, False),
        (verdict(correct=False, grounded=True), False, False),
        # The judge passes the answer, but no cited source holds the evidence.
        (verdict(correct=True, grounded=True), False, True),
        # A cited source holds the evidence, but the judge says not correct.
        (verdict(correct=False, grounded=True), True, True),
    ],
)
def test_disagreement_in_both_directions(judged, hit, expected):
    assert disagreement(ANSWERABLE, judged, True, hit) is expected


def test_unanswerable_questions_never_disagree():
    assert not disagreement(UNANSWERABLE, verdict(declined=True), False, False)


async def test_judge_answer_sends_the_prompt_and_returns_the_verdict():
    requests = []
    expected = verdict(correct=True, grounded=True)

    def fake_judge(messages):
        requests.append(messages)
        return expected

    cited = merge_sources([], [chunk_source(1, content="Revenue was $5 billion.")])
    result = await judge_answer(
        RunnableLambda(fake_judge),
        model="fake",
        question=ANSWERABLE,
        answer="It was $5 billion [1].",
        cited=cited,
        settings=chat_settings(),
        usage=UsageMetadataCallbackHandler(),
    )

    assert result == expected
    [(system, human)] = requests
    assert system.content == JUDGE_SYSTEM_PROMPT
    assert "<expected_answer>\n$5 billion\n</expected_answer>" in human.content
    assert "Revenue was $5 billion." in human.content


async def test_the_judge_gets_the_answer_models_deadline():
    expected = verdict(correct=True, grounded=True)
    settings = chat_settings(
        chat_answer_timeout_seconds=90, chat_agent_timeout_seconds=30
    )
    with patch(
        "financial_assistant.evals.judge.ai_request",
        new=AsyncMock(return_value=expected),
    ) as request:
        await judge_answer(
            RunnableLambda(lambda _: expected),
            model="judge-model",
            question=ANSWERABLE,
            answer="x",
            cited=[],
            settings=settings,
            usage=UsageMetadataCallbackHandler(),
        )
    request.assert_awaited_once()
    assert request.call_args.kwargs["deadline_seconds"] == 90
    assert request.call_args.kwargs["model"] == "judge-model"


async def test_a_non_verdict_result_is_an_error():
    with pytest.raises(ValueError, match="returned dict"):
        await judge_answer(
            # A misbehaving judge, whatever its declared type.
            cast(Any, RunnableLambda(lambda _: {"correct": True})),
            model="fake",
            question=ANSWERABLE,
            answer="x",
            cited=[],
            settings=chat_settings(),
            usage=UsageMetadataCallbackHandler(),
        )
