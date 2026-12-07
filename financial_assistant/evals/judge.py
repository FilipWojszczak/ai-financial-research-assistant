"""LLM-as-judge for the generated answers, plus the deterministic pass rules."""

import logging
from collections.abc import Sequence
from functools import partial
from typing import cast

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from ..agents.chat.state import NumberedSource
from ..ai.requests import ai_request
from ..core.config import Settings
from ..core.tracing import langchain_callbacks
from .golden_set import GoldenQuestion
from .prompts import JUDGE_SYSTEM_PROMPT, render_judge_request

logger = logging.getLogger(__name__)

# A stable release (runs stay comparable) and a newer version than the answer model
# (less self-preference). Not a Settings field: the app never uses it.
JUDGE_MODEL = "gemini-3.8-flash"


class JudgeVerdict(BaseModel):
    # First, so the verdict follows the reasoning.
    reasoning: str = Field(description="Brief comparison with the expected answer")
    correct: bool = Field(description="The answer states the expected answer")
    grounded: bool = Field(
        description="Every factual claim is supported by the cited sources"
    )
    declined: bool = Field(
        description="The answer says the documents don't contain the information"
    )


type Judge = Runnable[LanguageModelInput, JudgeVerdict]


def create_judge(model: str) -> Judge:
    # Temperature 0; the model's default thinking level, since judging benefits from
    # reasoning. max_retries=1 as for the chat models: ai_request handles stalls.
    llm = ChatGoogleGenerativeAI(model=model, temperature=0, max_retries=1)
    return cast(Judge, llm.with_structured_output(JudgeVerdict))


async def judge_answer(
    judge: Judge,
    *,
    model: str,
    question: GoldenQuestion,
    answer: str,
    cited: Sequence[NumberedSource],
    settings: Settings,
    usage: UsageMetadataCallbackHandler,
) -> JudgeVerdict:
    messages = [
        SystemMessage(JUDGE_SYSTEM_PROMPT),
        HumanMessage(
            render_judge_request(
                question.question, question.expected_answer, answer, cited
            )
        ),
    ]
    verdict = await ai_request(
        partial(
            judge.ainvoke,
            messages,
            config={
                "callbacks": [usage, *langchain_callbacks()],
                "run_name": "eval_judge",
            },
        ),
        # The answer model's deadline, not the agent's 30 s: at its default thinking
        # level the judge took ~20 s on a ~5k-token request and sometimes stalled
        # past 30 s, so retries resent calls that were still working.
        deadline_seconds=settings.chat_answer_timeout_seconds,
        model=model,
    )
    if not isinstance(verdict, JudgeVerdict):
        raise ValueError(f"The judge returned {type(verdict).__name__}")
    logger.info("Judge %s on %s: usage %s", model, question.id, usage.usage_metadata)
    return verdict


def effective_grounded(verdict: JudgeVerdict, has_citations: bool) -> bool:
    """An answer with no citations is never grounded unless it is a refusal."""
    if has_citations:
        return verdict.grounded
    return verdict.declined and verdict.grounded


def passes(
    question: GoldenQuestion, verdict: JudgeVerdict, has_citations: bool
) -> bool:
    grounded = effective_grounded(verdict, has_citations)
    if question.answerable:
        return verdict.correct and grounded
    # A refusal that still makes claims must be grounded in what it cites.
    return verdict.declined and grounded


def disagreement(
    question: GoldenQuestion,
    verdict: JudgeVerdict,
    has_citations: bool,
    citation_hit: bool,
) -> bool:
    """The judge and the deterministic citation check disagree: review by hand."""
    if not question.answerable:
        return False
    judged_pass = verdict.correct and effective_grounded(verdict, has_citations)
    return (judged_pass and not citation_hit) or (citation_hit and not verdict.correct)
