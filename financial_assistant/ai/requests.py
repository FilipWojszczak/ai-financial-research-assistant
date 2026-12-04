"""Bound individual AI operations without limiting a whole document's runtime."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from functools import partial

from google.genai.errors import APIError, ClientError
from langchain_core.embeddings import Embeddings

from ..core.config import get_settings
from ..core.tracing import embedding_observation
from .embeddings import EMBEDDING_DIMENSIONS

logger = logging.getLogger(__name__)
_EMBEDDING_BATCH_SIZE = 16
_STALL_RETRY_DELAY_SECONDS = 2
# Client errors that can succeed later: timeout, conflict, rate limit / quota.
_RETRYABLE_CLIENT_CODES = frozenset({408, 409, 429})


def _provider_error(exc: BaseException) -> APIError | None:
    """LangChain wraps the SDK's errors, so the exception chain is searched."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, APIError):
            return current
        current = current.__cause__ or current.__context__
    return None


def is_provider_error(exc: BaseException) -> bool:
    """True when the model provider answered with an HTTP error of any kind."""
    return _provider_error(exc) is not None


def is_permanent_provider_error(exc: BaseException) -> bool:
    """
    True when the model provider rejected the request itself (HTTP 4xx such as
    400 INVALID_ARGUMENT or 401/403). Sending the same request again cannot help,
    so retrying would only repeat the document's earlier model calls.
    """
    error = _provider_error(exc)
    return isinstance(error, ClientError) and error.code not in _RETRYABLE_CLIENT_CODES


async def ai_request[T](
    call: Callable[[], Awaitable[T]],
    *,
    deadline_seconds: float | None = None,
    attempts: int | None = None,
    model: str | None = None,
) -> T:
    """
    Run one model call under a deadline. A call that stays silent past it is
    treated as stalled (hung connection, stuck request) and sent again, so one
    hang among hundreds of calls does not fail the whole ingestion attempt.
    `call` must create a fresh request each time it is invoked. Only timeouts are
    retried here; other errors propagate to the task's own retry policy.
    A streamed call passes attempts=1: once tokens have reached the client,
    sending it again would duplicate text. `model` only names the call in logs.
    """
    settings = get_settings()
    deadline = (
        settings.ai_request_timeout_seconds
        if deadline_seconds is None
        else deadline_seconds
    )
    attempts = settings.ai_request_attempts if attempts is None else attempts
    for attempt in range(1, attempts + 1):
        try:
            # Cancellation finishes before control returns to the persistent loop.
            async with asyncio.timeout(deadline):
                return await call()
        except TimeoutError:
            if attempt == attempts:
                raise
            logger.warning(
                "AI call to %s got no response within %.0f s (try %d/%d); "
                "sending it again",
                model or "an unnamed model",
                deadline,
                attempt,
                attempts,
            )
            await asyncio.sleep(_STALL_RETRY_DELAY_SECONDS * attempt)
    raise AssertionError("unreachable")  # pragma: no cover


def _model_name(model: Embeddings) -> str:
    return getattr(model, "model", None) or type(model).__name__


async def _embed_batch(model: Embeddings, batch: list[str]) -> list[list[float]]:
    # LangChain embeddings emit no callbacks: each provider call gets its own span.
    with embedding_observation(_model_name(model), len(batch)):
        return await model.aembed_documents(batch)


async def embed_texts(model: Embeddings, texts: list[str]) -> list[list[float]]:
    blank = [index for index, text in enumerate(texts) if not text.strip()]
    if blank:
        # Gemini answers 400 "content contains an empty Part" for the whole batch;
        # fail with the offending positions instead.
        raise ValueError(f"Cannot embed empty texts at positions {blank}")
    embeddings: list[list[float]] = []
    for start in range(0, len(texts), _EMBEDDING_BATCH_SIZE):
        batch = texts[start : start + _EMBEDDING_BATCH_SIZE]
        result = await ai_request(
            partial(_embed_batch, model, batch),
            deadline_seconds=get_settings().embedding_request_timeout_seconds,
            model=_model_name(model),
        )
        if len(result) != len(batch):
            raise ValueError("Embedding count does not match input count")
        embeddings.extend(result)
        logger.info("Embedded %d/%d texts", len(embeddings), len(texts))
    return embeddings


async def _embed_query(model: Embeddings, text: str) -> list[float]:
    with embedding_observation(_model_name(model), 1):
        return await model.aembed_query(text)


async def embed_query(model: Embeddings, text: str) -> list[float]:
    """
    Embed a search query. aembed_query uses task type RETRIEVAL_QUERY, the
    asymmetric counterpart of the RETRIEVAL_DOCUMENT vectors stored at ingestion.
    """
    if not text.strip():
        # Gemini answers 400 "content contains an empty Part".
        raise ValueError("Cannot embed an empty query")
    result = await ai_request(
        partial(_embed_query, model, text),
        deadline_seconds=get_settings().embedding_request_timeout_seconds,
        model=_model_name(model),
    )
    if len(result) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Query embedding has {len(result)} dimensions, "
            f"expected {EMBEDDING_DIMENSIONS}"
        )
    return result
