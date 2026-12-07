"""
The eval corpus: the `<POSTGRES_DB>_eval` snapshot database, read-only, and the
documents and user the golden set refers to.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import event, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from ..models import Document, ParentChunk, User
from ..models.document import DocumentStatus
from ..retrieval.scope import accessible_documents
from ..retrieval.types import RetrievalScope
from .golden_set import DocumentRef, GoldenQuestion, normalize

EVAL_DATABASE_SUFFIX = "_eval"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_RESTORE_HINT = (
    "On the host, from the repo root: scripts/eval_snapshot.sh restore "
    "eval-snapshots/<file>.dump (or scripts/eval_snapshot.sh create for a new one)."
)


class CorpusError(Exception):
    """The eval database or corpus doesn't match the golden set (exit code 2)."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = list(problems)


def eval_database_url(database_url: str) -> str:
    """The same URL pointing at `<database>_eval`; idempotent."""
    url = make_url(database_url)
    if not url.database:
        raise ValueError("The database URL has no database name.")
    if not url.database.endswith(EVAL_DATABASE_SUFFIX):
        url = url.set(database=url.database + EVAL_DATABASE_SUFFIX)
    return url.render_as_string(hide_password=False)


def require_eval_database(database_url: str) -> None:
    """Never run against the dev database by mistake."""
    database = make_url(database_url).database or ""
    if not database.endswith(EVAL_DATABASE_SUFFIX):
        raise CorpusError(
            [
                f"Refusing to run: database {database!r} doesn't end in "
                f"{EVAL_DATABASE_SUFFIX!r}."
            ]
        )


def create_read_only_engine(database_url: str) -> AsyncEngine:
    """
    Every transaction is READ ONLY, so the snapshot stays equal to its dump file and
    any accidental write fails. `SET LOCAL`/`set_config` (the retrievers' hnsw.*
    settings) still work in a read-only transaction.
    """
    # echo off: database_echo would log every query vector.
    engine = create_async_engine(database_url, echo=False)

    @event.listens_for(engine.sync_engine, "begin")
    def _read_only(connection) -> None:
        connection.exec_driver_sql("SET TRANSACTION READ ONLY")

    return engine


@dataclass(frozen=True)
class SnapshotInfo:
    database: str
    # The dump file name, stored by scripts/eval_snapshot.sh as the database comment.
    snapshot: str | None
    revision: str | None


async def read_snapshot_info(session: AsyncSession) -> SnapshotInfo:
    try:
        database, comment = (
            await session.execute(
                text(
                    "SELECT datname, shobj_description(oid, 'pg_database') "
                    "FROM pg_database WHERE datname = current_database()"
                )
            )
        ).one()
    except OperationalError as exc:
        raise CorpusError(
            [f"Cannot connect to the eval database: {exc.orig}", _RESTORE_HINT]
        ) from exc
    revision = None
    # Checked first: a failing query would abort the read-only transaction.
    if await session.scalar(text("SELECT to_regclass('alembic_version')")):
        revision = await session.scalar(text("SELECT version_num FROM alembic_version"))
    return SnapshotInfo(database=database, snapshot=comment, revision=revision)


def alembic_head() -> str:
    script = ScriptDirectory.from_config(Config(str(_REPO_ROOT / "alembic.ini")))
    head = script.get_current_head()
    if head is None:
        raise RuntimeError("The Alembic scripts have no head revision.")
    return head


def snapshot_problems(info: SnapshotInfo, head: str) -> list[str]:
    problems = []
    if not info.snapshot:
        problems.append(
            f"Database {info.database!r} has no snapshot comment, so it wasn't "
            f"restored by scripts/eval_snapshot.sh. {_RESTORE_HINT}"
        )
    if info.revision != head:
        problems.append(
            f"Database {info.database!r} is at Alembic revision {info.revision!r}, "
            f"the checkout at {head!r}. Upgrade it in the dev container with "
            f"DATABASE_URL_OVERRIDE=<eval URL> uv run alembic upgrade head, or "
            "create a new snapshot."
        )
    return problems


@dataclass(frozen=True)
class ResolvedDocument:
    ref: DocumentRef
    id: int
    owner_id: int | None


async def resolve_documents(
    session: AsyncSession, refs: Iterable[DocumentRef]
) -> dict[DocumentRef, ResolvedDocument]:
    """Each ref must match exactly one completed document."""
    resolved: dict[DocumentRef, ResolvedDocument] = {}
    problems = []
    for ref in sorted(refs, key=str):
        rows = (
            await session.execute(
                select(Document.id, Document.status, Document.owner_id)
                .where(
                    func.upper(Document.company_ticker) == ref.company_ticker.upper(),
                    Document.document_type == ref.document_type,
                    Document.year == ref.year,
                )
                .order_by(Document.id)
            )
        ).all()
        completed = [row for row in rows if row.status == DocumentStatus.COMPLETED]
        if len(completed) == 1:
            row = completed[0]
            resolved[ref] = ResolvedDocument(ref=ref, id=row.id, owner_id=row.owner_id)
        elif completed:
            ids = ", ".join(str(row.id) for row in completed)
            problems.append(f"{ref}: ambiguous, completed documents {ids}")
        elif rows:
            found = ", ".join(f"{row.id} ({row.status.value})" for row in rows)
            problems.append(f"{ref}: not completed: {found}")
        else:
            problems.append(f"{ref}: no such document")
    if problems:
        raise CorpusError(problems)
    return resolved


async def resolve_user(
    session: AsyncSession,
    documents: Iterable[ResolvedDocument],
    override: int | None = None,
) -> int:
    """
    The owner of the referenced documents, or `override`. Either way an active,
    non-tombstoned user who can read every referenced document.
    """
    documents = list(documents)
    # owner_id NULL is a public document: readable by anyone, owned by nobody.
    owners = {doc.owner_id for doc in documents if doc.owner_id is not None}
    if override is not None:
        user_id = override
    elif len(owners) == 1:
        user_id = next(iter(owners))
    elif owners:
        listed = ", ".join(str(owner) for owner in sorted(owners))
        raise CorpusError(
            [
                f"The referenced documents have several owners ({listed}); "
                "pass --user-id."
            ]
        )
    else:
        raise CorpusError(["No referenced document has an owner; pass --user-id."])

    problems = [
        f"{document.ref}: owned by user {document.owner_id}, not readable by "
        f"user {user_id}"
        for document in documents
        if document.owner_id not in (None, user_id)
    ]
    user = await session.get(User, user_id)
    if user is None:
        problems.append(f"User {user_id} doesn't exist.")
    elif not user.is_active or user.deleted_at is not None:
        problems.append(f"User {user_id} is inactive or deleted.")
    if problems:
        raise CorpusError(problems)
    return user_id


@dataclass(frozen=True)
class ParentText:
    id: int
    document_id: int
    # normalize()d content.
    text: str


async def load_parents(session: AsyncSession, user_id: int) -> list[ParentText]:
    """Every parent chunk the user can search (~880 in the dev corpus)."""
    rows = await session.execute(
        select(ParentChunk.id, ParentChunk.document_id, ParentChunk.content)
        .where(
            ParentChunk.document_id.in_(
                accessible_documents(RetrievalScope(user_id=user_id))
            )
        )
        .order_by(ParentChunk.id)
    )
    return [
        ParentText(id=row.id, document_id=row.document_id, text=normalize(row.content))
        for row in rows
    ]


def check_evidence(
    questions: Iterable[GoldenQuestion],
    document_ids: Mapping[DocumentRef, int],
    parents: Sequence[ParentText],
) -> tuple[list[str], list[str]]:
    """
    Errors: evidence found in no parent of its document (e.g. split across a parent
    boundary). Warnings: evidence also found in another document (boilerplate); it
    still only counts in its own document.
    """
    errors: list[str] = []
    warnings: list[str] = []
    for question in questions:
        for index, evidence in enumerate(question.evidence):
            needle = normalize(evidence.substring)
            document_id = document_ids[evidence.document]
            matching = {
                parent.document_id for parent in parents if needle in parent.text
            }
            label = f"{question.id} evidence[{index}]"
            if document_id not in matching:
                errors.append(
                    f"{label}: not found in any parent of {evidence.document}"
                )
            others = sorted(matching - {document_id})
            if others:
                listed = ", ".join(str(other) for other in others)
                warnings.append(f"{label}: also found in documents {listed}")
    return errors, warnings


@dataclass(frozen=True)
class Corpus:
    snapshot: SnapshotInfo
    documents: dict[DocumentRef, int]
    user_id: int
    user_overridden: bool
    warnings: list[str]


async def prepare_corpus(
    session: AsyncSession,
    *,
    all_questions: Sequence[GoldenQuestion],
    selected: Sequence[GoldenQuestion],
    user_override: int | None = None,
) -> Corpus:
    """
    Every check that needs no model call. Documents are resolved for the whole golden
    set (the owner is found even for a subset without document references); evidence
    is checked for the selected questions.
    """
    info = await read_snapshot_info(session)
    problems = snapshot_problems(info, alembic_head())
    if problems:
        raise CorpusError(problems)
    refs: set[DocumentRef] = set()
    for question in all_questions:
        refs |= question.document_refs()
    resolved = await resolve_documents(session, refs)
    user_id = await resolve_user(session, resolved.values(), user_override)
    parents = await load_parents(session, user_id)
    document_ids = {ref: document.id for ref, document in resolved.items()}
    errors, warnings = check_evidence(selected, document_ids, parents)
    if errors:
        raise CorpusError(errors)
    return Corpus(
        snapshot=info,
        documents=document_ids,
        user_id=user_id,
        user_overridden=user_override is not None,
        warnings=warnings,
    )
