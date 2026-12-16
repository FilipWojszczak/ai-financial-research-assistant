from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from ..models.document import DocumentStatus, DocumentType

# Shared with the upload form: a range set only on DocumentCreate would fail inside the
#  form dependency and return 500 instead of 422.
FiscalYear = Annotated[int, Field(ge=1900, le=2100)]


class DocumentCreate(BaseModel):
    company_ticker: str = Field(
        description="The stock ticker symbol of the company associated with the "
        "document"
    )
    document_type: DocumentType = Field(description="The type of the document")
    year: FiscalYear = Field(
        description="The fiscal year the document covers (e.g. 2025 for a 10-K on "
        "fiscal 2025, even if it was published in 2026)",
    )
    is_public: bool = Field(
        default=False,
        description="Indicates whether the document is public or belongs to a specific "
        "user",
    )

    model_config = ConfigDict(extra="forbid")


class DocumentRead(BaseModel):
    id: int
    filename: str
    company_ticker: str
    document_type: DocumentType
    year: int
    status: DocumentStatus
    owner_id: int | None

    model_config = ConfigDict(from_attributes=True)
