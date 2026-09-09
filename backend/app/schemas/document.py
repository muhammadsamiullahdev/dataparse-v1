"""Pydantic V2 schemas for Document API requests and responses."""

from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from backend.app.models.document import DocumentStatus
from backend.app.schemas.line_item import LineItemResponse
from backend.app.schemas.vendor import VendorResponse


class DocumentUploadResponse(BaseModel):
    """Response returned immediately after a document upload."""

    document_id: str
    file_name: str
    status: str = DocumentStatus.PENDING.value
    message: str = "Document uploaded successfully. Processing has been queued."


class DocumentResponse(BaseModel):
    """Full response schema for a single document with all extracted data."""

    model_config = ConfigDict(from_attributes=True)

    document_id: str
    file_name: str
    file_path: str
    status: str
    confidence_score: Decimal | None = None
    math_verified: bool = False
    processing_path: str | None = None

    # Invoice details
    invoice_number: str | None = None
    invoice_date: date | None = None
    due_date: date | None = None
    currency: str = "USD"

    # Financial summary
    subtotal: Decimal | None = None
    tax_amount: Decimal | None = None
    shipping_amount: Decimal | None = None
    grand_total: Decimal | None = None

    # Metadata
    processing_time_ms: int | None = None
    created_at: datetime

    # Nested relationships
    vendor: VendorResponse | None = None
    line_items: list[LineItemResponse] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    """Paginated list of documents."""

    documents: list[DocumentResponse]
    total: int
    page: int
    per_page: int


class DocumentStatusResponse(BaseModel):
    """Lightweight status check response."""

    document_id: str
    status: str
    math_verified: bool
    confidence_score: Decimal | None = None
    processing_time_ms: int | None = None
