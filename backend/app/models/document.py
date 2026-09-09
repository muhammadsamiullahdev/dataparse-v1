"""Document ORM model — the central record for each uploaded receipt/invoice."""

import enum
import uuid
from datetime import date, datetime, timezone
from decimal import Decimal

from sqlalchemy import Date, ForeignKey, Integer, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.core.database import Base


class DocumentStatus(str, enum.Enum):
    """Processing lifecycle states for a document."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    VERIFIED = "VERIFIED"
    REQUIRES_AUDIT = "REQUIRES_AUDIT"
    REJECTED = "REJECTED"


class Document(Base):
    """A single uploaded document (receipt, invoice, purchase order).

    Tracks the full processing lifecycle from upload through OCR,
    AI extraction, math verification, and optional human audit.
    """

    __tablename__ = "documents"

    document_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    vendor_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("vendors.vendor_id"), nullable=True
    )
    file_name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    file_hash: Mapped[str | None] = mapped_column(
        String(64), unique=True, nullable=True, index=True
    )

    # --- Processing State ---
    status: Mapped[str] = mapped_column(
        String(20), default=DocumentStatus.PENDING.value
    )
    confidence_score: Mapped[Decimal | None] = mapped_column(
        Numeric(4, 3), nullable=True
    )
    math_verified: Mapped[bool] = mapped_column(default=False)
    processing_path: Mapped[str | None] = mapped_column(
        String(30), nullable=True
    )  # FAST_PATH_TEMPLATE or SLOW_PATH_VLM

    # --- Extracted Invoice Data ---
    invoice_number: Mapped[str | None] = mapped_column(String(100), nullable=True)
    invoice_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    due_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    currency: Mapped[str] = mapped_column(String(10), default="USD")

    # --- Financial Summary (Decimal for exact arithmetic) ---
    subtotal: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    tax_amount: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    shipping_amount: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    grand_total: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)

    # --- Metadata ---
    processing_time_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        default=lambda: datetime.now(timezone.utc)
    )

    # --- Relationships ---
    vendor: Mapped["Vendor | None"] = relationship(  # noqa: F821
        back_populates="documents"
    )
    line_items: Mapped[list["LineItem"]] = relationship(  # noqa: F821
        back_populates="document", cascade="all, delete-orphan", lazy="selectin"
    )
    audit_logs: Mapped[list["AuditLog"]] = relationship(  # noqa: F821
        back_populates="document", cascade="all, delete-orphan", lazy="selectin"
    )

    def __repr__(self) -> str:
        return (
            f"<Document(file='{self.file_name}', "
            f"status='{self.status}', id='{self.document_id[:8]}...')>"
        )
