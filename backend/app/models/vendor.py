"""Vendor ORM model — represents invoice/receipt vendors with optional template vector linkage."""

import uuid
from datetime import datetime, timezone

from sqlalchemy import String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.core.database import Base


class Vendor(Base):
    """A vendor (company/merchant) whose invoices and receipts are processed.

    When a vendor's layout is learned, `template_vector_id` links to the
    corresponding embedding in the Qdrant vector store for fast-path routing.
    """

    __tablename__ = "vendors"

    vendor_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    tax_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    template_vector_id: Mapped[str | None] = mapped_column(
        String(100), unique=True, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        default=lambda: datetime.now(timezone.utc)
    )

    # --- Relationships ---
    documents: Mapped[list["Document"]] = relationship(  # noqa: F821
        back_populates="vendor", lazy="selectin"
    )

    def __repr__(self) -> str:
        return f"<Vendor(name='{self.name}', id='{self.vendor_id[:8]}...')>"
