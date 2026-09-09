"""LineItem ORM model — individual line entries within a document with spatial bounding boxes."""

import uuid
from decimal import Decimal

from sqlalchemy import ForeignKey, Integer, JSON, Numeric, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.core.database import Base


class LineItem(Base):
    """A single extracted line item from an invoice or receipt.

    Each line item preserves its spatial bounding box coordinates
    (normalized to a 1000×1000 grid) for HITL audit overlay rendering.
    """

    __tablename__ = "line_items"

    line_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False
    )

    # --- Line Item Data ---
    line_number: Mapped[int] = mapped_column(Integer, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    quantity: Mapped[Decimal] = mapped_column(Numeric(10, 3), nullable=False)
    unit_price: Mapped[Decimal] = mapped_column(Numeric(12, 4), nullable=False)
    total_price: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)

    # --- Confidence & Spatial Data ---
    confidence: Mapped[Decimal | None] = mapped_column(Numeric(4, 3), nullable=True)
    bbox_page_idx: Mapped[int] = mapped_column(Integer, default=0)
    bbox_coordinates: Mapped[list] = mapped_column(
        JSON, nullable=False
    )  # [x0, y0, x1, y1] normalized to 1000×1000

    # --- Relationships ---
    document: Mapped["Document"] = relationship(  # noqa: F821
        back_populates="line_items"
    )

    def __repr__(self) -> str:
        return (
            f"<LineItem(line={self.line_number}, "
            f"desc='{self.description[:30]}...', "
            f"total={self.total_price})>"
        )
