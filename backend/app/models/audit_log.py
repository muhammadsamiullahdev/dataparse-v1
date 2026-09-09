"""AuditLog ORM model — tracks every human correction to extracted document data."""

import uuid
from datetime import datetime, timezone

from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.core.database import Base


class AuditLog(Base):
    """An immutable record of a human operator's correction to a document field.

    Each row captures the exact field modified, the old AI-extracted value,
    and the new human-corrected value, forming a complete audit trail
    for compliance and model feedback loops.
    """

    __tablename__ = "audit_logs"

    log_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False
    )
    operator_id: Mapped[str] = mapped_column(String(100), nullable=False)
    field_modified: Mapped[str] = mapped_column(String(100), nullable=False)
    old_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    new_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    modified_at: Mapped[datetime] = mapped_column(
        default=lambda: datetime.now(timezone.utc)
    )

    # --- Relationships ---
    document: Mapped["Document"] = relationship(  # noqa: F821
        back_populates="audit_logs"
    )

    def __repr__(self) -> str:
        return (
            f"<AuditLog(field='{self.field_modified}', "
            f"operator='{self.operator_id}')>"
        )
