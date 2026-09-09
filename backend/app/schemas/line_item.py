"""Pydantic V2 schemas for LineItem API responses."""

from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class LineItemResponse(BaseModel):
    """Response schema for a single extracted line item."""

    model_config = ConfigDict(from_attributes=True)

    line_id: str
    document_id: str
    line_number: int
    description: str
    quantity: Decimal
    unit_price: Decimal
    total_price: Decimal
    confidence: Decimal | None = None
    bbox_page_idx: int = 0
    bbox_coordinates: list[int] = Field(
        ..., min_length=4, max_length=4,
        description="Normalized bounding box [x0, y0, x1, y1] on 1000×1000 grid"
    )
