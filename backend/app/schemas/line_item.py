"""Pydantic V2 schemas for LineItem API responses."""

import json
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator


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
        default_factory=lambda: [0, 0, 0, 0],
        description="Normalized bounding box [x0, y0, x1, y1] on 1000×1000 grid"
    )

    @field_validator("bbox_coordinates", mode="before")
    @classmethod
    def parse_bbox_json(cls, v):
        """Handle bbox stored as JSON string in SQLite."""
        if isinstance(v, str):
            try:
                return json.loads(v)
            except (json.JSONDecodeError, TypeError):
                return [0, 0, 0, 0]
        return v if v is not None else [0, 0, 0, 0]
