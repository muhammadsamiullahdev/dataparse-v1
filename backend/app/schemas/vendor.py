"""Pydantic V2 schemas for Vendor API requests and responses."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class VendorCreate(BaseModel):
    """Request body for creating a new vendor."""

    name: str = Field(..., min_length=1, max_length=255, examples=["Acme Corp"])
    tax_id: str | None = Field(None, max_length=100, examples=["12-3456789"])


class VendorResponse(BaseModel):
    """Response schema for a single vendor."""

    model_config = ConfigDict(from_attributes=True)

    vendor_id: str
    name: str
    tax_id: str | None = None
    template_vector_id: str | None = None
    created_at: datetime
