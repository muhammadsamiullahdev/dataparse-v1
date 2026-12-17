"""
DataParse — Pydantic API Schemas

Request/response models for all FastAPI endpoints.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator
import json


# ══════════════════════════════════════════════════════════════════════════════
# Line Items
# ══════════════════════════════════════════════════════════════════════════════

class LineItemResponse(BaseModel):
    line_id: str
    line_number: int
    description: str
    quantity: float
    unit_price: float
    total_price: float
    confidence: Optional[float] = None
    bounding_box: Optional[list[int]] = None

    @field_validator("bounding_box", mode="before")
    @classmethod
    def _parse_bbox(cls, v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except Exception:
                return None
        return v

    model_config = {"from_attributes": True}


# ══════════════════════════════════════════════════════════════════════════════
# Financial Verification & Audit Flags
# ══════════════════════════════════════════════════════════════════════════════

class AuditFlagResponse(BaseModel):
    code: str
    message: str
    severity: str = "ERROR"
    field: Optional[str] = None
    discrepancy: Optional[str] = None


class VerificationCheckResponse(BaseModel):
    name: str
    passed: bool
    expected: str
    actual: str
    discrepancy: str


class VerificationResponse(BaseModel):
    verified: bool
    total_discrepancy: str
    checks: list[VerificationCheckResponse] = []
    errors: list[str] = []
    audit_flags: list[AuditFlagResponse] = []
    breakdown: dict[str, str] = {}


# ══════════════════════════════════════════════════════════════════════════════
# Documents
# ══════════════════════════════════════════════════════════════════════════════

class DocumentResponse(BaseModel):
    document_id: str
    file_name: str
    status: str

    # Vendor
    vendor_name: Optional[str] = None

    # Invoice details
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    currency: str = "USD"
    address: Optional[str] = None

    # Financial summary
    subtotal: Optional[float] = None
    discount_amount: Optional[float] = None
    tax_amount: Optional[float] = None
    shipping_amount: Optional[float] = None
    tip_amount: Optional[float] = None
    grand_total: Optional[float] = None

    # Verification
    confidence_score: Optional[float] = None
    math_verified: bool = False
    math_discrepancy: Optional[float] = None
    # Processing metadata & bounding boxes
    processing_time_ms: Optional[int] = None
    audit_flags: Optional[str] = None
    bounding_boxes: Optional[dict[str, Any]] = None

    @field_validator("bounding_boxes", mode="before")
    @classmethod
    def _parse_bboxes(cls, v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except Exception:
                return None
        return v

    # Timestamps
    created_at: Optional[datetime] = None

    # Line items
    line_items: list[LineItemResponse] = []

    model_config = {"from_attributes": True}


class DocumentSummaryResponse(BaseModel):
    """Lightweight document response for list endpoints."""
    document_id: str
    file_name: str
    status: str
    vendor_name: Optional[str] = None
    grand_total: Optional[float] = None
    math_verified: bool = False
    created_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    total: int
    skip: int
    limit: int
    documents: list[DocumentSummaryResponse]


# ══════════════════════════════════════════════════════════════════════════════
# Upload Response
# ══════════════════════════════════════════════════════════════════════════════

class UploadResponse(BaseModel):
    document_id: str
    file_name: str
    status: str
    message: str
    job_id: Optional[str] = None

    # Quick summary (populated after processing)
    vendor_name: Optional[str] = None
    grand_total: Optional[float] = None
    math_verified: bool = False
    processing_time_ms: Optional[int] = None
    verification: Optional[VerificationResponse] = None
    audit_flags: list[AuditFlagResponse] = []


# ══════════════════════════════════════════════════════════════════════════════
# Task / Job Polling
# ══════════════════════════════════════════════════════════════════════════════

class JobStatusResponse(BaseModel):
    job_id: str
    document_id: str
    status: str
    progress: int
    message: str
    error: Optional[str] = None
    created_at: str
    completed_at: Optional[str] = None
    processing_time_ms: Optional[int] = None
    result: Optional[dict[str, Any]] = None


# ══════════════════════════════════════════════════════════════════════════════
# HITL Audit Queue & History
# ══════════════════════════════════════════════════════════════════════════════

class AuditQueueItemResponse(BaseModel):
    document_id: str
    file_name: str
    vendor_name: Optional[str] = None
    grand_total: Optional[float] = None
    math_discrepancy: Optional[float] = None
    confidence_score: Optional[float] = None
    created_at: Optional[datetime] = None
    audit_flags: list[dict[str, Any]] = []

    model_config = {"from_attributes": True}


class AuditLogResponse(BaseModel):
    log_id: str
    document_id: str
    operator_id: str
    field_modified: str
    old_value: Optional[str] = None
    new_value: Optional[str] = None
    modified_at: datetime

    model_config = {"from_attributes": True}



# ══════════════════════════════════════════════════════════════════════════════
# Health Check & Verification Metrics
# ══════════════════════════════════════════════════════════════════════════════

class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    model_loaded: bool
    total_documents: int
    verified_count: int
    audit_count: int


class TopAuditFlag(BaseModel):
    code: str
    count: int


class VerificationMetricsResponse(BaseModel):
    total_documents: int
    verified_count: int
    requires_audit_count: int
    rejected_count: int
    auto_acceptance_rate_pct: float
    average_confidence: float
    average_discrepancy: float
    top_audit_flags: list[TopAuditFlag] = []


# ══════════════════════════════════════════════════════════════════════════════
# Standalone JSON Verification
# ══════════════════════════════════════════════════════════════════════════════

class VerifyJsonRequest(BaseModel):
    extraction: dict[str, Any]
    confidence_threshold: Optional[float] = None
    math_tolerance: Optional[str] = None


class VerifyJsonResponse(BaseModel):
    status: str
    confidence_score: float
    math_verified: bool
    total_discrepancy: str
    field_confidences: dict[str, float] = {}
    audit_flags: list[AuditFlagResponse] = []
    reasons: list[str] = []
    breakdown: dict[str, str] = {}


# ══════════════════════════════════════════════════════════════════════════════
# Audit / HITL Corrections
# ══════════════════════════════════════════════════════════════════════════════

class AuditUpdateRequest(BaseModel):
    operator_id: str = "operator_1"
    field_modified: str
    new_value: str
    status: Optional[str] = None


class LineItemUpdateItem(BaseModel):
    line_number: Optional[int] = None
    description: str
    quantity: float = 1.0
    unit_price: float = 0.0
    total_price: float = 0.0
    confidence: Optional[float] = 1.0
    bounding_box: Optional[list[int]] = None


class LineItemsUpdateRequest(BaseModel):
    operator_id: str = "operator_web"
    line_items: list[LineItemUpdateItem] = []


