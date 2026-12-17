"""
DataParse — JSON Export

Generates the DataParse Verified Payload JSON conforming to the
project specification's JSON Schema output format.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from src.database.models import Document


def build_verified_payload(doc: Document) -> dict[str, Any]:
    """
    Build the standardized DataParse JSON payload from a Document ORM object.

    Conforms to the project spec's "DataParseVerifiedPayload" JSON Schema.
    """
    return {
        "document_id": doc.document_id,
        "status": doc.status,
        "processing_metadata": {
            "model_version": "qwen2.5-1.5b-receipt-v2",
            "latency_ms": doc.processing_time_ms or 0,
            "math_verified": doc.math_verified,
            "discrepancy_amount": float(doc.math_discrepancy or 0),
        },
        "vendor": {
            "name": doc.vendor_name or "",
        },
        "invoice_details": {
            "invoice_number": doc.invoice_number or "",
            "date": doc.invoice_date or "",
            "currency": doc.currency or "USD",
            "address": doc.address or "",
        },
        "line_items": [
            {
                "line_number": item.line_number,
                "description": item.description,
                "quantity": float(item.quantity),
                "unit_price": float(item.unit_price),
                "total_price": float(item.total_price),
                "confidence": float(item.confidence) if item.confidence else None,
            }
            for item in sorted(doc.line_items, key=lambda x: x.line_number)
        ],
        "financial_summary": {
            "subtotal": float(doc.subtotal or 0),
            "discount_amount": float(doc.discount_amount or 0),
            "tax_amount": float(doc.tax_amount or 0),
            "shipping_amount": float(doc.shipping_amount or 0),
            "tip_amount": float(doc.tip_amount or 0),
            "grand_total": float(doc.grand_total or 0),
        },
        "audit_flags": (
            json.loads(doc.audit_flags)
            if doc.audit_flags
            else []
        ),
    }


def export_json(doc: Document, indent: int = 2) -> str:
    """Export a document as a formatted JSON string."""
    payload = build_verified_payload(doc)
    return json.dumps(payload, indent=indent, ensure_ascii=False)
