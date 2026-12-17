"""
DataParse — CSV Export Engine (Week 13)

Generates standardized, RFC 4180-compliant CSV exports for single documents
and multi-document batches for downstream ERP ingestion (QuickBooks, Xero, SAP, NetSuite).
"""

from __future__ import annotations

import csv
import io
from typing import Sequence

from src.database.models import Document


def export_csv(doc: Document) -> str:
    """
    Export a single document and its line items as a CSV string.
    Each row represents a line item with invoice-level metadata.
    """
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)

    # Standard ERP import header
    headers = [
        "document_id",
        "file_name",
        "status",
        "vendor_name",
        "invoice_number",
        "invoice_date",
        "currency",
        "line_number",
        "description",
        "quantity",
        "unit_price",
        "line_total",
        "subtotal",
        "discount_amount",
        "tax_amount",
        "shipping_amount",
        "tip_amount",
        "grand_total",
        "math_verified",
        "confidence_score",
    ]
    writer.writerow(headers)

    line_items = sorted(doc.line_items or [], key=lambda x: x.line_number)

    if not line_items:
        # Write single summary row if no line items exist
        writer.writerow([
            doc.document_id,
            doc.file_name,
            doc.status,
            doc.vendor_name or "",
            doc.invoice_number or "",
            doc.invoice_date or "",
            doc.currency or "USD",
            1,
            "Total Purchase",
            1.00,
            f"{(doc.grand_total or 0.0):.2f}",
            f"{(doc.grand_total or 0.0):.2f}",
            f"{(doc.subtotal or doc.grand_total or 0.0):.2f}",
            f"{(getattr(doc, 'discount_amount', 0.0) or 0.0):.2f}",
            f"{(doc.tax_amount or 0.0):.2f}",
            f"{(doc.shipping_amount or 0.0):.2f}",
            f"{(getattr(doc, 'tip_amount', 0.0) or 0.0):.2f}",
            f"{(doc.grand_total or 0.0):.2f}",
            "TRUE" if doc.math_verified else "FALSE",
            f"{(doc.confidence_score or 0.95):.3f}",
        ])
    else:
        for item in line_items:
            writer.writerow([
                doc.document_id,
                doc.file_name,
                doc.status,
                doc.vendor_name or "",
                doc.invoice_number or "",
                doc.invoice_date or "",
                doc.currency or "USD",
                item.line_number,
                item.description or "",
                f"{float(item.quantity or 1):.3f}",
                f"{float(item.unit_price or 0.0):.2f}",
                f"{float(item.total_price or 0.0):.2f}",
                f"{(doc.subtotal or 0.0):.2f}",
                f"{(getattr(doc, 'discount_amount', 0.0) or 0.0):.2f}",
                f"{(doc.tax_amount or 0.0):.2f}",
                f"{(doc.shipping_amount or 0.0):.2f}",
                f"{(getattr(doc, 'tip_amount', 0.0) or 0.0):.2f}",
                f"{(doc.grand_total or 0.0):.2f}",
                "TRUE" if doc.math_verified else "FALSE",
                f"{float(item.confidence or doc.confidence_score or 0.95):.3f}",
            ])

    return output.getvalue()


def export_batch_csv(docs: Sequence[Document]) -> str:
    """
    Export a batch of documents into a single consolidated CSV string.
    """
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)

    headers = [
        "document_id",
        "file_name",
        "status",
        "vendor_name",
        "invoice_number",
        "invoice_date",
        "currency",
        "line_number",
        "description",
        "quantity",
        "unit_price",
        "line_total",
        "subtotal",
        "discount_amount",
        "tax_amount",
        "shipping_amount",
        "tip_amount",
        "grand_total",
        "math_verified",
        "confidence_score",
    ]
    writer.writerow(headers)

    for doc in docs:
        line_items = sorted(doc.line_items or [], key=lambda x: x.line_number)
        if not line_items:
            writer.writerow([
                doc.document_id,
                doc.file_name,
                doc.status,
                doc.vendor_name or "",
                doc.invoice_number or "",
                doc.invoice_date or "",
                doc.currency or "USD",
                1,
                "Total Purchase",
                1.00,
                f"{(doc.grand_total or 0.0):.2f}",
                f"{(doc.grand_total or 0.0):.2f}",
                f"{(doc.subtotal or doc.grand_total or 0.0):.2f}",
                f"{(getattr(doc, 'discount_amount', 0.0) or 0.0):.2f}",
                f"{(doc.tax_amount or 0.0):.2f}",
                f"{(doc.shipping_amount or 0.0):.2f}",
                f"{(getattr(doc, 'tip_amount', 0.0) or 0.0):.2f}",
                f"{(doc.grand_total or 0.0):.2f}",
                "TRUE" if doc.math_verified else "FALSE",
                f"{(doc.confidence_score or 0.95):.3f}",
            ])
        else:
            for item in line_items:
                writer.writerow([
                    doc.document_id,
                    doc.file_name,
                    doc.status,
                    doc.vendor_name or "",
                    doc.invoice_number or "",
                    doc.invoice_date or "",
                    doc.currency or "USD",
                    item.line_number,
                    item.description or "",
                    f"{float(item.quantity or 1):.3f}",
                    f"{float(item.unit_price or 0.0):.2f}",
                    f"{float(item.total_price or 0.0):.2f}",
                    f"{(doc.subtotal or 0.0):.2f}",
                    f"{(getattr(doc, 'discount_amount', 0.0) or 0.0):.2f}",
                    f"{(doc.tax_amount or 0.0):.2f}",
                    f"{(doc.shipping_amount or 0.0):.2f}",
                    f"{(getattr(doc, 'tip_amount', 0.0) or 0.0):.2f}",
                    f"{(doc.grand_total or 0.0):.2f}",
                    "TRUE" if doc.math_verified else "FALSE",
                    f"{float(item.confidence or doc.confidence_score or 0.95):.3f}",
                ])

    return output.getvalue()
