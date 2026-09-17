"""Document processing Celery task — the async pipeline skeleton.

This task is dispatched when a document is uploaded. It orchestrates:
1. Status update: PENDING → PROCESSING
2. (Future) OCR extraction via PaddleOCR
3. (Future) Layout embedding + vector similarity routing
4. (Future) VLM slow-path extraction for unknown layouts
5. (Future) 3-Way Financial Math Verification
6. Status update: PROCESSING → VERIFIED or REQUIRES_AUDIT
"""

import logging
import time

from backend.app.core.celery_app import celery_app
from backend.app.core.database import SessionLocal
from backend.app.models.document import Document, DocumentStatus

logger = logging.getLogger(__name__)


@celery_app.task(
    bind=True,
    name="tasks.process_document",
    max_retries=3,
    default_retry_delay=30,
)
def process_document(self, document_id: str) -> dict:
    """Process an uploaded document through the extraction pipeline.

    This is the skeleton that will be filled in during Weeks 5-9.
    Currently it simulates processing and transitions status.

    Args:
        document_id: UUID of the document to process.

    Returns:
        dict with processing result summary.
    """
    start_time = time.time()
    db = SessionLocal()

    try:
        # --- Fetch document ---
        doc = db.query(Document).filter(
            Document.document_id == document_id
        ).first()

        if not doc:
            logger.error(f"Document {document_id} not found")
            return {"status": "error", "message": f"Document {document_id} not found"}

        logger.info(f"Processing document: {doc.file_name} ({document_id})")

        # --- Update status: PENDING → PROCESSING ---
        doc.status = DocumentStatus.PROCESSING.value
        db.commit()

        # --- PHASE 1: OCR Extraction ---
        from backend.app.services.ocr_engine import extract_text_and_bboxes

        logger.info(f"[{document_id}] Phase 1: OCR extraction starting...")
        ocr_result = extract_text_and_bboxes(doc.file_path)
        logger.info(
            f"[{document_id}] Phase 1 complete: {len(ocr_result.regions)} regions, "
            f"avg confidence {ocr_result.avg_confidence:.3f}"
        )

        # Store OCR confidence as document-level confidence score
        from decimal import Decimal
        doc.confidence_score = Decimal(str(round(ocr_result.avg_confidence, 3)))

        # --- PHASE 2: Layout Parsing + Structured Extraction ---
        from backend.app.services.layout_parser import parse_layout
        from backend.app.services.extractor import extract_structured_data

        logger.info(f"[{document_id}] Phase 2: Layout parsing + extraction...")
        layout = parse_layout(ocr_result)
        extracted = extract_structured_data(layout)
        processing_path = "FAST_PATH_HEURISTIC"
        logger.info(
            f"[{document_id}] Phase 2 complete: vendor='{extracted.vendor_name}', "
            f"items={len(extracted.line_items)}, total={extracted.grand_total}"
        )

        # --- PHASE 2b: VLM Slow-Path Fallback ---
        import os
        gemini_key = os.getenv("GEMINI_API_KEY")
        heuristic_weak = (
            not extracted.vendor_name
            or not extracted.grand_total
            or extracted.field_count < 3
        )

        if gemini_key and heuristic_weak:
            logger.info(f"[{document_id}] Heuristic extraction weak — trying VLM slow path...")
            from backend.app.services.vlm_client import extract_with_vlm
            vlm_result = extract_with_vlm(doc.file_path)

            if vlm_result.success:
                processing_path = "SLOW_PATH_VLM"
                # Override heuristic results with VLM results
                extracted.vendor_name = vlm_result.vendor_name or extracted.vendor_name
                extracted.vendor_address = vlm_result.vendor_address or extracted.vendor_address
                extracted.vendor_tax_id = vlm_result.vendor_tax_id or extracted.vendor_tax_id
                extracted.invoice_number = vlm_result.invoice_number or extracted.invoice_number
                if vlm_result.invoice_date:
                    from datetime import date
                    try:
                        extracted.invoice_date = date.fromisoformat(vlm_result.invoice_date)
                    except (ValueError, TypeError):
                        pass
                extracted.subtotal = vlm_result.subtotal or extracted.subtotal
                extracted.tax_amount = vlm_result.tax_amount if vlm_result.tax_amount is not None else extracted.tax_amount
                extracted.shipping_amount = vlm_result.shipping_amount or extracted.shipping_amount
                extracted.grand_total = vlm_result.grand_total or extracted.grand_total
                extracted.currency = vlm_result.currency or extracted.currency

                # Replace line items if VLM found more
                if len(vlm_result.line_items) > len(extracted.line_items):
                    from backend.app.services.extractor import ExtractedLineItem
                    extracted.line_items = [
                        ExtractedLineItem(
                            line_number=item.get("line_number", i + 1),
                            description=item.get("description", ""),
                            quantity=Decimal(str(item.get("quantity", 1))),
                            unit_price=Decimal(str(item.get("unit_price", 0))),
                            total_price=Decimal(str(item.get("total_price", 0))),
                            confidence=0.90,
                        )
                        for i, item in enumerate(vlm_result.line_items)
                    ]

                logger.info(
                    f"[{document_id}] VLM extraction successful: vendor='{extracted.vendor_name}', "
                    f"items={len(extracted.line_items)}, total={extracted.grand_total}"
                )
            else:
                logger.warning(f"[{document_id}] VLM fallback failed: {vlm_result.error}")
        elif not gemini_key:
            logger.info(f"[{document_id}] No GEMINI_API_KEY — skipping VLM slow path")

        # --- PHASE 3: Save extracted data to database ---
        from backend.app.models.line_item import LineItem
        from backend.app.models.vendor import Vendor
        import json

        # Create or find vendor
        if extracted.vendor_name:
            vendor = db.query(Vendor).filter(
                Vendor.name == extracted.vendor_name
            ).first()
            if not vendor:
                vendor = Vendor(
                    name=extracted.vendor_name,
                    tax_id=extracted.vendor_tax_id or None,
                )
                db.add(vendor)
                db.flush()
            doc.vendor_id = vendor.vendor_id

        # Save invoice fields
        doc.invoice_number = extracted.invoice_number or None
        doc.invoice_date = extracted.invoice_date
        doc.subtotal = extracted.subtotal
        doc.tax_amount = extracted.tax_amount
        doc.shipping_amount = extracted.shipping_amount
        doc.grand_total = extracted.grand_total

        # Save line items
        for item in extracted.line_items:
            line = LineItem(
                document_id=doc.document_id,
                line_number=item.line_number,
                description=item.description,
                quantity=item.quantity,
                unit_price=item.unit_price,
                total_price=item.total_price,
                confidence=Decimal(str(round(item.confidence, 3))),
                bbox_page_idx=item.bbox_page_idx,
                bbox_coordinates=json.dumps(item.bbox),
            )
            db.add(line)

        logger.info(f"[{document_id}] Phase 3: Saved {len(extracted.line_items)} line items to DB")

        # --- PHASE 4: Financial Verification ---
        from backend.app.services.math_engine import run_verification

        line_item_dicts = [
            {
                "line_number": item.line_number,
                "description": item.description,
                "quantity": item.quantity,
                "unit_price": item.unit_price,
                "total_price": item.total_price,
            }
            for item in extracted.line_items
        ]

        math_result = run_verification(
            line_items=line_item_dicts,
            subtotal=extracted.subtotal,
            tax_amount=extracted.tax_amount,
            shipping_amount=extracted.shipping_amount,
            grand_total=extracted.grand_total,
        )

        logger.info(
            f"[{document_id}] Phase 4 complete: "
            f"{math_result.checks_passed}/{math_result.checks_performed} checks passed, "
            f"math_verified={math_result.overall_pass}"
        )

        # --- Calculate processing time ---
        processing_time_ms = int((time.time() - start_time) * 1000)

        # --- Update status based on math verification ---
        doc.math_verified = math_result.overall_pass
        doc.confidence_score = math_result.confidence_score

        if math_result.overall_pass:
            doc.status = DocumentStatus.VERIFIED.value
        else:
            doc.status = DocumentStatus.REQUIRES_AUDIT.value

        doc.processing_time_ms = processing_time_ms
        doc.processing_path = processing_path
        db.commit()

        result = {
            "status": "success",
            "document_id": document_id,
            "file_name": doc.file_name,
            "processing_time_ms": processing_time_ms,
            "final_status": doc.status,
        }
        logger.info(f"[{document_id}] Processing complete in {processing_time_ms}ms")
        return result

    except Exception as exc:
        db.rollback()
        logger.exception(f"[{document_id}] Processing failed: {exc}")

        # Update status to indicate failure
        try:
            doc = db.query(Document).filter(
                Document.document_id == document_id
            ).first()
            if doc:
                doc.status = DocumentStatus.REQUIRES_AUDIT.value
                db.commit()
        except Exception:
            db.rollback()

        # Retry with exponential backoff
        raise self.retry(exc=exc)

    finally:
        db.close()
