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

        # --- PHASE 2: Layout Embedding + Routing (Week 9) ---
        # TODO: Generate layout embedding, query Qdrant
        # similarity = vector_store.query(embedding)
        # if similarity > 0.95: fast_path() else: slow_path()
        logger.info(f"[{document_id}] Phase 2: Layout routing (placeholder)")

        # --- PHASE 3: Data Extraction (Week 6/8) ---
        # TODO: Extract structured data via fast-path or VLM slow-path
        logger.info(f"[{document_id}] Phase 3: Data extraction (placeholder)")

        # --- PHASE 4: Financial Verification (Week 7) ---
        # TODO: 3-Way Math Match using decimal engine
        # math_result = math_engine.verify(extracted_data)
        logger.info(f"[{document_id}] Phase 4: Math verification (placeholder)")

        # --- Calculate processing time ---
        processing_time_ms = int((time.time() - start_time) * 1000)

        # --- Update status: PROCESSING → VERIFIED (placeholder) ---
        doc.status = DocumentStatus.VERIFIED.value
        doc.math_verified = True  # Placeholder — will be set by real math engine
        doc.processing_time_ms = processing_time_ms
        doc.processing_path = "SLOW_PATH_VLM"  # Placeholder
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
