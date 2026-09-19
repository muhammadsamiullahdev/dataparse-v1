"""Template caching service — learns vendor layouts over time.

After successful extraction, the template cache stores the document's
layout embedding. On future documents, we first query the cache to see
if we've seen a similar layout before — enabling fast-path routing
without VLM for known vendors.

This is the "learning loop" that makes DataParse faster over time.
"""

import logging
from dataclasses import dataclass

from backend.app.services.vector_store import (
    SimilarityResult,
    find_similar_layout,
    generate_embedding,
    generate_layout_text,
    store_vendor_layout,
)

logger = logging.getLogger(__name__)


@dataclass
class TemplateMatchResult:
    """Result of template matching for routing decision."""
    matched: bool = False
    vendor_id: str = ""
    vendor_name: str = ""
    similarity_score: float = 0.0
    routing_decision: str = "SLOW_PATH_VLM"  # or FAST_PATH_HEURISTIC


def match_template(ocr_regions: list[dict]) -> TemplateMatchResult:
    """Check if a document matches a known vendor template.

    Call this BEFORE extraction to decide routing:
    - Match found → use FAST_PATH_HEURISTIC (skip VLM)
    - No match → use SLOW_PATH_VLM if available

    Args:
        ocr_regions: OCR results with 'text' and 'bbox' keys

    Returns:
        TemplateMatchResult with routing decision
    """
    result = TemplateMatchResult()

    try:
        layout_text = generate_layout_text(ocr_regions)
        if not layout_text:
            logger.info("No layout text generated — cannot match template")
            return result

        embedding = generate_embedding(layout_text)
        similarity = find_similar_layout(embedding)

        if similarity.is_match:
            result.matched = True
            result.vendor_id = similarity.vendor_id
            result.vendor_name = similarity.vendor_name
            result.similarity_score = similarity.score
            result.routing_decision = "FAST_PATH_HEURISTIC"
            logger.info(
                f"Template match: vendor='{similarity.vendor_name}' "
                f"(score={similarity.score:.3f}) → FAST_PATH"
            )
        else:
            logger.info(
                f"No template match (best score={similarity.score:.3f}) → SLOW_PATH"
            )

    except Exception as e:
        logger.warning(f"Template matching failed: {e}")

    return result


def learn_template(
    ocr_regions: list[dict],
    vendor_id: str,
    vendor_name: str,
    document_id: str,
) -> bool:
    """Store a successful extraction's layout as a vendor template.

    Call this AFTER successful extraction + math verification to
    build the template cache for future routing.

    Args:
        ocr_regions: OCR results with 'text' and 'bbox' keys
        vendor_id: UUID of the extracted vendor
        vendor_name: Vendor name
        document_id: UUID of the document

    Returns:
        True if template was stored successfully
    """
    try:
        layout_text = generate_layout_text(ocr_regions)
        if not layout_text:
            logger.info("No layout text — skipping template storage")
            return False

        embedding = generate_embedding(layout_text)
        store_vendor_layout(
            vendor_id=vendor_id,
            vendor_name=vendor_name,
            document_id=document_id,
            embedding=embedding,
        )

        logger.info(f"Learned template for vendor '{vendor_name}' (doc={document_id})")
        return True

    except Exception as e:
        logger.warning(f"Template learning failed: {e}")
        return False
