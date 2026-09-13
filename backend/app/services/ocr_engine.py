"""OCR Engine service — wraps PaddleOCR for text + bounding box extraction.

Uses PaddleOCR 3.7+ predict() API. Runs on M1 CPU (no GPU required).
Returns structured OCR results with text, confidence, and normalized bboxes.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

from paddleocr import PaddleOCR

logger = logging.getLogger(__name__)

# Singleton OCR instance (model loading is expensive — do it once)
_ocr_instance: PaddleOCR | None = None


def _get_ocr() -> PaddleOCR:
    """Lazy-initialize the PaddleOCR singleton."""
    global _ocr_instance
    if _ocr_instance is None:
        logger.info("Initializing PaddleOCR (lang=en)...")
        _ocr_instance = PaddleOCR(lang="en")
        logger.info("PaddleOCR initialized.")
    return _ocr_instance


@dataclass
class OCRTextRegion:
    """A single detected text region with spatial coordinates."""

    text: str
    confidence: float
    # Bounding box as [x0, y0, x1, y1] normalized to 1000×1000 grid
    bbox: list[int] = field(default_factory=list)
    # Raw pixel coordinates before normalization
    bbox_raw: list[int] = field(default_factory=list)
    page_idx: int = 0


@dataclass
class OCRResult:
    """Complete OCR extraction result for a document."""

    regions: list[OCRTextRegion] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0
    page_count: int = 1
    full_text: str = ""

    @property
    def avg_confidence(self) -> float:
        if not self.regions:
            return 0.0
        return sum(r.confidence for r in self.regions) / len(self.regions)


def normalize_bbox(
    x0: float, y0: float, x1: float, y1: float,
    img_width: int, img_height: int,
    grid_size: int = 1000,
) -> list[int]:
    """Normalize pixel coordinates to a 1000×1000 grid.

    This matches the spec's requirement for normalized bounding boxes:
    [x0, y0, x1, y1] on a 1000×1000 grid.
    """
    return [
        int(x0 / img_width * grid_size),
        int(y0 / img_height * grid_size),
        int(x1 / img_width * grid_size),
        int(y1 / img_height * grid_size),
    ]


def extract_text_and_bboxes(image_path: str) -> OCRResult:
    """Run PaddleOCR on an image and return structured results.

    Args:
        image_path: Path to the document image (PNG, JPEG, etc.)

    Returns:
        OCRResult with text regions, bboxes, and metadata.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    ocr = _get_ocr()
    predictions = ocr.predict(str(path))

    regions: list[OCRTextRegion] = []
    img_width = 0
    img_height = 0

    for page_result in predictions:
        # Get image dimensions from the preprocessed image
        if "doc_preprocessor_res" in page_result:
            img = page_result["doc_preprocessor_res"].get("output_img")
            if img is not None:
                img_height, img_width = img.shape[:2]

        texts = page_result.get("rec_texts", [])
        scores = page_result.get("rec_scores", [])
        polys = page_result.get("dt_polys", [])

        for text, score, poly in zip(texts, scores, polys):
            # Convert polygon to axis-aligned bounding box
            x_coords = [p[0] for p in poly]
            y_coords = [p[1] for p in poly]
            x0, y0 = int(min(x_coords)), int(min(y_coords))
            x1, y1 = int(max(x_coords)), int(max(y_coords))

            # Normalize to 1000×1000 grid
            bbox_norm = normalize_bbox(
                x0, y0, x1, y1, img_width, img_height
            ) if img_width > 0 and img_height > 0 else [x0, y0, x1, y1]

            regions.append(OCRTextRegion(
                text=str(text),
                confidence=float(score),
                bbox=bbox_norm,
                bbox_raw=[x0, y0, x1, y1],
                page_idx=0,
            ))

    # Build full text by reading order (top-to-bottom, left-to-right)
    sorted_regions = sorted(regions, key=lambda r: (r.bbox_raw[1], r.bbox_raw[0]))
    full_text = "\n".join(r.text for r in sorted_regions)

    result = OCRResult(
        regions=sorted_regions,
        image_width=img_width,
        image_height=img_height,
        full_text=full_text,
    )

    logger.info(
        f"OCR extracted {len(regions)} regions from {path.name} "
        f"(avg confidence: {result.avg_confidence:.3f})"
    )

    return result
