"""
DataParse — OCR Package

Provides both Stage 1 Deep Learning OCR (RapidOCR DBNet + SVTR) and legacy
coordinate locator utilities.
"""

from src.ocr.coordinate_aligner import CoordinateAligner, coordinate_aligner
from src.ocr.deep_ocr import (
    DeepOCREngine,
    DeepOCRResult,
    OCRLine,
    SpatialToken,
    deep_ocr,
)
from src.ocr.locator import OCRFieldLocator, ocr_locator

__all__ = [
    "DeepOCREngine",
    "DeepOCRResult",
    "OCRLine",
    "SpatialToken",
    "deep_ocr",
    "CoordinateAligner",
    "coordinate_aligner",
    "OCRFieldLocator",
    "ocr_locator",
]
