"""
Unit tests for Stage 3 Spatial Coordinate Aligner.

Validates mapping of LLM extracted JSON entities and line items to RapidOCR
SpatialToken bounding boxes on the normalized 1000x1000 grid.
"""

import pytest

from src.ocr.coordinate_aligner import CoordinateAligner, coordinate_aligner
from src.ocr.deep_ocr import SpatialToken


def _tok(text: str, x0: int, y0: int, x1: int, y1: int) -> SpatialToken:
    """Helper to instantiate test SpatialTokens."""
    return SpatialToken(
        text=text,
        confidence=0.99,
        polygon=[[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]],
        bbox=[0, x0, y0, x1, y1],
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
    )


class TestCoordinateAligner:

    def test_align_empty_inputs(self):
        aligner = CoordinateAligner()
        res = aligner.align([], {})
        assert res["vendor"] is None
        assert res["grand"] is None
        assert res["lines"] == []

    def test_vendor_single_and_multi_token(self):
        aligner = CoordinateAligner()
        tokens = [
            _tok("WHOLE", 200, 50, 350, 80),
            _tok("FOODS", 360, 50, 500, 80),
            _tok("MARKET", 510, 50, 680, 80),
        ]
        extraction = {"vendor": {"name": "Whole Foods Market"}}
        aligned = aligner.align(tokens, extraction)
        # Should merge all 3 tokens into [0, 200, 50, 680, 80]
        assert aligned["vendor"] == [0, 200, 50, 680, 80]

    def test_date_alignment(self):
        aligner = CoordinateAligner()
        tokens = [
            _tok("DATE:", 100, 150, 180, 170),
            _tok("01/16/2024", 200, 150, 320, 170),
        ]
        extraction = {"invoice_details": {"date": "01/16/2024"}}
        aligned = aligner.align(tokens, extraction)
        assert aligned["date"] == [0, 200, 150, 320, 170]

    def test_financial_amounts_anchoring(self):
        aligner = CoordinateAligner()
        tokens = [
            _tok("SUBTOTAL", 100, 600, 250, 625),
            _tok("25.00", 750, 600, 850, 625),
            _tok("TAX", 100, 650, 180, 675),
            _tok("2.50", 750, 650, 850, 675),
            _tok("TOTAL", 100, 700, 220, 730),
            _tok("27.50", 750, 700, 860, 730),
        ]
        extraction = {
            "financial_summary": {
                "subtotal": 25.00,
                "tax_amount": 2.50,
                "grand_total": 27.50,
            }
        }
        aligned = aligner.align(tokens, extraction)
        assert aligned["sub"] == [0, 750, 600, 850, 625]
        assert aligned["tax"] == [0, 750, 650, 850, 675]
        assert aligned["grand"] == [0, 750, 700, 860, 730]

    def test_line_item_row_merging(self):
        aligner = CoordinateAligner()
        tokens = [
            _tok("ORGANIC", 100, 300, 220, 325),
            _tok("MILK", 230, 300, 310, 325),
            _tok("4.50", 750, 302, 820, 327),
            _tok("BREAD", 100, 350, 200, 375),
            _tok("3.00", 750, 350, 810, 375),
        ]
        extraction = {
            "line_items": [
                {"description": "Organic Milk", "total_price": 4.50},
                {"description": "Bread", "total_price": 3.00},
            ]
        }
        aligned = aligner.align(tokens, extraction)
        assert len(aligned["lines"]) == 2
        # First row should enclose description and price: x0=100, y0=300, x1=820, y1=327
        assert aligned["lines"][0] == [0, 100, 300, 820, 327]
        # Second row: x0=100, y0=350, x1=810, y1=375
        assert aligned["lines"][1] == [0, 100, 350, 810, 375]

