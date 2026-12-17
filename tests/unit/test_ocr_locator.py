"""
Unit tests for the Hybrid Pipeline Lightweight OCR Field Locator (Week 10).
"""

from __future__ import annotations

import pytest
from src.ocr.locator import (
    OCRFieldLocator,
    _is_token_match,
    _normalize_token,
    ocr_locator,
)


class TestOCRFieldLocator:

    def test_token_normalization(self):
        assert _normalize_token("SOUP & PORRIDGE") == "soupporridge"
        assert _normalize_token("$12.50") == "1250"
        assert _normalize_token("INV# 90021-A") == "inv90021a"
        assert _normalize_token("") == ""

    def test_is_token_match(self):
        assert _is_token_match("soup", "soup") is True
        assert _is_token_match("soup", "soups") is True
        assert _is_token_match("1250", "1250") is True
        assert _is_token_match("abc", "xyz") is False
        assert _is_token_match("", "xyz") is False

    def test_find_phrase_box(self):
        locator = OCRFieldLocator()
        words = [
            {"text": "WELCOME", "norm": "welcome", "x0": 100, "y0": 50, "x1": 250, "y1": 80},
            {"text": "TO", "norm": "to", "x0": 260, "y0": 50, "x1": 300, "y1": 80},
            {"text": "SOUP", "norm": "soup", "x0": 310, "y0": 50, "x1": 420, "y1": 80},
            {"text": "&", "norm": "and", "x0": 425, "y0": 50, "x1": 445, "y1": 80},
            {"text": "PORRIDGE", "norm": "porridge", "x0": 450, "y0": 50, "x1": 620, "y1": 80},
        ]

        # Multi-word match
        box = locator.find_phrase_box(words, "SOUP & PORRIDGE")
        assert box is not None
        assert box[0] == 0
        assert box[1] == 310  # min x0
        assert box[2] == 50   # min y0
        assert box[3] == 620  # max x1
        assert box[4] == 80   # max y1

        # Non-matching phrase
        assert locator.find_phrase_box(words, "BURGER KING") is None

    def test_find_amount_box_with_anchor(self):
        locator = OCRFieldLocator()
        words = [
            {"text": "SUBTOTAL", "norm": "subtotal", "x0": 100, "y0": 500, "x1": 300, "y1": 530},
            {"text": "18.50", "norm": "1850", "x0": 700, "y0": 505, "x1": 850, "y1": 528},
            {"text": "TAX", "norm": "tax", "x0": 100, "y0": 550, "x1": 200, "y1": 580},
            {"text": "1.50", "norm": "150", "x0": 700, "y0": 555, "x1": 850, "y1": 578},
            {"text": "TOTAL", "norm": "total", "x0": 100, "y0": 600, "x1": 250, "y1": 635},
            {"text": "20.00", "norm": "2000", "x0": 700, "y0": 605, "x1": 850, "y1": 632},
        ]

        # Total amount matching
        total_box = locator.find_amount_box(words, 20.0, anchor_label="total")
        assert total_box is not None
        assert total_box[1] == 700
        assert total_box[2] == 605
        assert total_box[3] == 850

        # Subtotal amount matching
        sub_box = locator.find_amount_box(words, 18.50, anchor_label="subtotal")
        assert sub_box is not None
        assert sub_box[2] == 505

    def test_locate_fields_integration(self):
        locator = OCRFieldLocator()
        # Mock extract_ocr_words
        words = [
            {"text": "ACME", "norm": "acme", "x0": 200, "y0": 100, "x1": 350, "y1": 130},
            {"text": "SUPPLIES", "norm": "supplies", "x0": 360, "y0": 100, "x1": 550, "y1": 130},
            {"text": "INV-9981", "norm": "inv9981", "x0": 100, "y0": 180, "x1": 300, "y1": 210},
            {"text": "2026-10-18", "norm": "20261018", "x0": 600, "y0": 180, "x1": 850, "y1": 210},
            {"text": "Widget", "norm": "widget", "x0": 100, "y0": 300, "x1": 250, "y1": 330},
            {"text": "15.00", "norm": "1500", "x0": 750, "y0": 302, "x1": 850, "y1": 328},
            {"text": "TOTAL", "norm": "total", "x0": 100, "y0": 450, "x1": 250, "y1": 480},
            {"text": "15.00", "norm": "1500", "x0": 750, "y0": 452, "x1": 850, "y1": 478},
        ]
        locator.extract_ocr_words = lambda path: words  # type: ignore

        extraction = {
            "vendor": {"name": "ACME SUPPLIES"},
            "invoice_details": {"invoice_number": "INV-9981", "date": "2026-10-18"},
            "line_items": [
                {"description": "Widget", "quantity": 1, "unit_price": 15.0, "total_price": 15.0}
            ],
            "financial_summary": {
                "subtotal": 15.0,
                "grand_total": 15.0,
            },
        }

        bboxes = locator.locate_fields("dummy_path.png", extraction)
        assert bboxes["vendor"] == [0, 200, 100, 550, 130]
        assert bboxes["inv"] == [0, 100, 180, 300, 210]
        assert bboxes["date"] == [0, 600, 180, 850, 210]
        assert bboxes["grand"] is not None
        # Line item row merges Widget and 15.00
        assert len(bboxes["lines"]) == 1
        assert bboxes["lines"][0] == [0, 100, 300, 850, 330]
