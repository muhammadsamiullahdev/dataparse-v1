"""
Unit tests for the dataset formatter.

Tests number parsing, CORD conversion, SROIE conversion,
and training sample formatting.
"""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model.data_formatter import (
    EXTRACTION_PROMPT,
    LineItem,
    ReceiptExtraction,
    convert_cord_annotation,
    convert_sroie_annotation,
    format_training_sample,
    parse_number,
)


# ============================================================
# Tests: parse_number
# ============================================================


class TestParseNumber:
    """Test robust number parsing across multiple formats."""

    def test_integer(self):
        assert parse_number("123") == 123.0

    def test_float(self):
        assert parse_number("12.50") == 12.5

    def test_indonesian_thousands(self):
        """Indonesian format: dots as thousands separators."""
        assert parse_number("125.000") == 125000.0
        assert parse_number("1.500.000") == 1500000.0

    def test_english_format(self):
        assert parse_number("1,234.56") == 1234.56

    def test_european_format(self):
        assert parse_number("1.234,56") == 1234.56

    def test_comma_decimal(self):
        assert parse_number("1,50") == 1.5

    def test_currency_prefix(self):
        assert parse_number("RM 9.00") == 9.0
        assert parse_number("$12.50") == 12.5

    def test_none(self):
        assert parse_number(None) == 0.0

    def test_empty_string(self):
        assert parse_number("") == 0.0

    def test_int_input(self):
        assert parse_number(42) == 42.0

    def test_float_input(self):
        assert parse_number(3.14) == 3.14

    def test_negative(self):
        assert parse_number("-16.000") == -16000.0

    def test_zero(self):
        assert parse_number("0") == 0.0


# ============================================================
# Tests: ReceiptExtraction
# ============================================================


class TestReceiptExtraction:
    def test_to_dict(self):
        extraction = ReceiptExtraction(
            vendor_name="Test Shop",
            date="2024-01-01",
            grand_total=100.0,
            line_items=[
                LineItem(1, "Coffee", 2, 3.50, 7.00),
            ],
        )
        d = extraction.to_dict()
        assert d["vendor"]["name"] == "Test Shop"
        assert d["financial_summary"]["grand_total"] == 100.0
        assert len(d["line_items"]) == 1
        assert d["line_items"][0]["description"] == "Coffee"

    def test_to_json(self):
        extraction = ReceiptExtraction(vendor_name="Shop")
        j = extraction.to_json()
        parsed = json.loads(j)
        assert parsed["vendor"]["name"] == "Shop"


# ============================================================
# Tests: convert_cord_annotation
# ============================================================


class TestConvertCordAnnotation:
    def test_basic_receipt(self):
        annotation = {
            "gt_parse": {
                "menu": [
                    {"nm": "Nasi Goreng", "cnt": "2", "price": "50.000"},
                    {"nm": "Iced Tea", "cnt": "1", "price": "15.000"},
                ],
                "sub_total": {"subtotal_price": "65.000", "tax_price": "6.500"},
                "total": {"total_price": "71.500"},
            }
        }

        result = convert_cord_annotation(annotation)

        assert len(result.line_items) == 2
        assert result.line_items[0].description == "Nasi Goreng"
        assert result.line_items[0].quantity == 2.0
        assert result.line_items[0].total_price == 50000.0
        assert result.subtotal == 65000.0
        assert result.tax_amount == 6500.0
        assert result.grand_total == 71500.0

    def test_single_menu_item_as_dict(self):
        """CORD sometimes wraps a single item as a dict, not list."""
        annotation = {
            "gt_parse": {
                "menu": {"nm": "Coffee", "cnt": "1", "price": "25.000"},
                "total": {"total_price": "25.000"},
            }
        }

        result = convert_cord_annotation(annotation)
        assert len(result.line_items) == 1
        assert result.line_items[0].description == "Coffee"

    def test_with_sub_items(self):
        annotation = {
            "gt_parse": {
                "menu": [
                    {
                        "nm": "Coffee",
                        "cnt": "1",
                        "price": "25.000",
                        "sub": {"nm": "Hot"},
                    }
                ],
                "total": {"total_price": "25.000"},
            }
        }

        result = convert_cord_annotation(annotation)
        assert "Hot" in result.line_items[0].description

    def test_with_sub_items_list(self):
        annotation = {
            "gt_parse": {
                "menu": [
                    {
                        "nm": "Coffee",
                        "cnt": "1",
                        "price": "25.000",
                        "sub": [{"nm": "Hot"}, {"nm": "Large"}],
                    }
                ],
                "total": {"total_price": "25.000"},
            }
        }

        result = convert_cord_annotation(annotation)
        assert "Hot" in result.line_items[0].description
        assert "Large" in result.line_items[0].description

    def test_computes_subtotal_if_missing(self):
        annotation = {
            "gt_parse": {
                "menu": [
                    {"nm": "Item A", "cnt": "1", "price": "10.000"},
                    {"nm": "Item B", "cnt": "1", "price": "20.000"},
                ],
                "total": {"total_price": "30.000"},
            }
        }

        result = convert_cord_annotation(annotation)
        assert result.subtotal == 30000.0  # Computed from items

    def test_empty_annotation(self):
        result = convert_cord_annotation({"gt_parse": {}})
        assert len(result.line_items) == 0
        assert result.grand_total == 0.0


# ============================================================
# Tests: convert_sroie_annotation
# ============================================================


class TestConvertSroieAnnotation:
    def test_basic_receipt(self):
        annotation = {
            "objects": {
                "text": ["BOOK", "TA", ".K"],
                "bbox": [[[72, 326], [25, 64]]],
                "entities": {
                    "company": "BOOK TA .K SDN BHD",
                    "date": "25/12/2018",
                    "address": "NO.53, JALAN SAGU",
                    "total": "9.00",
                },
            }
        }

        result = convert_sroie_annotation(annotation)
        assert result.vendor_name == "BOOK TA .K SDN BHD"
        assert result.date == "25/12/2018"
        assert result.grand_total == 9.0

    def test_empty_entities(self):
        annotation = {"objects": {"text": [], "bbox": [], "entities": {}}}
        result = convert_sroie_annotation(annotation)
        assert result.vendor_name == ""
        assert result.grand_total == 0.0


# ============================================================
# Tests: format_training_sample
# ============================================================


class TestFormatTrainingSample:
    def test_format(self):
        extraction = ReceiptExtraction(vendor_name="Test", grand_total=50.0)
        sample = format_training_sample("/path/to/image.png", extraction)

        assert sample["image_path"] == "/path/to/image.png"
        assert len(sample["conversations"]) == 2
        assert sample["conversations"][0]["role"] == "user"
        assert sample["conversations"][1]["role"] == "assistant"

        # Verify assistant response is valid JSON
        response = json.loads(sample["conversations"][1]["content"])
        assert response["vendor"]["name"] == "Test"
        assert response["financial_summary"]["grand_total"] == 50.0

    def test_prompt_content(self):
        extraction = ReceiptExtraction()
        sample = format_training_sample("/img.png", extraction)
        assert EXTRACTION_PROMPT in sample["conversations"][0]["content"]
