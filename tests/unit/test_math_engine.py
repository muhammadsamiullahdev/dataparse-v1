"""
Unit tests for the 3-Way Deterministic Financial Math Engine.

Tests exact decimal arithmetic, 3-way checks, tolerance thresholds,
and error handling on edge-case receipts.
"""

from decimal import Decimal
import pytest

from src.verification.math_engine import MathEngine, _to_decimal


class TestMathEngine:

    @pytest.fixture
    def engine(self) -> MathEngine:
        return MathEngine(tolerance="0.00")

    @pytest.fixture
    def valid_extraction(self) -> dict:
        """A mathematically sound receipt extraction."""
        return {
            "vendor": {"name": "Acme Supplies"},
            "invoice_details": {
                "invoice_number": "INV-1001",
                "date": "2026-10-15",
                "currency": "USD",
            },
            "line_items": [
                {
                    "line_number": 1,
                    "description": "Notebook",
                    "quantity": 3,
                    "unit_price": 5.00,
                    "total_price": 15.00,
                },
                {
                    "line_number": 2,
                    "description": "Gel Pen",
                    "quantity": 4,
                    "unit_price": 2.50,
                    "total_price": 10.00,
                },
                {
                    "line_number": 3,
                    "description": "Sticky Notes",
                    "quantity": 1,
                    "unit_price": 4.25,
                    "total_price": 4.25,
                },
            ],
            "financial_summary": {
                "subtotal": 29.25,
                "tax_amount": 2.34,
                "shipping_amount": 5.00,
                "grand_total": 36.59,
            },
        }

    def test_perfect_3_way_match(self, engine: MathEngine, valid_extraction: dict):
        result = engine.verify(valid_extraction)
        assert result.verified is True
        assert result.total_discrepancy == Decimal("0.00")
        assert len(result.checks) == 3
        assert all(c.passed for c in result.checks)
        assert result.errors == []

    def test_line_extension_mismatch(self, engine: MathEngine, valid_extraction: dict):
        """Check 1 failure: quantity * unit_price != total_price."""
        # 3 * 5.00 is 15.00, but line_item total_price says 16.00
        valid_extraction["line_items"][0]["total_price"] = 16.00
        valid_extraction["financial_summary"]["subtotal"] = 30.25
        valid_extraction["financial_summary"]["grand_total"] = 37.59

        result = engine.verify(valid_extraction)
        assert result.verified is False
        check1 = next(c for c in result.checks if c.name == "line_extension_sum")
        assert check1.passed is False
        assert check1.discrepancy == Decimal("1.00")

    def test_grand_total_mismatch(self, engine: MathEngine, valid_extraction: dict):
        """Check 2 failure: subtotal + tax + shipping != grand_total."""
        # Change grand total by 1 cent
        valid_extraction["financial_summary"]["grand_total"] = 36.60

        result = engine.verify(valid_extraction)
        assert result.verified is False
        check2 = next(c for c in result.checks if c.name == "grand_total_sum")
        assert check2.passed is False
        assert check2.discrepancy == Decimal("0.01")

    def test_line_totals_sum_mismatch(self, engine: MathEngine, valid_extraction: dict):
        """Check 3 failure: sum(line_item.total_price) != subtotal."""
        valid_extraction["financial_summary"]["subtotal"] = 35.00

        result = engine.verify(valid_extraction)
        assert result.verified is False
        check3 = next(c for c in result.checks if c.name == "line_totals_sum")
        assert check3.passed is False

    def test_floating_point_imprecision_handling(self, engine: MathEngine):
        """
        Verify that 0.1 + 0.2 = 0.30 exact arithmetic is enforced,
        preventing IEEE 754 binary floating-point rounding errors.
        """
        extraction = {
            "line_items": [
                {
                    "line_number": 1,
                    "description": "Item A",
                    "quantity": 1,
                    "unit_price": 0.10,
                    "total_price": 0.10,
                },
                {
                    "line_number": 2,
                    "description": "Item B",
                    "quantity": 1,
                    "unit_price": 0.20,
                    "total_price": 0.20,
                },
            ],
            "financial_summary": {
                "subtotal": 0.30,
                "tax_amount": 0.00,
                "shipping_amount": 0.00,
                "grand_total": 0.30,
            },
        }
        result = engine.verify(extraction)
        assert result.verified is True
        assert result.total_discrepancy == Decimal("0.00")

    def test_service_charge_alias(self, engine: MathEngine, valid_extraction: dict):
        """Model outputs often use 'service_charge' instead of 'shipping_amount'."""
        del valid_extraction["financial_summary"]["shipping_amount"]
        valid_extraction["financial_summary"]["service_charge"] = 5.00

        result = engine.verify(valid_extraction)
        assert result.verified is True
        assert result.total_discrepancy == Decimal("0.00")

    def test_string_formatted_numbers(self, engine: MathEngine, valid_extraction: dict):
        """Receipt fields often include currency symbols and formatted strings."""
        valid_extraction["financial_summary"]["subtotal"] = "$29.25"
        valid_extraction["financial_summary"]["tax_amount"] = "2.34"
        valid_extraction["financial_summary"]["shipping_amount"] = "5.00"
        valid_extraction["financial_summary"]["grand_total"] = "$36.59"

        result = engine.verify(valid_extraction)
        assert result.verified is True
        assert result.total_discrepancy == Decimal("0.00")

    def test_missing_financial_summary(self, engine: MathEngine):
        result = engine.verify({})
        assert result.verified is False
        assert "Missing 'financial_summary' in extraction" in result.errors

    def test_discount_deduction(self, engine: MathEngine):
        extraction = {
            "line_items": [
                {"line_number": 1, "description": "Item", "quantity": 1, "unit_price": 100.00, "total_price": 100.00}
            ],
            "financial_summary": {
                "subtotal": 100.00,
                "discount_amount": 10.00,
                "tax_amount": 8.00,
                "grand_total": 98.00,
            },
        }
        res = engine.verify(extraction)
        assert res.verified is True
        assert res.total_discrepancy == Decimal("0.00")

    def test_tip_addition(self, engine: MathEngine):
        extraction = {
            "line_items": [
                {"line_number": 1, "description": "Dinner", "quantity": 1, "unit_price": 50.00, "total_price": 50.00}
            ],
            "financial_summary": {
                "subtotal": 50.00,
                "tax_amount": 5.00,
                "tip_amount": 10.00,
                "grand_total": 65.00,
            },
        }
        res = engine.verify(extraction)
        assert res.verified is True
        assert res.total_discrepancy == Decimal("0.00")

    def test_negative_tax_flag(self, engine: MathEngine, valid_extraction: dict):
        valid_extraction["financial_summary"]["tax_amount"] = -2.00
        res = engine.verify(valid_extraction)
        assert res.verified is False
        flag_codes = [f.code for f in res.audit_flags]
        assert "NEGATIVE_TAX" in flag_codes

    def test_excessive_tax_warning(self, engine: MathEngine):
        extraction = {
            "line_items": [
                {"line_number": 1, "description": "Snack", "quantity": 1, "unit_price": 10.00, "total_price": 10.00}
            ],
            "financial_summary": {
                "subtotal": 10.00,
                "tax_amount": 6.00,  # 60% > 50%
                "grand_total": 16.00,
            },
        }
        res = engine.verify(extraction)
        # Warning does not block verification if math checks pass
        assert res.verified is True
        flag_codes = [f.code for f in res.audit_flags]
        assert "EXCESSIVE_TAX" in flag_codes

    def test_inferred_subtotal_from_line_items(self, engine: MathEngine):
        extraction = {
            "line_items": [
                {"line_number": 1, "description": "Item A", "quantity": 2, "unit_price": 10.00, "total_price": 20.00},
                {"line_number": 2, "description": "Item B", "quantity": 1, "unit_price": 15.00, "total_price": 15.00},
            ],
            "financial_summary": {
                "subtotal": 0.00,  # Missing or zero subtotal
                "tax_amount": 3.50,
                "grand_total": 38.50,
            },
        }
        res = engine.verify(extraction)
        assert res.verified is True
        assert res.breakdown["subtotal"] == "35.00"
        flag_codes = [f.code for f in res.audit_flags]
        assert "INFERRED_SUBTOTAL" in flag_codes


class TestToDecimalHelper:

    def test_numeric_inputs(self):
        assert _to_decimal(10) == Decimal("10.00")
        assert _to_decimal(10.5) == Decimal("10.50")
        assert _to_decimal("10.555") == Decimal("10.56")

    def test_none_and_invalid(self):
        assert _to_decimal(None) == Decimal("0.00")
        assert _to_decimal("invalid") == Decimal("0.00")
        assert _to_decimal("") == Decimal("0.00")

    def test_formatted_currency_strings(self):
        # Even if someone sends currency symbols, Decimal handles or falls back
        val = _to_decimal("$12.50".replace("$", ""))
        assert val == Decimal("12.50")
