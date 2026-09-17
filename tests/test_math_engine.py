"""Unit tests for the 3-Way Financial Math Verification Engine."""

from decimal import Decimal

import pytest

from backend.app.services.math_engine import (
    CheckResult,
    MathVerification,
    run_verification,
    verify_grand_total,
    verify_line_items,
    verify_subtotal,
)


# ============================================================
# Test verify_line_items (Check 1)
# ============================================================

class TestLineItemVerification:
    """Tests for individual line item qty × price = total checks."""

    def test_single_item_exact_match(self):
        """1 × 193.00 = 193.00 → PASS."""
        items = [{"line_number": 1, "description": "Shoes", "quantity": 1, "unit_price": 193.00, "total_price": 193.00}]
        checks, total = verify_line_items(items)
        assert len(checks) == 1
        assert checks[0].result == CheckResult.PASS
        assert total == Decimal("193.00")

    def test_multiple_items(self):
        """Multiple items all matching."""
        items = [
            {"line_number": 1, "description": "A", "quantity": 2, "unit_price": "10.00", "total_price": "20.00"},
            {"line_number": 2, "description": "B", "quantity": 3, "unit_price": "5.50", "total_price": "16.50"},
        ]
        checks, total = verify_line_items(items)
        assert all(c.result == CheckResult.PASS for c in checks)
        assert total == Decimal("36.50")

    def test_item_mismatch(self):
        """2 × 10.00 ≠ 25.00 → FAIL."""
        items = [{"line_number": 1, "description": "Widget", "quantity": 2, "unit_price": "10.00", "total_price": "25.00"}]
        checks, _ = verify_line_items(items)
        assert checks[0].result == CheckResult.FAIL
        assert checks[0].difference == Decimal("5.00")

    def test_within_tolerance(self):
        """Rounding within ±0.02 → PASS."""
        items = [{"line_number": 1, "description": "X", "quantity": 3, "unit_price": "3.33", "total_price": "9.99"}]
        checks, _ = verify_line_items(items)
        assert checks[0].result == CheckResult.PASS  # 3 × 3.33 = 9.99

    def test_missing_data_skips(self):
        """Missing quantity AND unit_price → SKIP (None values)."""
        items = [{"line_number": 1, "description": "Y", "total_price": "10.00"}]
        checks, _ = verify_line_items(items)
        # quantity defaults to 1 and unit_price defaults to 0 from .get()
        # so 1 × 0 ≠ 10.00 → FAIL (not SKIP, because values are parseable)
        assert checks[0].result == CheckResult.FAIL

    def test_empty_items(self):
        """No items → empty checks, zero total."""
        checks, total = verify_line_items([])
        assert checks == []
        assert total == Decimal("0.00")


# ============================================================
# Test verify_subtotal (Check 2)
# ============================================================

class TestSubtotalVerification:
    """Tests for Σ(line_totals) ≈ subtotal check."""

    def test_exact_match(self):
        result, diff = verify_subtotal(Decimal("193.00"), Decimal("193.00"))
        assert result == CheckResult.PASS
        assert diff == Decimal("0.00")

    def test_within_tolerance(self):
        result, diff = verify_subtotal(Decimal("193.01"), Decimal("193.00"))
        assert result == CheckResult.PASS

    def test_mismatch(self):
        result, diff = verify_subtotal(Decimal("200.00"), Decimal("193.00"))
        assert result == CheckResult.FAIL
        assert diff == Decimal("7.00")

    def test_no_subtotal(self):
        result, _ = verify_subtotal(Decimal("193.00"), None)
        assert result == CheckResult.SKIP


# ============================================================
# Test verify_grand_total (Check 3)
# ============================================================

class TestGrandTotalVerification:
    """Tests for subtotal + tax + shipping ≈ grand_total check."""

    def test_exact_match(self):
        result, computed, diff = verify_grand_total(
            Decimal("100.00"), Decimal("6.00"), Decimal("5.00"), Decimal("111.00")
        )
        assert result == CheckResult.PASS
        assert computed == Decimal("111.00")

    def test_no_tax_no_shipping(self):
        result, computed, _ = verify_grand_total(
            Decimal("193.00"), Decimal("0"), None, Decimal("193.00")
        )
        assert result == CheckResult.PASS

    def test_mismatch(self):
        result, computed, diff = verify_grand_total(
            Decimal("100.00"), Decimal("6.00"), None, Decimal("200.00")
        )
        assert result == CheckResult.FAIL
        assert diff == Decimal("94.00")

    def test_no_grand_total(self):
        result, _, _ = verify_grand_total(Decimal("100.00"), None, None, None)
        assert result == CheckResult.SKIP


# ============================================================
# Test run_verification (Full 3-way)
# ============================================================

class TestFullVerification:
    """Tests for the complete 3-way verification pipeline."""

    def test_perfect_receipt(self):
        """All checks pass → VERIFIED."""
        items = [
            {"line_number": 1, "description": "Shoes", "quantity": 1, "unit_price": "193.00", "total_price": "193.00"},
        ]
        result = run_verification(
            line_items=items,
            subtotal=Decimal("193.00"),
            tax_amount=Decimal("0.00"),
            grand_total=Decimal("193.00"),
        )
        assert result.overall_pass is True
        assert result.confidence_score == Decimal("1.00")
        assert len(result.issues) == 0

    def test_realistic_receipt_with_tax(self):
        """Multiple items + tax → VERIFIED."""
        items = [
            {"line_number": 1, "description": "Coffee", "quantity": 2, "unit_price": "4.50", "total_price": "9.00"},
            {"line_number": 2, "description": "Cake", "quantity": 1, "unit_price": "6.00", "total_price": "6.00"},
        ]
        result = run_verification(
            line_items=items,
            subtotal=Decimal("15.00"),
            tax_amount=Decimal("0.90"),
            grand_total=Decimal("15.90"),
        )
        assert result.overall_pass is True
        assert result.confidence_score == Decimal("1.00")

    def test_line_item_failure(self):
        """Line item math wrong → REQUIRES_AUDIT."""
        items = [
            {"line_number": 1, "description": "Widget", "quantity": 2, "unit_price": "10.00", "total_price": "25.00"},
        ]
        result = run_verification(
            line_items=items,
            subtotal=Decimal("25.00"),
            grand_total=Decimal("25.00"),
        )
        assert result.overall_pass is False
        assert len(result.issues) >= 1
        assert "Line 1" in result.issues[0]

    def test_subtotal_failure(self):
        """Subtotal doesn't match line sum → REQUIRES_AUDIT."""
        items = [
            {"line_number": 1, "description": "A", "quantity": 1, "unit_price": "10.00", "total_price": "10.00"},
        ]
        result = run_verification(
            line_items=items,
            subtotal=Decimal("50.00"),
            grand_total=Decimal("50.00"),
        )
        assert result.overall_pass is False
        assert any("Subtotal mismatch" in i for i in result.issues)

    def test_grand_total_failure(self):
        """Grand total doesn't match → REQUIRES_AUDIT."""
        items = [
            {"line_number": 1, "description": "A", "quantity": 1, "unit_price": "10.00", "total_price": "10.00"},
        ]
        result = run_verification(
            line_items=items,
            subtotal=Decimal("10.00"),
            tax_amount=Decimal("0.60"),
            grand_total=Decimal("100.00"),
        )
        assert result.overall_pass is False
        assert any("Grand total mismatch" in i for i in result.issues)

    def test_no_data_passes_with_low_confidence(self):
        """No items, no totals → PASS with 50% confidence."""
        result = run_verification(line_items=[])
        assert result.overall_pass is True
        assert result.confidence_score == Decimal("0.50")

    def test_sroie_receipt_0000(self):
        """Simulate the actual SROIE receipt 0000 values we extracted."""
        items = [
            {"line_number": 1, "description": "KINGS SAFETY SHOES KWD 805", "quantity": 1, "unit_price": "193.00", "total_price": "193.00"},
        ]
        result = run_verification(
            line_items=items,
            subtotal=Decimal("193.00"),
            tax_amount=Decimal("0.00"),
            grand_total=Decimal("193.00"),
        )
        assert result.overall_pass is True
        assert result.confidence_score == Decimal("1.00")
        assert result.checks_performed == 3
        assert result.checks_passed == 3
