"""
Unit tests for the Confidence & Verification Router.

Validates multi-tier confidence evaluation, critical field gates,
audit flag propagation, and status routing (VERIFIED, REQUIRES_AUDIT, REJECTED).
"""

from decimal import Decimal
import pytest

from src.database.models import DocStatus
from src.verification.router import VerificationRouter, CRITICAL_FIELD_MIN_CONFIDENCE


@pytest.fixture
def router() -> VerificationRouter:
    return VerificationRouter(confidence_threshold=0.85, math_tolerance="0.00")


@pytest.fixture
def valid_receipt() -> dict:
    return {
        "vendor": {"name": "SuperStore Express", "confidence": 0.95},
        "invoice_details": {
            "invoice_number": "SS-4421",
            "date": "2026-10-18",
            "confidence": 0.92,
        },
        "line_items": [
            {
                "line_number": 1,
                "description": "Apples",
                "quantity": 2,
                "unit_price": 3.00,
                "total_price": 6.00,
                "confidence": 0.96,
            },
            {
                "line_number": 2,
                "description": "Bread",
                "quantity": 1,
                "unit_price": 4.00,
                "total_price": 4.00,
                "confidence": 0.94,
            },
        ],
        "financial_summary": {
            "subtotal": 10.00,
            "tax_amount": 1.00,
            "shipping_amount": 0.00,
            "grand_total": 11.00,
            "subtotal_confidence": 0.95,
            "grand_total_confidence": 0.98,
        },
    }


class TestVerificationRouter:

    def test_auto_accept_verified(self, router: VerificationRouter, valid_receipt: dict):
        decision = router.route(valid_receipt)
        assert decision.status == DocStatus.VERIFIED
        assert decision.math_verified is True
        assert decision.total_discrepancy == Decimal("0.00")
        assert decision.confidence_score >= 0.85
        assert len([f for f in decision.audit_flags if f.severity == "ERROR"]) == 0

    def test_math_failure_routes_to_audit(self, router: VerificationRouter, valid_receipt: dict):
        # Mismatch in grand total
        valid_receipt["financial_summary"]["grand_total"] = 12.00
        decision = router.route(valid_receipt)
        assert decision.status == DocStatus.REQUIRES_AUDIT
        assert decision.math_verified is False
        assert decision.total_discrepancy == Decimal("1.00")
        flag_codes = [f.code for f in decision.audit_flags]
        assert "GRAND_TOTAL_MISMATCH" in flag_codes

    def test_critical_field_low_confidence_gate(self, router: VerificationRouter, valid_receipt: dict):
        # Grand total confidence is 0.60 (< 0.70 critical minimum threshold)
        valid_receipt["financial_summary"]["grand_total_confidence"] = 0.60
        decision = router.route(valid_receipt)
        assert decision.status == DocStatus.REQUIRES_AUDIT
        flag_codes = [f.code for f in decision.audit_flags]
        assert "CRITICAL_FIELD_LOW_CONFIDENCE" in flag_codes

    def test_low_composite_confidence_routes_to_audit(self, router: VerificationRouter, valid_receipt: dict):
        # Math is perfect, but line item and vendor confidences are very low
        valid_receipt["vendor"]["confidence"] = 0.50
        valid_receipt["line_items"][0]["confidence"] = 0.50
        valid_receipt["line_items"][1]["confidence"] = 0.50
        valid_receipt["financial_summary"]["subtotal_confidence"] = 0.72
        valid_receipt["financial_summary"]["grand_total_confidence"] = 0.72

        decision = router.route(valid_receipt)
        assert decision.status == DocStatus.REQUIRES_AUDIT
        assert decision.math_verified is True
        assert decision.confidence_score < 0.85
        flag_codes = [f.code for f in decision.audit_flags]
        assert "LOW_COMPOSITE_CONFIDENCE" in flag_codes

    def test_empty_document_routes_to_rejected(self, router: VerificationRouter):
        empty_extraction = {
            "vendor": {},
            "line_items": [],
            "financial_summary": {"subtotal": 0.0, "grand_total": 0.0},
        }
        decision = router.route(empty_extraction)
        assert decision.status == DocStatus.REJECTED
        flag_codes = [f.code for f in decision.audit_flags]
        assert "EMPTY_DOCUMENT" in flag_codes
