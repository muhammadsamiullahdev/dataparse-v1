"""
DataParse — 3-Way Financial Verification Engine (Week 9 Enhanced)

Uses Python's `decimal` module for exact fixed-point arithmetic to enforce:

  Check 1 (Line Extension):  Σ(qty × unit_price) == subtotal
  Check 2 (Grand Total):     subtotal - discount + tax + shipping/service + tip == grand_total
  Check 3 (Line Totals):     Σ(line_item.total_price) == subtotal
  Check 4 (Tax Sanity):      0 <= tax <= subtotal * 0.50 (for positive subtotal)

Documents pass ONLY when all checks produce discrepancies within tolerance.
Any discrepancy or anomaly generates structured AuditFlags for human review.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ── Helpers ──────────────────────────────────────────────────────────────────

TWO_PLACES = Decimal("0.01")


def _to_decimal(value: Any) -> Decimal:
    """Safely convert any numeric or string currency value to Decimal, rounding to 2 places."""
    if value is None:
        return Decimal("0.00")
    try:
        val_str = str(value).strip()
        val_str = re.sub(r"[^\d.-]", "", val_str)
        if not val_str or val_str in ("-", "."):
            return Decimal("0.00")
        return Decimal(val_str).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError):
        return Decimal("0.00")


# ── Result Dataclasses ───────────────────────────────────────────────────────

@dataclass
class AuditFlag:
    """Structured diagnostic flag highlighting specific audit concerns."""
    code: str
    message: str
    severity: str = "ERROR"  # "ERROR" (causes audit) or "WARNING"
    field: Optional[str] = None
    discrepancy: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
            "field": self.field,
            "discrepancy": self.discrepancy,
        }


@dataclass
class CheckResult:
    """Result of a single financial check."""
    name: str
    passed: bool
    expected: Decimal
    actual: Decimal
    discrepancy: Decimal

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "passed": self.passed,
            "expected": str(self.expected),
            "actual": str(self.actual),
            "discrepancy": str(self.discrepancy),
        }


@dataclass
class VerificationResult:
    """Complete verification outcome for a document."""
    verified: bool
    total_discrepancy: Decimal
    checks: list[CheckResult] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    audit_flags: list[AuditFlag] = field(default_factory=list)
    breakdown: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "verified": self.verified,
            "total_discrepancy": str(self.total_discrepancy),
            "checks": [c.to_dict() for c in self.checks],
            "errors": self.errors,
            "audit_flags": [f.to_dict() for f in self.audit_flags],
            "breakdown": self.breakdown,
        }


# ── Main Engine ──────────────────────────────────────────────────────────────

class MathEngine:
    """
    Deterministic financial verification engine with discount, tip, and tax anomaly handling.

    Parameters
    ----------
    tolerance : Decimal or str
        Maximum absolute discrepancy allowed per check.
        Default "0.00" means exact match required.
    """

    def __init__(self, tolerance: str = "0.00") -> None:
        self.tolerance = Decimal(tolerance)

    def verify(self, extraction: dict) -> VerificationResult:
        """
        Run financial verification checks on an extracted receipt/invoice.

        Parameters
        ----------
        extraction : dict
            Parsed JSON containing financial_summary and line_items.

        Returns
        -------
        VerificationResult with verified=True only if ALL core checks pass.
        """
        checks: list[CheckResult] = []
        errors: list[str] = []
        audit_flags: list[AuditFlag] = []

        # ── 1. Extract financial summary ─────────────────────────────────
        summary = extraction.get("financial_summary", {})
        if not summary:
            err = "Missing 'financial_summary' in extraction"
            errors.append(err)
            audit_flags.append(
                AuditFlag(
                    code="MISSING_FINANCIAL_SUMMARY",
                    message=err,
                    severity="ERROR",
                    field="financial_summary",
                )
            )
            return VerificationResult(
                verified=False,
                total_discrepancy=Decimal("0.00"),
                errors=errors,
                audit_flags=audit_flags,
            )

        subtotal = _to_decimal(summary.get("subtotal"))
        tax = _to_decimal(summary.get("tax_amount", 0))
        shipping = _to_decimal(
            summary.get("shipping_amount") or summary.get("service_charge", 0)
        )
        discount = _to_decimal(summary.get("discount_amount") or summary.get("discount", 0))
        tip = _to_decimal(
            summary.get("tip_amount") or summary.get("tip") or summary.get("gratuity", 0)
        )
        grand_total = _to_decimal(summary.get("grand_total"))

        # ── 2. Extract line items ────────────────────────────────────────
        line_items = extraction.get("line_items", [])
        if not isinstance(line_items, list):
            errors.append("'line_items' is not a list")
            audit_flags.append(
                AuditFlag(
                    code="INVALID_LINE_ITEMS",
                    message="'line_items' must be a list",
                    severity="ERROR",
                    field="line_items",
                )
            )
            line_items = []

        # If subtotal is zero or missing, but line items exist, attempt fallback
        if subtotal == Decimal("0.00") and line_items:
            fallback_subtotal = sum(
                _to_decimal(item.get("total_price", 0)) for item in line_items
            )
            if fallback_subtotal > Decimal("0.00"):
                subtotal = fallback_subtotal
                audit_flags.append(
                    AuditFlag(
                        code="INFERRED_SUBTOTAL",
                        message=f"Subtotal was inferred from line item totals (${subtotal})",
                        severity="WARNING",
                        field="subtotal",
                    )
                )

        # ── Check 1: Line Extension Check ────────────────────────────────
        # Σ(quantity × unit_price) should equal subtotal
        computed_subtotal_from_extensions = Decimal("0.00")
        for i, item in enumerate(line_items, start=1):
            qty = _to_decimal(item.get("quantity", 1))
            unit_price = _to_decimal(item.get("unit_price", 0))
            extension = (qty * unit_price).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
            computed_subtotal_from_extensions += extension

            item_total = _to_decimal(item.get("total_price", 0))
            if item_total > Decimal("0.00") and abs(extension - item_total) > self.tolerance:
                audit_flags.append(
                    AuditFlag(
                        code="LINE_EXTENSION_MISMATCH",
                        message=(
                            f"Line {i} ('{item.get('description', '')}'): "
                            f"{qty} × ${unit_price} = ${extension}, but total_price is ${item_total}"
                        ),
                        severity="ERROR",
                        field=f"line_items[{i-1}]",
                        discrepancy=str(abs(extension - item_total)),
                    )
                )

        disc_1 = abs(computed_subtotal_from_extensions - subtotal)
        check1_passed = disc_1 <= self.tolerance
        checks.append(
            CheckResult(
                name="line_extension_sum",
                passed=check1_passed,
                expected=subtotal,
                actual=computed_subtotal_from_extensions,
                discrepancy=disc_1,
            )
        )
        if not check1_passed:
            audit_flags.append(
                AuditFlag(
                    code="LINE_EXTENSIONS_MISMATCH",
                    message=(
                        f"Sum of (quantity × unit_price) (${computed_subtotal_from_extensions}) "
                        f"does not match subtotal (${subtotal})"
                    ),
                    severity="ERROR",
                    field="subtotal",
                    discrepancy=str(disc_1),
                )
            )

        # ── Check 2: Grand Total Check ───────────────────────────────────
        # subtotal - discount + tax + shipping + tip should equal grand_total
        computed_grand_total = (subtotal - discount + tax + shipping + tip).quantize(
            TWO_PLACES, rounding=ROUND_HALF_UP
        )
        disc_2 = abs(computed_grand_total - grand_total)
        check2_passed = disc_2 <= self.tolerance
        checks.append(
            CheckResult(
                name="grand_total_sum",
                passed=check2_passed,
                expected=grand_total,
                actual=computed_grand_total,
                discrepancy=disc_2,
            )
        )
        if not check2_passed:
            audit_flags.append(
                AuditFlag(
                    code="GRAND_TOTAL_MISMATCH",
                    message=(
                        f"Calculated grand total (${computed_grand_total}) differs from "
                        f"extracted grand total (${grand_total}) by ${disc_2}"
                    ),
                    severity="ERROR",
                    field="grand_total",
                    discrepancy=str(disc_2),
                )
            )

        # ── Check 3: Line Totals Sum Check ───────────────────────────────
        # Σ(line_item.total_price) should equal subtotal
        sum_line_totals = Decimal("0.00")
        for item in line_items:
            sum_line_totals += _to_decimal(item.get("total_price", 0))

        disc_3 = abs(sum_line_totals - subtotal)
        check3_passed = disc_3 <= self.tolerance
        checks.append(
            CheckResult(
                name="line_totals_sum",
                passed=check3_passed,
                expected=subtotal,
                actual=sum_line_totals,
                discrepancy=disc_3,
            )
        )
        if not check3_passed:
            audit_flags.append(
                AuditFlag(
                    code="LINE_TOTALS_MISMATCH",
                    message=(
                        f"Sum of line item totals (${sum_line_totals}) does not match "
                        f"subtotal (${subtotal})"
                    ),
                    severity="ERROR",
                    field="subtotal",
                    discrepancy=str(disc_3),
                )
            )

        # ── Check 4: Tax Sanity Check ────────────────────────────────────
        # Tax should not be negative, and typically should not exceed 50% of subtotal
        tax_passed = True
        tax_disc = Decimal("0.00")
        if tax < Decimal("0.00"):
            tax_passed = False
            audit_flags.append(
                AuditFlag(
                    code="NEGATIVE_TAX",
                    message=f"Negative tax amount detected: ${tax}",
                    severity="ERROR",
                    field="tax_amount",
                    discrepancy=str(abs(tax)),
                )
            )
        elif subtotal > Decimal("0.00") and tax > (subtotal * Decimal("0.50")):
            tax_passed = False
            tax_disc = tax - (subtotal * Decimal("0.50"))
            audit_flags.append(
                AuditFlag(
                    code="EXCESSIVE_TAX",
                    message=f"Tax amount (${tax}) exceeds 50% of subtotal (${subtotal})",
                    severity="WARNING",
                    field="tax_amount",
                    discrepancy=str(tax_disc),
                )
            )
        # Tax sanity violation is captured in audit_flags

        # ── 3. Final verdict ─────────────────────────────────────────────
        total_discrepancy = (disc_1 + disc_2 + disc_3).quantize(
            TWO_PLACES, rounding=ROUND_HALF_UP
        )

        # Only ERROR severity flags block verified status; WARNING flags do not block
        has_blocking_errors = any(f.severity == "ERROR" for f in audit_flags) or bool(errors)
        core_checks_passed = check1_passed and check2_passed and check3_passed
        all_passed = core_checks_passed and not has_blocking_errors

        breakdown = {
            "subtotal": str(subtotal),
            "discount": str(discount),
            "tax": str(tax),
            "shipping_or_service": str(shipping),
            "tip": str(tip),
            "grand_total": str(grand_total),
            "computed_grand_total": str(computed_grand_total),
        }

        if all_passed:
            logger.info("✓ Verification PASSED — discrepancy: %s", total_discrepancy)
        else:
            logger.info(
                "✗ Verification FAILED — flags: %s  discrepancy: %s",
                [f.code for f in audit_flags],
                total_discrepancy,
            )

        return VerificationResult(
            verified=all_passed,
            total_discrepancy=total_discrepancy,
            checks=checks,
            errors=errors,
            audit_flags=audit_flags,
            breakdown=breakdown,
        )
