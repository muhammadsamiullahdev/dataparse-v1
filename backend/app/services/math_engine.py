"""3-Way Financial Math Verification Engine.

Implements the DataParse spec's 3-Way Math Match:
1. Line-item check:   Σ(qty × unit_price) ≈ Σ(line_total)  for each line
2. Subtotal check:    Σ(line_totals) ≈ subtotal
3. Grand total check: subtotal + tax + shipping ≈ grand_total

All arithmetic uses Python's `decimal.Decimal` to avoid floating-point
rounding errors that would cause false audit flags.
"""

import logging
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP, InvalidOperation
from enum import Enum

logger = logging.getLogger(__name__)

# Tolerance for matching: ±0.02 covers common rounding in receipts
MATCH_TOLERANCE = Decimal("0.02")


class CheckResult(str, Enum):
    """Result of a single verification check."""
    PASS = "PASS"
    FAIL = "FAIL"
    SKIP = "SKIP"  # Insufficient data to verify


@dataclass
class LineItemCheck:
    """Verification result for a single line item."""
    line_number: int
    description: str
    quantity: Decimal
    unit_price: Decimal
    expected_total: Decimal  # qty × unit_price
    actual_total: Decimal    # line_total from OCR
    difference: Decimal = Decimal("0")
    result: CheckResult = CheckResult.SKIP

    @property
    def is_pass(self) -> bool:
        return self.result == CheckResult.PASS


@dataclass
class MathVerification:
    """Complete 3-way math verification result."""

    # Individual line item checks
    line_checks: list[LineItemCheck] = field(default_factory=list)

    # Subtotal check
    line_totals_sum: Decimal | None = None
    claimed_subtotal: Decimal | None = None
    subtotal_diff: Decimal = Decimal("0")
    subtotal_check: CheckResult = CheckResult.SKIP

    # Grand total check
    computed_grand_total: Decimal | None = None
    claimed_grand_total: Decimal | None = None
    grand_total_diff: Decimal = Decimal("0")
    grand_total_check: CheckResult = CheckResult.SKIP

    # Overall result
    overall_pass: bool = False
    confidence_score: Decimal = Decimal("0")
    issues: list[str] = field(default_factory=list)

    @property
    def checks_performed(self) -> int:
        count = 0
        if self.subtotal_check != CheckResult.SKIP:
            count += 1
        if self.grand_total_check != CheckResult.SKIP:
            count += 1
        count += sum(1 for lc in self.line_checks if lc.result != CheckResult.SKIP)
        return count

    @property
    def checks_passed(self) -> int:
        count = 0
        if self.subtotal_check == CheckResult.PASS:
            count += 1
        if self.grand_total_check == CheckResult.PASS:
            count += 1
        count += sum(1 for lc in self.line_checks if lc.result == CheckResult.PASS)
        return count


def _to_decimal(value) -> Decimal | None:
    """Safely convert a value to Decimal."""
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None


def _round_money(value: Decimal) -> Decimal:
    """Round to 2 decimal places using banker's rounding."""
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _within_tolerance(a: Decimal, b: Decimal, tolerance: Decimal = MATCH_TOLERANCE) -> bool:
    """Check if two values are within the match tolerance."""
    return abs(a - b) <= tolerance


def verify_line_items(
    line_items: list[dict],
) -> tuple[list[LineItemCheck], Decimal]:
    """Check 1: Verify each line item's qty × unit_price ≈ total_price.

    Args:
        line_items: list of dicts with quantity, unit_price, total_price, description

    Returns:
        Tuple of (list of LineItemCheck results, sum of line totals)
    """
    checks = []
    line_totals_sum = Decimal("0")

    for item in line_items:
        qty = _to_decimal(item.get("quantity", 1))
        unit_price = _to_decimal(item.get("unit_price", 0))
        total_price = _to_decimal(item.get("total_price", 0))
        line_number = item.get("line_number", 0)
        description = item.get("description", "")

        if qty is None or unit_price is None or total_price is None:
            checks.append(LineItemCheck(
                line_number=line_number,
                description=description,
                quantity=qty or Decimal("0"),
                unit_price=unit_price or Decimal("0"),
                expected_total=Decimal("0"),
                actual_total=total_price or Decimal("0"),
                result=CheckResult.SKIP,
            ))
            continue

        expected = _round_money(qty * unit_price)
        actual = _round_money(total_price)
        diff = abs(expected - actual)

        check = LineItemCheck(
            line_number=line_number,
            description=description,
            quantity=qty,
            unit_price=unit_price,
            expected_total=expected,
            actual_total=actual,
            difference=diff,
            result=CheckResult.PASS if _within_tolerance(expected, actual) else CheckResult.FAIL,
        )
        checks.append(check)
        line_totals_sum += actual

    return checks, _round_money(line_totals_sum)


def verify_subtotal(
    line_totals_sum: Decimal,
    claimed_subtotal: Decimal | None,
) -> tuple[CheckResult, Decimal]:
    """Check 2: Verify Σ(line_totals) ≈ subtotal.

    Returns:
        Tuple of (check result, difference)
    """
    if claimed_subtotal is None:
        return CheckResult.SKIP, Decimal("0")

    subtotal = _round_money(claimed_subtotal)
    diff = abs(line_totals_sum - subtotal)

    if _within_tolerance(line_totals_sum, subtotal):
        return CheckResult.PASS, diff
    return CheckResult.FAIL, diff


def verify_grand_total(
    subtotal: Decimal | None,
    tax_amount: Decimal | None,
    shipping_amount: Decimal | None,
    claimed_grand_total: Decimal | None,
) -> tuple[CheckResult, Decimal, Decimal]:
    """Check 3: Verify subtotal + tax + shipping ≈ grand_total.

    Returns:
        Tuple of (check result, computed total, difference)
    """
    if claimed_grand_total is None:
        return CheckResult.SKIP, Decimal("0"), Decimal("0")

    grand = _round_money(claimed_grand_total)
    sub = _round_money(subtotal or Decimal("0"))
    tax = _round_money(tax_amount or Decimal("0"))
    ship = _round_money(shipping_amount or Decimal("0"))

    computed = _round_money(sub + tax + ship)
    diff = abs(computed - grand)

    if _within_tolerance(computed, grand):
        return CheckResult.PASS, computed, diff
    return CheckResult.FAIL, computed, diff


def run_verification(
    line_items: list[dict],
    subtotal: Decimal | None = None,
    tax_amount: Decimal | None = None,
    shipping_amount: Decimal | None = None,
    grand_total: Decimal | None = None,
) -> MathVerification:
    """Run the full 3-way financial math verification.

    This is the main entry point for the math engine. It runs all three
    checks and produces an overall VERIFIED/REQUIRES_AUDIT determination.

    Args:
        line_items: list of dicts with quantity, unit_price, total_price
        subtotal: Claimed subtotal from extraction
        tax_amount: Claimed tax from extraction
        shipping_amount: Claimed shipping from extraction
        grand_total: Claimed grand total from extraction

    Returns:
        MathVerification with all check results and overall determination.
    """
    result = MathVerification()
    result.claimed_subtotal = _to_decimal(subtotal)
    result.claimed_grand_total = _to_decimal(grand_total)

    # --- Check 1: Line item verification ---
    result.line_checks, result.line_totals_sum = verify_line_items(line_items)

    # --- Check 2: Subtotal verification ---
    result.subtotal_check, result.subtotal_diff = verify_subtotal(
        result.line_totals_sum, result.claimed_subtotal
    )

    # --- Check 3: Grand total verification ---
    result.grand_total_check, result.computed_grand_total, result.grand_total_diff = verify_grand_total(
        result.claimed_subtotal or result.line_totals_sum,  # Fallback to line sum
        _to_decimal(tax_amount),
        _to_decimal(shipping_amount),
        result.claimed_grand_total,
    )

    # --- Collect issues ---
    for lc in result.line_checks:
        if lc.result == CheckResult.FAIL:
            result.issues.append(
                f"Line {lc.line_number} '{lc.description}': "
                f"expected {lc.expected_total}, got {lc.actual_total} "
                f"(diff={lc.difference})"
            )

    if result.subtotal_check == CheckResult.FAIL:
        result.issues.append(
            f"Subtotal mismatch: lines sum to {result.line_totals_sum}, "
            f"claimed {result.claimed_subtotal} (diff={result.subtotal_diff})"
        )

    if result.grand_total_check == CheckResult.FAIL:
        result.issues.append(
            f"Grand total mismatch: computed {result.computed_grand_total}, "
            f"claimed {result.claimed_grand_total} (diff={result.grand_total_diff})"
        )

    # --- Calculate confidence and overall pass/fail ---
    performed = result.checks_performed
    passed = result.checks_passed

    if performed == 0:
        # No checks possible — pass with low confidence
        result.overall_pass = True
        result.confidence_score = Decimal("0.500")
    else:
        ratio = Decimal(str(passed)) / Decimal(str(performed))
        result.confidence_score = _round_money(ratio)
        # Pass if all performed checks passed
        result.overall_pass = (passed == performed)

    logger.info(
        f"Math verification: {passed}/{performed} checks passed, "
        f"confidence={result.confidence_score}, "
        f"overall={'PASS' if result.overall_pass else 'FAIL'}"
        + (f", issues: {result.issues}" if result.issues else "")
    )

    return result
