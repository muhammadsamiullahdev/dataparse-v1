"""
DataParse — Confidence & Verification Routing Engine (Week 9)

Integrates deterministic financial verification with multi-tier confidence evaluation:
1. Field-level critical gates (grand total, subtotal must have >= 0.70 confidence)
2. Weighted composite confidence calculation:
     Vendor:       15%
     Invoice Date: 10%
     Grand Total:  35%
     Subtotal:     20%
     Line Items:   20%
3. Intelligent status classification:
     VERIFIED:        Math discrepancy <= tolerance AND composite confidence >= 0.85
     REQUIRES_AUDIT:  Math discrepancy > tolerance OR confidence < 0.85 OR critical field failure
     REJECTED:        Unintelligible / zero items and zero total
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Optional

from src.config import CONFIDENCE_THRESHOLD, MATH_TOLERANCE
from src.database.models import DocStatus
from src.verification.math_engine import AuditFlag, MathEngine, VerificationResult

logger = logging.getLogger(__name__)

# Field weighting in composite confidence score
FIELD_WEIGHTS = {
    "vendor": 0.15,
    "invoice_date": 0.10,
    "grand_total": 0.35,
    "subtotal": 0.20,
    "line_items": 0.20,
}

# Absolute minimum confidence allowed for critical financial fields
CRITICAL_FIELD_MIN_CONFIDENCE = 0.70


@dataclass
class RoutingDecision:
    """Outcome of the complete verification and confidence routing assessment."""
    status: str
    confidence_score: float
    math_verified: bool
    total_discrepancy: Decimal
    field_confidences: dict[str, float] = field(default_factory=dict)
    audit_flags: list[AuditFlag] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "confidence_score": round(self.confidence_score, 4),
            "math_verified": self.math_verified,
            "total_discrepancy": str(self.total_discrepancy),
            "field_confidences": {k: round(v, 4) for k, v in self.field_confidences.items()},
            "audit_flags": [f.to_dict() for f in self.audit_flags],
            "reasons": self.reasons,
        }


class VerificationRouter:
    """
    Evaluates extraction results against financial rules and confidence thresholds
    to determine whether to Auto-Accept (VERIFIED), Route to Audit (REQUIRES_AUDIT),
    or Reject (REJECTED).
    """

    def __init__(
        self,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        math_tolerance: str = MATH_TOLERANCE,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.math_engine = MathEngine(tolerance=math_tolerance)

    def _extract_field_confidences(self, extraction: dict) -> dict[str, float]:
        """Extract or infer confidence scores for each core field."""
        confs: dict[str, float] = {}

        # Vendor confidence
        vendor = extraction.get("vendor", {})
        if isinstance(vendor, dict) and vendor.get("confidence") is not None:
            confs["vendor"] = float(vendor["confidence"])
        elif isinstance(vendor, dict) and vendor.get("name"):
            confs["vendor"] = 0.95
        else:
            confs["vendor"] = 0.00

        # Date confidence
        inv_details = extraction.get("invoice_details", {})
        if isinstance(inv_details, dict) and inv_details.get("confidence") is not None:
            confs["invoice_date"] = float(inv_details["confidence"])
        elif isinstance(inv_details, dict) and inv_details.get("date"):
            confs["invoice_date"] = 0.95
        else:
            confs["invoice_date"] = 0.50

        # Financial summary fields
        summary = extraction.get("financial_summary", {})
        if isinstance(summary, dict):
            # Grand total
            gt_conf = summary.get("grand_total_confidence") or summary.get("confidence")
            if gt_conf is not None:
                confs["grand_total"] = float(gt_conf)
            elif summary.get("grand_total") is not None:
                confs["grand_total"] = 0.95
            else:
                confs["grand_total"] = 0.00

            # Subtotal
            sub_conf = summary.get("subtotal_confidence") or summary.get("confidence")
            if sub_conf is not None:
                confs["subtotal"] = float(sub_conf)
            elif summary.get("subtotal") is not None:
                confs["subtotal"] = 0.95
            else:
                confs["subtotal"] = 0.00
        else:
            confs["grand_total"] = 0.00
            confs["subtotal"] = 0.00

        # Line items average confidence
        raw_items = extraction.get("line_items", [])
        if isinstance(raw_items, list) and raw_items:
            item_confs = []
            for it in raw_items:
                if isinstance(it, dict) and it.get("confidence") is not None:
                    try:
                        item_confs.append(float(it["confidence"]))
                    except (ValueError, TypeError):
                        pass
            confs["line_items"] = sum(item_confs) / len(item_confs) if item_confs else 0.90
        else:
            confs["line_items"] = 0.00

        return confs

    def _compute_composite_confidence(self, field_confs: dict[str, float]) -> float:
        """Compute weighted average confidence score."""
        score = sum(
            field_confs.get(k, 0.0) * weight for k, weight in FIELD_WEIGHTS.items()
        )
        return min(max(score, 0.0), 1.0)

    def route(
        self,
        extraction: dict,
        math_result: Optional[VerificationResult] = None,
    ) -> RoutingDecision:
        """
        Execute deterministic math checks and evaluate confidence levels to route
        the document to VERIFIED, REQUIRES_AUDIT, or REJECTED.
        """
        audit_flags: list[AuditFlag] = []
        reasons: list[str] = []

        # 1. Run math verification if not precomputed
        if math_result is None:
            math_result = self.math_engine.verify(extraction)

        audit_flags.extend(math_result.audit_flags)

        # 2. Extract field confidences and calculate composite score
        field_confs = self._extract_field_confidences(extraction)
        composite_conf = self._compute_composite_confidence(field_confs)

        # 3. Check for REJECTED conditions (empty receipt / zero items and zero total)
        summary = extraction.get("financial_summary", {})
        line_items = extraction.get("line_items", [])
        grand_total = summary.get("grand_total") if isinstance(summary, dict) else None

        if (not line_items) and (not grand_total or float(grand_total) == 0):
            audit_flags.append(
                AuditFlag(
                    code="EMPTY_DOCUMENT",
                    message="Document has no line items and zero grand total; likely invalid scan",
                    severity="ERROR",
                )
            )
            reasons.append("Document appears empty or unintelligible.")
            return RoutingDecision(
                status=DocStatus.REJECTED,
                confidence_score=composite_conf,
                math_verified=False,
                total_discrepancy=math_result.total_discrepancy,
                field_confidences=field_confs,
                audit_flags=audit_flags,
                reasons=reasons,
            )

        # 4. Critical field confidence checks
        for critical_field in ["grand_total", "subtotal"]:
            field_score = field_confs.get(critical_field, 0.0)
            if field_score < CRITICAL_FIELD_MIN_CONFIDENCE:
                audit_flags.append(
                    AuditFlag(
                        code="CRITICAL_FIELD_LOW_CONFIDENCE",
                        message=(
                            f"Critical field '{critical_field}' confidence ({field_score:.2f}) "
                            f"is below mandatory threshold ({CRITICAL_FIELD_MIN_CONFIDENCE:.2f})"
                        ),
                        severity="ERROR",
                        field=critical_field,
                    )
                )
                reasons.append(f"Critical field '{critical_field}' has low confidence ({field_score:.2f}).")

        # 5. Math verification check
        if not math_result.verified:
            reasons.append(
                f"Financial verification failed with total discrepancy of ${math_result.total_discrepancy}."
            )

        # 6. Overall confidence threshold check
        if composite_conf < self.confidence_threshold:
            audit_flags.append(
                AuditFlag(
                    code="LOW_COMPOSITE_CONFIDENCE",
                    message=(
                        f"Overall composite confidence ({composite_conf:.2f}) "
                        f"is below target threshold ({self.confidence_threshold:.2f})"
                    ),
                    severity="ERROR",
                )
            )
            reasons.append(
                f"Overall confidence ({composite_conf:.2f}) is below threshold ({self.confidence_threshold:.2f})."
            )

        # 7. Final Routing Decision
        has_blocking_errors = any(f.severity == "ERROR" for f in audit_flags)
        if math_result.verified and not has_blocking_errors and composite_conf >= self.confidence_threshold:
            status = DocStatus.VERIFIED
            reasons.append("All financial checks passed and confidence meets auto-approval criteria.")
        else:
            status = DocStatus.REQUIRES_AUDIT

        return RoutingDecision(
            status=status,
            confidence_score=composite_conf,
            math_verified=math_result.verified,
            total_discrepancy=math_result.total_discrepancy,
            field_confidences=field_confs,
            audit_flags=audit_flags,
            reasons=reasons,
        )
