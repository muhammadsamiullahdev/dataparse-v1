"""
DataParse — Stage 3: Spatial Coordinate Alignment Engine

Aligns structured entity fields and line items extracted by Stage 2 (Qwen2.5-1.5B)
to the exact physical bounding box coordinates captured by Stage 1 (RapidOCR).

Produces normalized 1000x1000 canvas coordinates for:
- Vendor Name
- Invoice Number
- Invoice Date
- Subtotal, Tax, Discounts, Shipping, Tip, Grand Total
- Line Item row bounding boxes
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from src.ocr.deep_ocr import SpatialToken

logger = logging.getLogger(__name__)


def _normalize_str(text: str) -> str:
    """Strip special characters and lowercase for fuzzy matching."""
    return re.sub(r"[^a-zA-Z0-9]", "", str(text)).lower()


class CoordinateAligner:
    """
    Aligns Stage 2 LLM extraction outputs with Stage 1 SpatialTokens.
    """

    def align(
        self,
        tokens: list[SpatialToken],
        extraction: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Map extraction fields to spatial token bounding boxes.
        Returns the bounding box dictionary formatted for the Audit Canvas:
        {
            "vendor": [0, x0, y0, x1, y1] | None,
            "inv": [0, x0, y0, x1, y1] | None,
            "date": [0, x0, y0, x1, y1] | None,
            "sub": [0, x0, y0, x1, y1] | None,
            "tax": [0, x0, y0, x1, y1] | None,
            "disc": [0, x0, y0, x1, y1] | None,
            "ship": [0, x0, y0, x1, y1] | None,
            "tip": [0, x0, y0, x1, y1] | None,
            "grand": [0, x0, y0, x1, y1] | None,
            "lines": list of [0, x0, y0, x1, y1],
        }
        """
        if not tokens or not extraction:
            return {
                "vendor": None,
                "inv": None,
                "date": None,
                "sub": None,
                "tax": None,
                "disc": None,
                "ship": None,
                "tip": None,
                "grand": None,
                "lines": [],
            }

        vendor_name = extraction.get("vendor", {}).get("name")
        inv_details = extraction.get("invoice_details", {})
        fin_summary = extraction.get("financial_summary", {})
        line_items = extraction.get("line_items", [])

        # 1. Vendor Name
        vendor_box = self._find_phrase_box(tokens, vendor_name) if vendor_name else None

        # 2. Invoice Details
        inv_box = None
        inv_num = inv_details.get("invoice_number")
        if inv_num:
            inv_box = self._find_phrase_box(tokens, inv_num)

        date_box = None
        inv_date = inv_details.get("date")
        if inv_date:
            date_box = self._find_date_box(tokens, inv_date)

        # 3. Financial Totals
        sub_val = fin_summary.get("subtotal")
        sub_box = self._find_amount_box(tokens, sub_val, anchor="subtotal")

        tax_val = fin_summary.get("tax_amount")
        tax_box = self._find_amount_box(tokens, tax_val, anchor="tax")

        disc_val = fin_summary.get("discount_amount")
        disc_box = self._find_amount_box(tokens, disc_val, anchor="discount")

        ship_val = fin_summary.get("shipping_amount")
        ship_box = self._find_amount_box(tokens, ship_val, anchor="shipping")

        tip_val = fin_summary.get("tip_amount")
        tip_box = self._find_amount_box(tokens, tip_val, anchor="tip")

        grand_val = fin_summary.get("grand_total")
        grand_box = self._find_amount_box(tokens, grand_val, anchor="total")

        # 4. Line Items
        line_boxes = []
        for item in line_items:
            bbox = item.get("bounding_box")
            if bbox and isinstance(bbox, (list, tuple)) and len(bbox) == 5:
                line_boxes.append(list(bbox))
            else:
                desc = item.get("description", "")
                tot = item.get("total_price")
                l_box = self._find_line_item_box(tokens, desc, tot)
                line_boxes.append(l_box)

        return {
            "vendor": vendor_box,
            "inv": inv_box,
            "date": date_box,
            "sub": sub_box,
            "tax": tax_box,
            "disc": disc_box,
            "ship": ship_box,
            "tip": tip_box,
            "grand": grand_box,
            "lines": line_boxes,
        }

    # ── Internal Spatial Matching Helpers ─────────────────────────────────────

    def _find_phrase_box(self, tokens: list[SpatialToken], phrase: str) -> Optional[list[int]]:
        """Find a word or phrase in spatial tokens and return tight enclosing box."""
        if not phrase or not tokens:
            return None

        p_norm = _normalize_str(phrase)
        if not p_norm:
            return None

        # Check for exact single token match first
        for tok in tokens:
            t_norm = _normalize_str(tok.text)
            if t_norm == p_norm:
                return tok.bbox

        # Multi-word sequence match
        words = phrase.split()
        if len(words) > 1:
            matched_tokens = []
            for w in words:
                w_norm = _normalize_str(w)
                if not w_norm:
                    continue
                for tok in tokens:
                    if w_norm in _normalize_str(tok.text):
                        if tok not in matched_tokens:
                            matched_tokens.append(tok)
                        break
            if len(matched_tokens) >= max(2, len(words) - 1):
                return [
                    0,
                    min(t.x0 for t in matched_tokens),
                    min(t.y0 for t in matched_tokens),
                    max(t.x1 for t in matched_tokens),
                    max(t.y1 for t in matched_tokens),
                ]

        # Single token substring match (phrase is substring of token)
        for tok in tokens:
            t_norm = _normalize_str(tok.text)
            if p_norm in t_norm and len(p_norm) >= 3:
                return tok.bbox

        return None

    def _find_date_box(self, tokens: list[SpatialToken], date_str: str) -> Optional[list[int]]:
        """Match date tokens (e.g. 01/16/24, 2024-01-16)."""
        date_box = self._find_phrase_box(tokens, date_str)
        if date_box:
            return date_box

        # Search for date pattern tokens if direct string match fails
        date_regex = re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b")
        for tok in tokens:
            if date_regex.search(tok.text):
                return tok.bbox

        return None

    def _find_amount_box(
        self,
        tokens: list[SpatialToken],
        amount: Optional[float | int | str],
        anchor: Optional[str] = None,
    ) -> Optional[list[int]]:
        """Locate numeric currency amounts near optional anchor words (e.g. TOTAL, TAX)."""
        if amount is None or not tokens:
            return None

        try:
            amt_val = float(amount)
        except (ValueError, TypeError):
            return None

        # Build candidate representations
        # If amount has cents, do not include truncated integer (e.g. '1' for 1.34)
        if abs(amt_val - round(amt_val)) > 0.001:
            candidates = {
                f"{amt_val:.2f}",
                f"{amt_val:.2f}".replace(".", ","),
            }
        else:
            candidates = {
                f"{amt_val:.2f}",
                str(int(amt_val)),
                f"{amt_val:.2f}".replace(".", ","),
            }

        matched_tokens = []
        for tok in tokens:
            for cand in candidates:
                if cand in tok.text or _normalize_str(cand) in _normalize_str(tok.text):
                    matched_tokens.append(tok)
                    break

        if not matched_tokens:
            return None

        # If anchor is provided (e.g. 'subtotal', 'tax'), pick the candidate closest vertically to the anchor
        if anchor:
            anchor_box = self._find_phrase_box(tokens, anchor)
            if anchor_box:
                anchor_cy = (anchor_box[2] + anchor_box[4]) / 2
                # Check for same horizontal band first
                same_band = [t for t in matched_tokens if abs(((t.y0 + t.y1) / 2) - anchor_cy) <= 20 and t.x0 >= anchor_box[1] - 10]
                if same_band:
                    best = min(same_band, key=lambda t: abs(((t.y0 + t.y1) / 2) - anchor_cy))
                    return best.bbox
                if len(matched_tokens) > 1:
                    matched_tokens.sort(key=lambda t: abs(((t.y0 + t.y1) / 2) - anchor_cy))
                    return matched_tokens[0].bbox

        # For grand total, pick the lowest candidate on page
        if anchor and "total" in anchor.lower() and "sub" not in anchor.lower():
            return max(matched_tokens, key=lambda t: t.y1).bbox

        return matched_tokens[0].bbox

    def _find_line_item_box(
        self, tokens: list[SpatialToken], desc: str, price: Optional[float]
    ) -> Optional[list[int]]:
        """Combine line item description and total price into row bounding box."""
        d_box = self._find_phrase_box(tokens, desc) if desc else None
        p_box = self._find_amount_box(tokens, price) if price is not None else None

        if d_box and p_box:
            # If vertically within 35 units, merge into row box
            if abs(((d_box[2] + d_box[4]) / 2) - ((p_box[2] + p_box[4]) / 2)) <= 40:
                return [
                    0,
                    min(d_box[1], p_box[1]),
                    min(d_box[2], p_box[2]),
                    max(d_box[3], p_box[3]),
                    max(d_box[4], p_box[4]),
                ]
            return d_box

        return d_box or p_box


# Global Singleton
coordinate_aligner = CoordinateAligner()
