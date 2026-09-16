"""Structured data extractor — converts spatial layout into invoice JSON.

Takes a DocumentLayout (from layout_parser) and extracts structured fields:
- Vendor name, address, tax ID
- Invoice number, date, due date
- Line items (description, qty, unit price, total)
- Financial summary (subtotal, tax, grand total)
"""

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

from backend.app.services.layout_parser import (
    DocumentLayout,
    TextBlock,
    ZoneType,
)

logger = logging.getLogger(__name__)


@dataclass
class ExtractedLineItem:
    """A single extracted line item from a receipt/invoice."""
    line_number: int = 0
    description: str = ""
    quantity: Decimal = Decimal("1")
    unit_price: Decimal = Decimal("0")
    total_price: Decimal = Decimal("0")
    confidence: float = 0.0
    bbox: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    bbox_page_idx: int = 0


@dataclass
class ExtractedData:
    """Complete structured extraction result for a document."""
    # Vendor info
    vendor_name: str = ""
    vendor_address: str = ""
    vendor_tax_id: str = ""

    # Invoice metadata
    invoice_number: str = ""
    invoice_date: date | None = None
    due_date: date | None = None

    # Line items
    line_items: list[ExtractedLineItem] = field(default_factory=list)

    # Financial summary
    subtotal: Decimal | None = None
    tax_amount: Decimal | None = None
    shipping_amount: Decimal | None = None
    grand_total: Decimal | None = None
    currency: str = "USD"

    # Extraction confidence
    avg_confidence: float = 0.0
    field_count: int = 0  # How many fields were successfully extracted


# --- Regex patterns for field extraction ---
_DATE_PATTERNS = [
    # DD/MM/YYYY or DD-MM-YYYY
    re.compile(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})"),
    # YYYY-MM-DD (ISO)
    re.compile(r"(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})"),
    # DD Mon YYYY
    re.compile(r"(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+(\d{4})", re.IGNORECASE),
]

_INVOICE_NO_PATTERNS = [
    re.compile(r"(?:invoice|inv|receipt|rcpt|no|number|#)\s*[:\-]?\s*([A-Z0-9\-/]+)", re.IGNORECASE),
    re.compile(r"([A-Z]{2,}\-?\d{4,})", re.IGNORECASE),
]

_AMOUNT_PATTERN = re.compile(r"[\$RM]?\s*(\d{1,3}(?:[,\s]\d{3})*\.\d{2})")

_TAX_ID_PATTERNS = [
    re.compile(r"(?:roc|reg|gst|tax)\s*(?:no|id|#)?\s*[:\-]?\s*([A-Z0-9\-]+)", re.IGNORECASE),
    re.compile(r"(\d{2,3}[\-]\d{6,8}[\-]?[A-Z]?)", re.IGNORECASE),
]


def _parse_decimal(text: str) -> Decimal | None:
    """Parse a string into a Decimal, handling commas and currency symbols."""
    # Remove currency symbols and whitespace
    cleaned = re.sub(r"[^\d.,\-]", "", text.strip())
    cleaned = cleaned.replace(",", "")
    try:
        return Decimal(cleaned)
    except (InvalidOperation, ValueError):
        return None


def _parse_date(text: str) -> date | None:
    """Try to parse a date from text using multiple formats."""
    for pattern in _DATE_PATTERNS:
        match = pattern.search(text)
        if match:
            groups = match.groups()
            try:
                if len(groups) == 3:
                    if groups[0].isdigit() and len(groups[0]) == 4:
                        # YYYY-MM-DD
                        return date(int(groups[0]), int(groups[1]), int(groups[2]))
                    elif groups[1].isdigit():
                        # DD/MM/YYYY
                        d, m, y = int(groups[0]), int(groups[1]), int(groups[2])
                        if m > 12:  # Swap if month > 12 (MM/DD/YYYY format)
                            d, m = m, d
                        return date(y, m, d)
                    else:
                        # DD Mon YYYY
                        months = {
                            "jan": 1, "feb": 2, "mar": 3, "apr": 4,
                            "may": 5, "jun": 6, "jul": 7, "aug": 8,
                            "sep": 9, "oct": 10, "nov": 11, "dec": 12,
                        }
                        m = months.get(groups[1][:3].lower(), 0)
                        if m:
                            return date(int(groups[2]), m, int(groups[0]))
            except (ValueError, TypeError):
                continue
    return None


def _extract_vendor_info(layout: DocumentLayout) -> tuple[str, str, str]:
    """Extract vendor name, address, and tax ID from header/meta zones."""
    vendor_name = ""
    vendor_address = ""
    vendor_tax_id = ""

    header_zone = layout.get_zone(ZoneType.HEADER)
    if header_zone and header_zone.blocks:
        # First non-empty header line is usually the vendor name
        for block in header_zone.blocks:
            text = block.text.strip()
            if text and len(text) > 2:
                # Skip "copy" markers
                if "copy" in text.lower() or "***" in text:
                    continue
                if not vendor_name:
                    vendor_name = text
                else:
                    vendor_address += text + ", "

    vendor_address = vendor_address.rstrip(", ")

    # Look for tax ID in header and meta zones
    for zone_type in [ZoneType.HEADER, ZoneType.META]:
        zone = layout.get_zone(zone_type)
        if zone:
            for block in zone.blocks:
                for pattern in _TAX_ID_PATTERNS:
                    match = pattern.search(block.text)
                    if match:
                        vendor_tax_id = match.group(1)
                        break

    return vendor_name, vendor_address, vendor_tax_id


def _extract_invoice_meta(layout: DocumentLayout) -> tuple[str, date | None]:
    """Extract invoice number and date from meta zone."""
    invoice_number = ""
    invoice_date = None

    # Search META and HEADER zones
    for zone_type in [ZoneType.META, ZoneType.HEADER, ZoneType.TOTALS]:
        zone = layout.get_zone(zone_type)
        if not zone:
            continue

        for block in zone.blocks:
            text = block.text

            # Invoice number
            if not invoice_number:
                for pattern in _INVOICE_NO_PATTERNS:
                    match = pattern.search(text)
                    if match:
                        invoice_number = match.group(1).strip()
                        break

            # Date
            if not invoice_date:
                invoice_date = _parse_date(text)

    return invoice_number, invoice_date


def _extract_line_items(layout: DocumentLayout) -> list[ExtractedLineItem]:
    """Extract line items from the LINE_ITEMS zone.

    Uses heuristics to detect quantity × price patterns in text blocks.
    """
    items = []
    zone = layout.get_zone(ZoneType.LINE_ITEMS)
    if not zone:
        return items

    line_num = 0
    for block in zone.blocks:
        text = block.text.strip()
        if not text or len(text) < 3:
            continue

        # Try to parse as: QTY DESCRIPTION UNIT_PRICE TOTAL_PRICE
        # Common patterns:
        # "1 193.00 193.00 SR" or "2 x Widget 10.00 20.00"
        amounts = _AMOUNT_PATTERN.findall(text)

        if amounts:
            line_num += 1
            item = ExtractedLineItem(
                line_number=line_num,
                confidence=block.avg_confidence,
            )

            # Extract bbox from the block's first region
            if block.regions:
                item.bbox = block.regions[0].bbox
                item.bbox_page_idx = block.regions[0].page_idx

            # Parse amounts — last amount is usually total, second-to-last is unit price
            parsed_amounts = [_parse_decimal(a) for a in amounts]
            parsed_amounts = [a for a in parsed_amounts if a is not None]

            if len(parsed_amounts) >= 2:
                item.unit_price = parsed_amounts[-2]
                item.total_price = parsed_amounts[-1]
            elif len(parsed_amounts) == 1:
                item.total_price = parsed_amounts[0]
                item.unit_price = parsed_amounts[0]

            # Try to extract quantity from beginning of text
            qty_match = re.match(r"^\s*(\d+)\s+", text)
            if qty_match:
                item.quantity = Decimal(qty_match.group(1))

            # Description is everything that's not a number/price
            desc = re.sub(r"[\d,\.\$RM]+", "", text).strip()
            desc = re.sub(r"\s+", " ", desc).strip(" -x×")
            if desc:
                item.description = desc
            else:
                item.description = f"Item {line_num}"

            items.append(item)

    return items


def _extract_totals(layout: DocumentLayout) -> tuple[Decimal | None, Decimal | None, Decimal | None, Decimal | None]:
    """Extract subtotal, tax, shipping, and grand total from TOTALS zone."""
    subtotal = None
    tax_amount = None
    shipping = None
    grand_total = None

    zone = layout.get_zone(ZoneType.TOTALS)
    if not zone:
        return subtotal, tax_amount, shipping, grand_total

    for block in zone.blocks:
        text_lower = block.text.lower()
        amounts = _AMOUNT_PATTERN.findall(block.text)

        if not amounts:
            continue

        last_amount = _parse_decimal(amounts[-1])
        if last_amount is None:
            continue

        if any(kw in text_lower for kw in ["grand total", "total inclusive", "total amount", "amount due"]):
            grand_total = last_amount
        elif any(kw in text_lower for kw in ["sub total", "subtotal", "sub-total", "total exclude"]):
            subtotal = last_amount
        elif any(kw in text_lower for kw in ["tax", "gst", "vat", "sst"]):
            tax_amount = last_amount
        elif any(kw in text_lower for kw in ["shipping", "delivery", "freight"]):
            shipping = last_amount
        elif "total" in text_lower and grand_total is None:
            grand_total = last_amount

    return subtotal, tax_amount, shipping, grand_total


def extract_structured_data(layout: DocumentLayout) -> ExtractedData:
    """Main extraction pipeline — converts layout into structured invoice data.

    Returns an ExtractedData with all fields populated from the layout zones.
    """
    data = ExtractedData()
    field_count = 0

    # 1. Vendor info
    data.vendor_name, data.vendor_address, data.vendor_tax_id = _extract_vendor_info(layout)
    if data.vendor_name:
        field_count += 1
    if data.vendor_tax_id:
        field_count += 1

    # 2. Invoice metadata
    data.invoice_number, data.invoice_date = _extract_invoice_meta(layout)
    if data.invoice_number:
        field_count += 1
    if data.invoice_date:
        field_count += 1

    # 3. Line items
    data.line_items = _extract_line_items(layout)
    if data.line_items:
        field_count += len(data.line_items)

    # 4. Financial totals
    data.subtotal, data.tax_amount, data.shipping_amount, data.grand_total = _extract_totals(layout)
    if data.subtotal:
        field_count += 1
    if data.tax_amount is not None:
        field_count += 1
    if data.grand_total:
        field_count += 1

    # 5. Confidence
    all_confs = [b.avg_confidence for b in layout.all_blocks if b.avg_confidence > 0]
    data.avg_confidence = sum(all_confs) / len(all_confs) if all_confs else 0.0
    data.field_count = field_count

    logger.info(
        f"Extraction complete: vendor='{data.vendor_name}', "
        f"invoice='{data.invoice_number}', date={data.invoice_date}, "
        f"items={len(data.line_items)}, grand_total={data.grand_total}, "
        f"fields={field_count}"
    )

    return data
