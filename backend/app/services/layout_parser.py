"""Spatial layout parser — organizes OCR text regions into semantic zones.

Divides a receipt/invoice into spatial zones (header, body, footer) and
groups text lines that are spatially adjacent into logical blocks.
This spatial structure enables downstream extraction heuristics to
find vendor info, line items, and totals reliably.
"""

import logging
import re
from dataclasses import dataclass, field
from enum import Enum

from backend.app.services.ocr_engine import OCRResult, OCRTextRegion

logger = logging.getLogger(__name__)


class ZoneType(str, Enum):
    """Semantic zone categories on a receipt/invoice."""
    HEADER = "HEADER"       # Vendor name, address, phone, logo area
    META = "META"           # Invoice number, date, cashier, customer
    LINE_ITEMS = "LINE_ITEMS"  # Product/service table rows
    TOTALS = "TOTALS"       # Subtotal, tax, grand total, payment
    FOOTER = "FOOTER"       # Thank you messages, return policy, etc.


@dataclass
class TextBlock:
    """A group of spatially adjacent OCR regions forming a logical line."""
    regions: list[OCRTextRegion] = field(default_factory=list)
    text: str = ""
    y_center: float = 0.0
    x_start: float = 0.0
    zone: ZoneType | None = None

    @property
    def avg_confidence(self) -> float:
        if not self.regions:
            return 0.0
        return sum(r.confidence for r in self.regions) / len(self.regions)


@dataclass
class LayoutZone:
    """A semantic zone containing text blocks."""
    zone_type: ZoneType
    blocks: list[TextBlock] = field(default_factory=list)
    y_start: int = 0  # Normalized y coordinate (0-1000)
    y_end: int = 1000


@dataclass
class DocumentLayout:
    """Complete spatial layout of a parsed document."""
    zones: list[LayoutZone] = field(default_factory=list)
    all_blocks: list[TextBlock] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0

    def get_zone(self, zone_type: ZoneType) -> LayoutZone | None:
        for z in self.zones:
            if z.zone_type == zone_type:
                return z
        return None

    def get_zone_text(self, zone_type: ZoneType) -> str:
        zone = self.get_zone(zone_type)
        if not zone:
            return ""
        return "\n".join(b.text for b in zone.blocks)


# --- Keywords for zone classification ---
_META_KEYWORDS = {
    "invoice", "inv", "receipt", "date", "cashier", "bill to",
    "customer", "order", "sales", "roc no", "gst", "reg no",
    "tax invoice", "delivery", "payment",
}
_TOTALS_KEYWORDS = {
    "total", "subtotal", "sub-total", "sub total", "tax", "gst",
    "discount", "change", "cash", "visa", "mastercard", "amount due",
    "grand total", "net", "rounding", "balance", "paid", "payment",
    "inclusive", "exclude", "shipping",
}
_FOOTER_KEYWORDS = {
    "thank you", "thanks", "welcome", "refund", "exchange",
    "return policy", "warranty", "goods sold", "terms",
}
_QUANTITY_PATTERN = re.compile(
    r"^\s*\d+\s+.+\s+\d+[\.,]\d{2}", re.IGNORECASE
)
_PRICE_PATTERN = re.compile(r"\d+[\.,]\d{2}")


def _merge_regions_into_blocks(
    regions: list[OCRTextRegion],
    y_tolerance: int = 15,
) -> list[TextBlock]:
    """Merge OCR regions on the same horizontal line into text blocks.

    Regions within `y_tolerance` pixels of each other (by y-center)
    are grouped into a single block, sorted left-to-right.
    """
    if not regions:
        return []

    # Sort by y-center, then x-start
    sorted_regions = sorted(regions, key=lambda r: (r.bbox_raw[1], r.bbox_raw[0]))

    blocks: list[TextBlock] = []
    current_regions: list[OCRTextRegion] = [sorted_regions[0]]

    for region in sorted_regions[1:]:
        prev_y = (current_regions[-1].bbox_raw[1] + current_regions[-1].bbox_raw[3]) / 2
        curr_y = (region.bbox_raw[1] + region.bbox_raw[3]) / 2

        if abs(curr_y - prev_y) <= y_tolerance:
            current_regions.append(region)
        else:
            # Finalize current block
            current_regions.sort(key=lambda r: r.bbox_raw[0])
            text = " ".join(r.text for r in current_regions)
            y_center = sum((r.bbox_raw[1] + r.bbox_raw[3]) / 2 for r in current_regions) / len(current_regions)
            blocks.append(TextBlock(
                regions=current_regions,
                text=text,
                y_center=y_center,
                x_start=current_regions[0].bbox_raw[0],
            ))
            current_regions = [region]

    # Don't forget the last block
    if current_regions:
        current_regions.sort(key=lambda r: r.bbox_raw[0])
        text = " ".join(r.text for r in current_regions)
        y_center = sum((r.bbox_raw[1] + r.bbox_raw[3]) / 2 for r in current_regions) / len(current_regions)
        blocks.append(TextBlock(
            regions=current_regions,
            text=text,
            y_center=y_center,
            x_start=current_regions[0].bbox_raw[0],
        ))

    return blocks


def _classify_block(block: TextBlock) -> ZoneType:
    """Classify a text block into a semantic zone using keyword matching."""
    text_lower = block.text.lower().strip()

    # Check totals first (most specific)
    for kw in _TOTALS_KEYWORDS:
        if kw in text_lower:
            return ZoneType.TOTALS

    # Check footer
    for kw in _FOOTER_KEYWORDS:
        if kw in text_lower:
            return ZoneType.FOOTER

    # Check meta
    for kw in _META_KEYWORDS:
        if kw in text_lower:
            return ZoneType.META

    # Check if it looks like a line item (qty + description + price pattern)
    if _QUANTITY_PATTERN.match(text_lower):
        return ZoneType.LINE_ITEMS

    # If it has price-like numbers and is in the middle of the document
    if _PRICE_PATTERN.search(text_lower) and len(text_lower) > 10:
        return ZoneType.LINE_ITEMS

    return ZoneType.HEADER  # Default — will be refined by position


def parse_layout(ocr_result: OCRResult) -> DocumentLayout:
    """Parse OCR results into a spatial layout with semantic zones.

    Strategy:
    1. Merge spatially adjacent regions into text blocks (lines)
    2. Classify each block by keyword matching
    3. Use vertical position to refine zone assignments
    4. Group blocks into zones
    """
    blocks = _merge_regions_into_blocks(ocr_result.regions)

    if not blocks:
        return DocumentLayout(
            image_width=ocr_result.image_width,
            image_height=ocr_result.image_height,
        )

    # --- Step 1: Keyword-based classification ---
    for block in blocks:
        block.zone = _classify_block(block)

    # --- Step 2: Position-based refinement ---
    # Top 20% of document → likely HEADER if not already classified
    # Bottom 15% → likely FOOTER
    total_height = ocr_result.image_height or 1
    for block in blocks:
        y_ratio = block.y_center / total_height

        if y_ratio < 0.20 and block.zone == ZoneType.HEADER:
            block.zone = ZoneType.HEADER  # Confirm header
        elif y_ratio < 0.35 and block.zone == ZoneType.HEADER:
            block.zone = ZoneType.META  # Mid-top → likely meta info
        elif y_ratio > 0.85 and block.zone == ZoneType.HEADER:
            block.zone = ZoneType.FOOTER

    # --- Step 3: Contiguous zone propagation ---
    # If a block is between two LINE_ITEMS blocks, it's likely a line item too
    for i in range(1, len(blocks) - 1):
        if blocks[i].zone == ZoneType.HEADER:  # Unclassified
            prev_zone = blocks[i - 1].zone
            next_zone = blocks[i + 1].zone
            if prev_zone == ZoneType.LINE_ITEMS and next_zone == ZoneType.LINE_ITEMS:
                blocks[i].zone = ZoneType.LINE_ITEMS
            elif prev_zone == ZoneType.TOTALS or next_zone == ZoneType.TOTALS:
                blocks[i].zone = ZoneType.TOTALS

    # --- Step 4: Group into zones ---
    zone_map: dict[ZoneType, list[TextBlock]] = {}
    for block in blocks:
        zone_type = block.zone or ZoneType.HEADER
        if zone_type not in zone_map:
            zone_map[zone_type] = []
        zone_map[zone_type].append(block)

    zones = []
    for zone_type, zone_blocks in zone_map.items():
        y_values = [b.y_center for b in zone_blocks]
        zones.append(LayoutZone(
            zone_type=zone_type,
            blocks=zone_blocks,
            y_start=int(min(y_values)),
            y_end=int(max(y_values)),
        ))

    layout = DocumentLayout(
        zones=sorted(zones, key=lambda z: z.y_start),
        all_blocks=blocks,
        image_width=ocr_result.image_width,
        image_height=ocr_result.image_height,
    )

    logger.info(
        f"Layout parsed: {len(blocks)} blocks → "
        f"{', '.join(f'{z.zone_type.value}({len(z.blocks)})' for z in layout.zones)}"
    )

    return layout
