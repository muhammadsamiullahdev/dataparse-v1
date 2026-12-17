"""
DataParse — Dataset Formatter for Granite-Docling Fine-Tuning

Converts CORD v2 and SROIE annotations into a unified format
suitable for SFTTrainer fine-tuning of Granite-Docling-258M.

The output format is conversational (user prompt + assistant response)
where the assistant response is our DataParse JSON extraction schema.

Output schema for each sample:
{
    "image_path": "path/to/image.png",
    "conversations": [
        {"role": "user", "content": "<instruction prompt>"},
        {"role": "assistant", "content": "<DataParse JSON extraction>"}
    ]
}
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ============================================================
# DataParse Extraction Schema (target output)
# ============================================================

EXTRACTION_PROMPT = (
    "Extract all structured data from this receipt/invoice image. "
    "Return a JSON object with: vendor info, date, line items "
    "(description, quantity, unit_price, total_price), subtotal, "
    "tax, and grand total. Use exact numbers from the document."
)


@dataclass
class LineItem:
    """A single line item from a receipt."""
    line_number: int
    description: str
    quantity: float
    unit_price: float
    total_price: float
    confidence: float = 1.0

    def to_dict(self) -> dict:
        return {
            "line_number": self.line_number,
            "description": self.description,
            "quantity": self.quantity,
            "unit_price": self.unit_price,
            "total_price": self.total_price,
            "confidence": self.confidence,
        }


@dataclass
class ReceiptExtraction:
    """Full extraction result from a receipt/invoice."""
    vendor_name: str = ""
    date: str = ""
    address: str = ""
    currency: str = ""
    line_items: list[LineItem] = field(default_factory=list)
    subtotal: float = 0.0
    tax_amount: float = 0.0
    service_charge: float = 0.0
    grand_total: float = 0.0

    def to_dict(self) -> dict:
        return {
            "vendor": {
                "name": self.vendor_name,
            },
            "invoice_details": {
                "date": self.date,
                "address": self.address,
                "currency": self.currency or "USD",
            },
            "line_items": [item.to_dict() for item in self.line_items],
            "financial_summary": {
                "subtotal": self.subtotal,
                "tax_amount": self.tax_amount,
                "service_charge": self.service_charge,
                "grand_total": self.grand_total,
            },
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


# ============================================================
# Parsing Utilities
# ============================================================


def parse_number(value: str | int | float | None) -> float:
    """Parse a number from various string formats.

    Handles Indonesian format (dots as thousands separators),
    comma decimal separators, and currency prefixes.
    """
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)

    s = str(value).strip()
    if not s:
        return 0.0

    # Remove currency symbols and whitespace
    s = re.sub(r"[^\d.,\-]", "", s)

    if not s or s == "-":
        return 0.0

    # Determine format:
    # "1,234.56" → English (comma=thousands, dot=decimal)
    # "1.234,56" → European (dot=thousands, comma=decimal)
    # "1.234" or "1,234" → ambiguous, use context

    has_dot = "." in s
    has_comma = "," in s

    if has_dot and has_comma:
        # Both present — determine which is the decimal separator
        last_dot = s.rfind(".")
        last_comma = s.rfind(",")

        if last_dot > last_comma:
            # "1,234.56" → English format
            s = s.replace(",", "")
        else:
            # "1.234,56" → European format
            s = s.replace(".", "").replace(",", ".")
    elif has_comma:
        # Only commas — could be "1,234" (thousands) or "1,5" (decimal)
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) <= 2:
            # Likely decimal: "1,50"
            s = s.replace(",", ".")
        else:
            # Likely thousands: "1,234" or "1,234,567"
            s = s.replace(",", "")
    elif has_dot:
        # Only dots — could be "1.234" (thousands) or "1.50" (decimal)
        parts = s.split(".")
        if len(parts) > 2:
            # Multiple dots: definitely thousands separators: "1.500.000"
            s = s.replace(".", "")
        elif len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) >= 1:
            # Likely Indonesian thousands: "125.000" → 125000
            s = s.replace(".", "")
        # else keep as-is: "1.50" → 1.50

    try:
        return float(s)
    except ValueError:
        return 0.0


# ============================================================
# CORD v2 Converter
# ============================================================


def convert_cord_annotation(annotation: dict) -> ReceiptExtraction:
    """Convert a CORD v2 gt_parse annotation to ReceiptExtraction.

    CORD format:
        gt_parse.menu[] → {nm, cnt, price, sub?}
        gt_parse.sub_total → {subtotal_price, service_price, tax_price}
        gt_parse.total → {total_price}
    """
    gt = annotation.get("gt_parse", annotation)
    extraction = ReceiptExtraction(currency="IDR")  # CORD uses Indonesian Rupiah

    # Parse menu items (line items)
    menu = gt.get("menu", [])
    if isinstance(menu, dict):
        # Sometimes a single item is not wrapped in a list
        menu = [menu]

    for idx, item in enumerate(menu):
        if not isinstance(item, dict):
            continue

        name = item.get("nm", "")
        quantity_str = item.get("cnt", "1")
        price_str = item.get("price", "0")

        quantity = parse_number(quantity_str)
        if quantity == 0:
            quantity = 1.0

        total_price = parse_number(price_str)
        unit_price = total_price / quantity if quantity > 0 else total_price

        # Handle sub-items (e.g., modifiers like "+Hot", "+M")
        sub = item.get("sub", [])
        if isinstance(sub, dict):
            sub_name = sub.get("nm", "")
            if sub_name:
                name = f"{name} ({sub_name})"
        elif isinstance(sub, list):
            sub_names = [s.get("nm", "") for s in sub if isinstance(s, dict)]
            if sub_names:
                name = f"{name} ({', '.join(filter(None, sub_names))})"

        if name:
            extraction.line_items.append(
                LineItem(
                    line_number=idx + 1,
                    description=name.strip(),
                    quantity=quantity,
                    unit_price=round(unit_price, 2),
                    total_price=round(total_price, 2),
                )
            )

    # Parse sub_total
    sub_total = gt.get("sub_total", {})
    if isinstance(sub_total, dict):
        extraction.subtotal = parse_number(sub_total.get("subtotal_price"))
        extraction.tax_amount = parse_number(sub_total.get("tax_price"))
        extraction.service_charge = parse_number(sub_total.get("service_price"))

    # Parse total
    total = gt.get("total", {})
    if isinstance(total, dict):
        extraction.grand_total = parse_number(total.get("total_price"))

    # If no subtotal but we have line items, compute it
    if extraction.subtotal == 0 and extraction.line_items:
        extraction.subtotal = sum(item.total_price for item in extraction.line_items)

    return extraction


# ============================================================
# SROIE Converter
# ============================================================


def convert_sroie_annotation(annotation: dict) -> ReceiptExtraction:
    """Convert an SROIE annotation to ReceiptExtraction.

    SROIE format:
        objects.text[] → word-level text
        objects.bbox[] → word-level bounding boxes
        objects.entities → {company, date, address, total}
    """
    objects = annotation.get("objects", annotation)
    extraction = ReceiptExtraction(currency="MYR")  # SROIE uses Malaysian Ringgit

    entities = objects.get("entities", {})
    if isinstance(entities, dict):
        extraction.vendor_name = entities.get("company", "")
        extraction.date = entities.get("date", "")
        extraction.address = entities.get("address", "")
        extraction.grand_total = parse_number(entities.get("total"))

    # SROIE doesn't have structured line items — set total as subtotal too
    if extraction.grand_total > 0 and extraction.subtotal == 0:
        extraction.subtotal = extraction.grand_total

    return extraction


# ============================================================
# Training Sample Formatter
# ============================================================


def format_training_sample(
    image_path: str | Path,
    extraction: ReceiptExtraction,
    prompt: str = EXTRACTION_PROMPT,
) -> dict:
    """Format a single training sample for SFTTrainer.

    Returns a dict with image_path and conversations list
    in the chat format expected by Granite-Docling.
    """
    return {
        "image_path": str(image_path),
        "conversations": [
            {
                "role": "user",
                "content": prompt,
            },
            {
                "role": "assistant",
                "content": extraction.to_json(indent=2),
            },
        ],
    }


def format_dataset(
    image_dir: Path,
    annotation_dir: Path,
    converter: callable,
    dataset_name: str = "unknown",
) -> list[dict]:
    """Convert all annotations in a directory to training samples.

    Args:
        image_dir: Path to directory containing images.
        annotation_dir: Path to directory containing JSON annotations.
        converter: Function to convert annotation dict → ReceiptExtraction.
        dataset_name: Name for logging.

    Returns:
        List of formatted training samples.
    """
    samples = []
    annotations = sorted(annotation_dir.glob("*.json"))

    for ann_path in annotations:
        # Find matching image
        stem = ann_path.stem
        image_path = image_dir / f"{stem}.png"
        if not image_path.exists():
            continue

        try:
            with open(ann_path) as f:
                annotation = json.load(f)

            extraction = converter(annotation)
            sample = format_training_sample(image_path, extraction)
            samples.append(sample)
        except Exception as e:
            print(f"  Warning: Failed to convert {ann_path.name}: {e}")

    return samples
