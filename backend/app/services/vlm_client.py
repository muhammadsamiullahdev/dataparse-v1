"""VLM (Vision-Language Model) client — Gemini API slow-path extraction.

Uses Google's Gemini 2.5 Pro to extract structured invoice/receipt data
from document images when the fast-path (OCR + heuristics) fails or
the document layout is unknown.

Requires GEMINI_API_KEY environment variable to be set.
"""

import base64
import json
import logging
import os
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path

logger = logging.getLogger(__name__)

# Gemini model to use
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


@dataclass
class VLMExtractionResult:
    """Result from VLM-based document extraction."""
    vendor_name: str = ""
    vendor_address: str = ""
    vendor_tax_id: str = ""
    invoice_number: str = ""
    invoice_date: str = ""
    currency: str = "USD"
    line_items: list[dict] = field(default_factory=list)
    subtotal: Decimal | None = None
    tax_amount: Decimal | None = None
    shipping_amount: Decimal | None = None
    grand_total: Decimal | None = None
    raw_response: str = ""
    success: bool = False
    error: str = ""


# The structured extraction prompt
EXTRACTION_PROMPT = """You are an expert financial document parser. Analyze this receipt/invoice image and extract ALL structured data.

Return a JSON object with EXACTLY this structure (use null for missing values):
{
  "vendor_name": "Company name",
  "vendor_address": "Full address",
  "vendor_tax_id": "Tax/ROC/GST registration number",
  "invoice_number": "Invoice or receipt number",
  "invoice_date": "YYYY-MM-DD format",
  "currency": "3-letter currency code (e.g., USD, MYR, SGD)",
  "line_items": [
    {
      "line_number": 1,
      "description": "Item description",
      "quantity": 1.0,
      "unit_price": 0.00,
      "total_price": 0.00
    }
  ],
  "subtotal": 0.00,
  "tax_amount": 0.00,
  "shipping_amount": null,
  "grand_total": 0.00
}

Rules:
- Extract EVERY line item visible on the document
- Use the exact numbers shown on the document
- For dates, convert to YYYY-MM-DD format
- For currency, detect from symbols ($, RM, S$, etc.)
- If a field is not visible, use null
- Return ONLY the JSON object, no markdown or explanation"""


def _get_client():
    """Get or create the Gemini client."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not set. Add it to your .env file: "
            "GEMINI_API_KEY=your-key-here"
        )

    from google import genai
    return genai.Client(api_key=api_key)


def _parse_decimal(value) -> Decimal | None:
    """Safely parse a value to Decimal."""
    if value is None:
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None


def _parse_response(response_text: str) -> dict:
    """Parse Gemini's response text into a dict, handling markdown fences."""
    text = response_text.strip()

    # Remove markdown code fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first line (```json) and last line (```)
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)

    return json.loads(text)


def extract_with_vlm(image_path: str) -> VLMExtractionResult:
    """Extract structured data from a document image using Gemini VLM.

    Args:
        image_path: Path to the document image file.

    Returns:
        VLMExtractionResult with extracted fields or error info.
    """
    result = VLMExtractionResult()
    path = Path(image_path)

    if not path.exists():
        result.error = f"Image not found: {image_path}"
        return result

    try:
        client = _get_client()
    except ValueError as e:
        result.error = str(e)
        logger.warning(f"VLM client not available: {e}")
        return result

    try:
        # Read and encode the image
        image_bytes = path.read_bytes()
        mime_type = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"

        # Call Gemini with image + extraction prompt
        logger.info(f"Sending image to Gemini ({GEMINI_MODEL})...")

        from google.genai import types

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                types.Content(
                    parts=[
                        types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                        types.Part.from_text(text=EXTRACTION_PROMPT),
                    ]
                )
            ],
        )

        response_text = response.text
        result.raw_response = response_text
        logger.info(f"Gemini response received ({len(response_text)} chars)")

        # Parse the JSON response
        data = _parse_response(response_text)

        # Map to result fields
        result.vendor_name = data.get("vendor_name", "") or ""
        result.vendor_address = data.get("vendor_address", "") or ""
        result.vendor_tax_id = data.get("vendor_tax_id", "") or ""
        result.invoice_number = data.get("invoice_number", "") or ""
        result.invoice_date = data.get("invoice_date", "") or ""
        result.currency = data.get("currency", "USD") or "USD"

        # Parse financial values
        result.subtotal = _parse_decimal(data.get("subtotal"))
        result.tax_amount = _parse_decimal(data.get("tax_amount"))
        result.shipping_amount = _parse_decimal(data.get("shipping_amount"))
        result.grand_total = _parse_decimal(data.get("grand_total"))

        # Parse line items
        for item_data in data.get("line_items", []):
            item = {
                "line_number": item_data.get("line_number", 0),
                "description": item_data.get("description", ""),
                "quantity": float(item_data.get("quantity", 1)),
                "unit_price": float(item_data.get("unit_price", 0)),
                "total_price": float(item_data.get("total_price", 0)),
            }
            result.line_items.append(item)

        result.success = True
        logger.info(
            f"VLM extraction complete: vendor='{result.vendor_name}', "
            f"items={len(result.line_items)}, total={result.grand_total}"
        )

    except json.JSONDecodeError as e:
        result.error = f"Failed to parse Gemini response as JSON: {e}"
        logger.error(result.error)
    except Exception as e:
        result.error = f"Gemini API error: {e}"
        logger.exception(result.error)

    return result
