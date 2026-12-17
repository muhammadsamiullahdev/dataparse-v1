"""
DataParse — SOTA Deep Learning OCR Engine (Stage 1 Perception)

Executes deep-learning text detection (DBNet), angle classification, and
character recognition (SVTR) via RapidOCR ONNX runtime.

Outputs:
1. Spatial tokens normalized to the 1000x1000 document grid.
2. Clustered reading-order text lines with physical coordinates.
3. Clean, formatted text ready for Stage 2 (LLM Cognition / Structuring).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Check RapidOCR availability
try:
    from rapidocr_onnxruntime import RapidOCR

    _RAPIDOCR_AVAILABLE = True
except ImportError:
    _RAPIDOCR_AVAILABLE = False
    logger.warning("rapidocr_onnxruntime is not installed. Will fallback to Tesseract.")


@dataclass
class SpatialToken:
    """A detected text token with normalized 1000-grid bounding box."""

    text: str
    confidence: float
    polygon: list[list[float]]  # Raw pixel polygon [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    bbox: list[int]  # [0, x0, y0, x1, y1] on 1000x1000 grid
    x0: int
    y0: int
    x1: int
    y1: int
    line_number: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "bbox": self.bbox,
            "line_number": self.line_number,
        }


@dataclass
class OCRLine:
    """A clustered line of text tokens in visual reading order."""

    line_number: int
    tokens: list[SpatialToken] = field(default_factory=list)
    text: str = ""
    bbox: list[int] = field(default_factory=lambda: [0, 0, 0, 0, 0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_number": self.line_number,
            "text": self.text,
            "bbox": self.bbox,
            "tokens": [t.to_dict() for t in self.tokens],
        }


@dataclass
class DeepOCRResult:
    """Structured result of Stage 1 Deep Learning OCR pass."""

    image_path: str
    image_width: int
    image_height: int
    tokens: list[SpatialToken]
    lines: list[OCRLine]
    raw_text: str
    formatted_prompt_text: str
    latency_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "token_count": len(self.tokens),
            "line_count": len(self.lines),
            "raw_text": self.raw_text,
            "latency_ms": self.latency_ms,
            "lines": [l.to_dict() for l in self.lines],
        }


class DeepOCREngine:
    """
    Singleton Stage 1 Deep Learning OCR Engine powered by RapidOCR (DBNet + SVTR).
    """

    def __init__(self) -> None:
        self._engine: Optional[Any] = None
        self._lock = threading.Lock()
        self._initialized = False

    def is_available(self) -> bool:
        return _RAPIDOCR_AVAILABLE

    def _get_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is None and _RAPIDOCR_AVAILABLE:
                logger.info("Initializing RapidOCR ONNX inference engine …")
                self._engine = RapidOCR()
                self._initialized = True
                logger.info("✓ RapidOCR engine ready.")
        return self._engine

    def extract(self, image_input: Path | str | Image.Image) -> DeepOCRResult:
        """
        Run Deep Learning OCR on a receipt/invoice image.
        Returns normalized tokens and clustered lines in reading order.
        """
        t0 = time.perf_counter()

        # Handle PIL Image vs Path
        if isinstance(image_input, (str, Path)):
            p = Path(image_input)
            if not p.exists():
                raise FileNotFoundError(f"Image file not found: {p}")
            img_path_str = str(p)
            with Image.open(p) as img:
                img_w, img_h = img.size
                img_np = np.array(img.convert("RGB"))
        elif isinstance(image_input, Image.Image):
            img_path_str = "<memory_image>"
            img_w, img_h = image_input.size
            img_np = np.array(image_input.convert("RGB"))
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        raw_detections: list[tuple[list[list[float]], str, float]] = []

        # 1. Primary Engine: RapidOCR (DBNet + SVTR)
        engine = self._get_engine()
        if engine is not None:
            try:
                results, _ = engine(img_np)
                if results:
                    for box, text, score in results:
                        if text and text.strip():
                            raw_detections.append((box, text.strip(), float(score)))
            except Exception as e:
                logger.warning("RapidOCR extraction failed: %s (falling back to Tesseract)", e)

        # 2. Secondary Safety Fallback: Tesseract OCR
        if not raw_detections:
            logger.info("Running secondary Tesseract fallback for %s", img_path_str)
            raw_detections = self._tesseract_fallback(img_np, img_w, img_h)

        # 3. Normalize into SpatialTokens on 1000x1000 Grid
        tokens = self._create_spatial_tokens(raw_detections, img_w, img_h)

        # 4. Cluster into Reading-Order Lines
        lines = self._cluster_lines(tokens)

        # 5. Format Outputs for Stage 2 (LLM)
        raw_text = "\n".join(l.text for l in lines)
        formatted_prompt_text = "\n".join(
            f"L{l.line_number:02d}: {l.text}" for l in lines
        )

        latency_ms = int((time.perf_counter() - t0) * 1000)

        return DeepOCRResult(
            image_path=img_path_str,
            image_width=img_w,
            image_height=img_h,
            tokens=tokens,
            lines=lines,
            raw_text=raw_text,
            formatted_prompt_text=formatted_prompt_text,
            latency_ms=latency_ms,
        )

    # ── Internal Helpers ───────────────────────────────────────────────────────

    def _create_spatial_tokens(
        self,
        detections: list[tuple[list[list[float]], str, float]],
        w: int,
        h: int,
    ) -> list[SpatialToken]:
        tokens: list[SpatialToken] = []
        for poly, text, conf in detections:
            xs = [pt[0] for pt in poly]
            ys = [pt[1] for pt in poly]

            x0 = max(0, min(1000, round((min(xs) / w) * 1000)))
            y0 = max(0, min(1000, round((min(ys) / h) * 1000)))
            x1 = max(0, min(1000, round((max(xs) / w) * 1000)))
            y1 = max(0, min(1000, round((max(ys) / h) * 1000)))

            tokens.append(
                SpatialToken(
                    text=text,
                    confidence=conf,
                    polygon=poly,
                    bbox=[0, x0, y0, x1, y1],
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                )
            )
        return tokens

    def _cluster_lines(self, tokens: list[SpatialToken]) -> list[OCRLine]:
        """
        Group horizontal tokens into distinct lines based on vertical overlap.
        Sorts lines top-to-bottom and tokens within each line left-to-right.
        """
        if not tokens:
            return []

        # Initial sort top-to-bottom, left-to-right
        sorted_tokens = sorted(tokens, key=lambda t: (t.y0, t.x0))

        line_buckets: list[list[SpatialToken]] = []

        for tok in sorted_tokens:
            matched_bucket = None
            for bucket in line_buckets:
                b_min_y = min(t.y0 for t in bucket)
                b_max_y = max(t.y1 for t in bucket)

                # Compute 1D vertical overlap between token and bucket
                overlap_y = max(0, min(tok.y1, b_max_y) - max(tok.y0, b_min_y))
                min_h = min(tok.y1 - tok.y0, b_max_y - b_min_y)

                # If overlap exceeds 45% of the shorter text height, group into same line
                if min_h > 0 and (overlap_y / min_h) >= 0.45:
                    matched_bucket = bucket
                    break

            if matched_bucket is not None:
                matched_bucket.append(tok)
            else:
                line_buckets.append([tok])

        # Sort each bucket left-to-right
        for bucket in line_buckets:
            bucket.sort(key=lambda t: t.x0)

        # Sort buckets top-to-bottom by average y0
        line_buckets.sort(key=lambda b: sum(t.y0 for t in b) / len(b))

        # Build OCRLine objects
        ocr_lines: list[OCRLine] = []
        for idx, bucket in enumerate(line_buckets, 1):
            for t in bucket:
                t.line_number = idx

            line_text = " ".join(t.text for t in bucket)
            line_bbox = [
                0,
                min(t.x0 for t in bucket),
                min(t.y0 for t in bucket),
                max(t.x1 for t in bucket),
                max(t.y1 for t in bucket),
            ]
            ocr_lines.append(
                OCRLine(
                    line_number=idx,
                    tokens=bucket,
                    text=line_text,
                    bbox=line_bbox,
                )
            )

        return ocr_lines

    def extract_financials_from_tokens(
        self, tokens: list[SpatialToken]
    ) -> dict[str, Optional[float]]:
        """
        Extract subtotal, tax amount, and grand total directly from OCR tokens.
        Provides ground-truth calibration against LLM single-total bias.
        """
        import re

        if not tokens:
            return {"subtotal": None, "tax_amount": None, "grand_total": None}

        price_pattern = re.compile(r"^[£$€]?\s*(\d{1,4}[.,]\d{2})(?:\s*[A-Za-z*#]+)?$")
        inline_price = re.compile(r"[£$€]?\s*(\d{1,4}[.,]\d{2})")

        subtotal: Optional[float] = None
        tax_amount: Optional[float] = None
        grand_total: Optional[float] = None

        tokens_sorted = sorted(tokens, key=lambda t: (t.y0, t.x0))

        for t in tokens_sorted:
            txt = t.text.upper().strip()

            # 1. Subtotal
            if any(k in txt for k in ["SUBTOTAL", "SUB TOTAL", "SUB-TOTAL"]):
                m = inline_price.search(t.text)
                if m and not txt.startswith(m.group(1)):
                    try:
                        subtotal = float(m.group(1).replace(",", "."))
                    except Exception:
                        pass
                else:
                    for o in tokens_sorted:
                        if o.x0 > t.x0 and abs(((o.y0 + o.y1) / 2) - ((t.y0 + t.y1) / 2)) <= 18:
                            om = price_pattern.match(o.text.strip()) or inline_price.search(o.text)
                            if om:
                                try:
                                    subtotal = float(om.group(1).replace(",", "."))
                                    break
                                except Exception:
                                    pass

            # 2. Tax / VAT / GST
            elif re.search(r"\bTAX\b|\bTAX\d\b|\bVAT\b|\bGST\b", txt):
                for o in tokens_sorted:
                    if o.x0 > t.x0 and abs(((o.y0 + o.y1) / 2) - ((t.y0 + t.y1) / 2)) <= 18:
                        if "%" not in o.text:
                            om = price_pattern.match(o.text.strip()) or inline_price.search(o.text)
                            if om:
                                try:
                                    tax_amount = float(om.group(1).replace(",", "."))
                                except Exception:
                                    pass

            # 3. Grand Total / Total
            elif any(k in txt for k in ["TOTAL", "GRAND TOTAL", "AMOUNT DUE", "BALANCE DUE", "VISA.TEND"]):
                if not any(k in txt for k in ["SUBTOTAL", "SUB TOTAL", "TAX", "ITEMS", "TOTAL PURCHASE"]):
                    for o in tokens_sorted:
                        if o.x0 > t.x0 and abs(((o.y0 + o.y1) / 2) - ((t.y0 + t.y1) / 2)) <= 18:
                            om = price_pattern.match(o.text.strip()) or inline_price.search(o.text)
                            if om:
                                try:
                                    grand_total = float(om.group(1).replace(",", "."))
                                    break
                                except Exception:
                                    pass

        return {
            "subtotal": subtotal,
            "tax_amount": tax_amount,
            "grand_total": grand_total,
        }

    def extract_line_items_from_tokens(
        self, tokens: list[SpatialToken], target_total: Optional[float] = None
    ) -> list[dict[str, Any]]:
        """
        Deterministically reconstruct tabular line items from RapidOCR spatial tokens.
        Identifies the body zone, detects right-aligned item totals, compensates for
        perspective tilt, and parses quantities, unit prices, and descriptions.
        """
        import re

        if not tokens:
            return []

        # Match prices with or without currency signs and trailing tax/department flags (e.g., 4.98 X, £0.89)
        price_regex = re.compile(r"^[£$€]?\s*(\d{1,4}[.,]\d{2})(?:\s*[A-Za-z*#]+)?$")
        qty_regex = re.compile(r"^(\d+)\s*[@xX]\s*([£$€]?\s*\d*[.,]?\d+)?$")
        upc_regex = re.compile(r"\b\d{10,14}[A-Za-z]?\b")

        # 1. Identify body boundaries (after header, before total/subtotal)
        header_y = 0
        total_y = None

        for t in tokens:
            txt = t.text.upper()
            if any(k in txt for k in ["TEL", "STORE", "ADDRESS", "PH:", "PHONE", "ITEMS SOLD", "#ITEMS", "FAIRLAWN", "WMARKET"]) and t.y1 < 320:
                header_y = max(header_y, t.y1)
            if any(k in txt for k in ["SUBTOTAL", "SUB TOTAL", "TOTAL", "MASTERCARD", "VISA", "BALANCE DUE", "AMOUNT DUE", "TAX1", "TAX"]) and t.y0 > 240:
                if total_y is None or t.y0 < total_y:
                    total_y = t.y0

        body = [t for t in tokens if t.y0 >= header_y and t.y1 <= (total_y or 1000)]

        # 2. Find right-column prices
        cand_prices = []
        for t in body:
            m = price_regex.match(t.text.strip())
            if m and t.x0 > 450:
                try:
                    val = float(m.group(1).replace(",", "."))
                    cand_prices.append((t, val))
                except ValueError:
                    pass

        if not cand_prices:
            return []

        # Rightmost column grouping
        max_x0 = max(p[0].x0 for p in cand_prices)
        prices = [p for p in cand_prices if abs(p[0].x0 - max_x0) <= 70]
        prices.sort(key=lambda p: (p[0].y0 + p[0].y1) / 2)

        # 3. Left description tokens
        left_tokens = [t for t in body if t.x1 < max_x0 - 20]
        left_tokens.sort(key=lambda t: (t.y0 + t.y1) / 2)

        # Dynamic perspective tilt compensation
        first_desc_cy = (left_tokens[0].y0 + left_tokens[0].y1) / 2 if left_tokens else 0
        first_price_cy = (prices[0][0].y0 + prices[0][0].y1) / 2 if prices else 0
        tilt = first_price_cy - first_desc_cy

        buckets: list[list[SpatialToken]] = [[] for _ in prices]
        for t in left_tokens:
            comp_cy = (t.y0 + t.y1) / 2 + tilt
            best_idx = min(
                range(len(prices)),
                key=lambda i: abs(comp_cy - (prices[i][0].y0 + prices[i][0].y1) / 2),
            )
            buckets[best_idx].append(t)

        items: list[dict[str, Any]] = []
        for idx, (p_tok, p_val) in enumerate(prices, 1):
            b = buckets[idx - 1]
            b.sort(key=lambda t: (t.y0, t.x0))

            qty = 1.0
            unit_price = p_val
            desc_parts: list[str] = []

            for t in b:
                raw_t = t.text.strip()
                # Explicit multiplier pattern (e.g. 2 @ 0.95 or 2 x 4.98)
                qm = qty_regex.match(raw_t)
                if qm:
                    try:
                        qty = float(qm.group(1))
                        if qm.group(2):
                            unit_price = float(re.sub(r"[^0-9.]", "", qm.group(2).replace(",", ".")))
                    except Exception:
                        pass
                    continue

                # Strip UPC barcode numbers
                cleaned_t = upc_regex.sub("", raw_t).strip()
                # Handle fused barcode in single token like OS IM0RG6031200021270F
                if re.search(r"\d{10,14}", cleaned_t):
                    cleaned_t = re.sub(r"\d{10,14}[A-Za-z]?", "", cleaned_t).strip()

                # Ignore lone tax/department flags
                if cleaned_t in ["F", "X", "N", "T", "A", "B", "C", "*"]:
                    continue

                # Check for unit price on secondary line
                try:
                    num = float(re.sub(r"[^0-9.]", "", cleaned_t.replace(",", ".")))
                    if qty > 1 and abs(num * qty - p_val) < 0.05:
                        unit_price = num
                        continue
                except Exception:
                    pass

                # Fix OCR digit 0 inside uppercase words (e.g. IM0RG -> IMORG, T0TAL -> TOTAL)
                cleaned_t = re.sub(r"([A-Za-z])0([A-Za-z])", r"\g<1>O\g<2>", cleaned_t)

                if len(cleaned_t) > 1 or cleaned_t.isalnum():
                    desc_parts.append(cleaned_t)

            desc = " ".join(desc_parts).strip()
            desc = re.sub(r"[*#C]+$", "", desc).strip()
            desc = re.sub(r"\s+", " ", desc).strip()
            if not desc:
                desc = f"Item {idx}"

            # If quantity > 1 but unit price was not set
            if qty > 1 and unit_price == p_val:
                unit_price = round(p_val / qty, 2)

            # Calculate tight enclosing bounding box
            all_tokens = b + [p_tok]
            line_bbox = [
                0,
                min(t.x0 for t in all_tokens),
                min(t.y0 for t in all_tokens),
                max(t.x1 for t in all_tokens),
                max(t.y1 for t in all_tokens),
            ]

            items.append({
                "line_number": idx,
                "description": desc,
                "quantity": qty,
                "unit_price": unit_price,
                "total_price": p_val,
                "confidence": 0.95,
                "bounding_box": line_bbox,
            })

        return items

    def _tesseract_fallback(
        self, img_np: np.ndarray, w: int, h: int
    ) -> list[tuple[list[list[float]], str, float]]:
        """Fallback to Tesseract image_to_data if RapidOCR is unavailable."""
        try:
            import pytesseract

            pil_img = Image.fromarray(img_np)
            data = pytesseract.image_to_data(pil_img, output_type=pytesseract.Output.DICT)
            detections = []
            n_boxes = len(data.get("text", []))
            for i in range(n_boxes):
                text = str(data["text"][i]).strip()
                conf_str = str(data["conf"][i])
                try:
                    conf = max(0.0, min(1.0, float(conf_str) / 100.0))
                except (ValueError, TypeError):
                    conf = 0.5

                if not text or conf < 0.2:
                    continue

                left = float(data["left"][i])
                top = float(data["top"][i])
                width = float(data["width"][i])
                height = float(data["height"][i])

                poly = [
                    [left, top],
                    [left + width, top],
                    [left + width, top + height],
                    [left, top + height],
                ]
                detections.append((poly, text, conf))
            return detections
        except Exception as e:
            logger.warning("Tesseract fallback failed: %s", e)
            return []


# Global Singleton Instance
deep_ocr = DeepOCREngine()

