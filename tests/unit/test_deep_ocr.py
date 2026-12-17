"""
Unit tests for Stage 1 Deep Learning OCR Engine (RapidOCR DBNet + SVTR).

Validates token coordinate normalization, vertical line clustering, reading order,
and end-to-end extraction.
"""

import pytest
import numpy as np
from PIL import Image, ImageDraw

from src.ocr.deep_ocr import (
    DeepOCREngine,
    DeepOCRResult,
    OCRLine,
    SpatialToken,
    deep_ocr,
)


class TestDeepOCREngine:

    def test_engine_availability(self):
        engine = DeepOCREngine()
        # RapidOCR is installed in our virtual environment
        assert engine.is_available() is True

    def test_spatial_token_normalization(self):
        engine = DeepOCREngine()
        # Mock polygon on a 1000x2000 image
        mock_detections = [
            ([[100.0, 200.0], [500.0, 200.0], [500.0, 400.0], [100.0, 400.0]], "STORE NAME", 0.98),
            ([[100.0, 1600.0], [900.0, 1600.0], [900.0, 1800.0], [100.0, 1800.0]], "TOTAL 50.00", 0.95),
        ]
        tokens = engine._create_spatial_tokens(mock_detections, w=1000, h=2000)
        assert len(tokens) == 2

        tok1 = tokens[0]
        assert tok1.text == "STORE NAME"
        assert tok1.confidence == 0.98
        # x0 = 100/1000 * 1000 = 100, y0 = 200/2000 * 1000 = 100
        assert tok1.bbox == [0, 100, 100, 500, 200]
        assert tok1.x0 == 100
        assert tok1.y0 == 100

        tok2 = tokens[1]
        assert tok2.text == "TOTAL 50.00"
        # y0 = 1600/2000 * 1000 = 800, y1 = 1800/2000 * 1000 = 900
        assert tok2.bbox == [0, 100, 800, 900, 900]

    def test_reading_order_line_clustering(self):
        engine = DeepOCREngine()
        # Create deliberately unordered tokens:
        # Line 2 (right item, left item), Line 1 (header), Line 3 (footer)
        tokens = [
            SpatialToken("4.98", 0.9, [], [0, 700, 300, 850, 340], 700, 300, 850, 340),
            SpatialToken("COFFEE", 0.95, [], [0, 100, 305, 300, 345], 100, 305, 300, 345),
            SpatialToken("WALMART", 0.99, [], [0, 300, 50, 600, 90], 300, 50, 600, 90),
            SpatialToken("THANK YOU", 0.92, [], [0, 350, 900, 650, 930], 350, 900, 650, 930),
        ]

        lines = engine._cluster_lines(tokens)
        assert len(lines) == 3

        # Line 1: Header (WALMART)
        assert lines[0].line_number == 1
        assert lines[0].text == "WALMART"

        # Line 2: Line Item (COFFEE 4.98) sorted left to right
        assert lines[1].line_number == 2
        assert lines[1].text == "COFFEE 4.98"
        assert lines[1].tokens[0].text == "COFFEE"
        assert lines[1].tokens[1].text == "4.98"

        # Line 3: Footer (THANK YOU)
        assert lines[2].line_number == 3
        assert lines[2].text == "THANK YOU"

    def test_extract_from_synthetic_image(self):
        # Create a small high-contrast synthetic image with text
        img = Image.new("RGB", (600, 300), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((50, 40), "SUPERMARKET", fill=(0, 0, 0))
        draw.text((50, 120), "ITEM 1    10.00", fill=(0, 0, 0))
        draw.text((50, 200), "TOTAL     10.00", fill=(0, 0, 0))

        result = deep_ocr.extract(img)
        assert isinstance(result, DeepOCRResult)
        assert result.image_width == 600
        assert result.image_height == 300
        assert len(result.tokens) >= 2
        assert len(result.lines) >= 2
        assert "SUPERMARKET" in result.raw_text
        assert "L01:" in result.formatted_prompt_text
        assert result.latency_ms > 0

    def test_extract_line_items_from_tokens(self):
        engine = DeepOCREngine()
        tokens = [
            SpatialToken("STORE NAME", 0.99, [], [0, 100, 50, 400, 80], 100, 50, 400, 80),
            SpatialToken("TEL 123456", 0.95, [], [0, 100, 90, 300, 110], 100, 90, 300, 110),
            SpatialToken("COFFEE BEANS", 0.98, [], [0, 100, 200, 350, 225], 100, 200, 350, 225),
            SpatialToken("8.50", 0.95, [], [0, 700, 205, 800, 225], 700, 205, 800, 225),
            SpatialToken("PASTRY", 0.98, [], [0, 100, 240, 250, 265], 100, 240, 250, 265),
            SpatialToken("3.50", 0.95, [], [0, 700, 245, 800, 265], 700, 245, 800, 265),
            SpatialToken("TOTAL", 0.99, [], [0, 100, 350, 250, 380], 100, 350, 250, 380),
            SpatialToken("12.00", 0.99, [], [0, 700, 350, 810, 380], 700, 350, 810, 380),
        ]
        items = engine.extract_line_items_from_tokens(tokens, target_total=12.0)
        assert len(items) == 2
        assert items[0]["description"] == "COFFEE BEANS"
        assert items[0]["total_price"] == 8.50
        assert items[1]["description"] == "PASTRY"
        assert items[1]["total_price"] == 3.50
        assert sum(i["total_price"] for i in items) == 12.00

    def test_extract_line_items_with_tax_flags_and_upc(self):
        engine = DeepOCREngine()
        tokens = [
            SpatialToken("WALMART", 0.99, [], [0, 350, 100, 550, 130], 350, 100, 550, 130),
            SpatialToken("#ITEMS SOLD 2", 0.95, [], [0, 350, 240, 550, 265], 350, 240, 550, 265),
            SpatialToken("OS IM0RG6031200021270F", 0.96, [], [0, 230, 350, 560, 375], 230, 350, 560, 375),
            SpatialToken("4.98 X", 0.98, [], [0, 620, 350, 700, 375], 620, 350, 700, 375),
            SpatialToken("OS IMM 6PK", 0.96, [], [0, 230, 380, 360, 405], 230, 380, 360, 405),
            SpatialToken("031200018710 F", 0.95, [], [0, 390, 380, 560, 405], 390, 380, 560, 405),
            SpatialToken("4.98 X", 0.98, [], [0, 620, 380, 700, 405], 620, 380, 700, 405),
            SpatialToken("SUBTOTAL", 0.98, [], [0, 440, 440, 540, 465], 440, 440, 540, 465),
            SpatialToken("9.96", 0.98, [], [0, 600, 440, 670, 465], 600, 440, 670, 465),
            SpatialToken("TOTAL", 0.99, [], [0, 480, 480, 550, 500], 480, 480, 550, 500),
            SpatialToken("9.96", 0.99, [], [0, 600, 480, 670, 500], 600, 480, 670, 500),
        ]
        items = engine.extract_line_items_from_tokens(tokens)
        assert len(items) == 2
        assert items[0]["description"] == "OS IMORG"
        assert items[0]["total_price"] == 4.98
        assert items[0]["quantity"] == 1.0
        assert items[1]["description"] == "OS IMM 6PK"
        assert items[1]["total_price"] == 4.98
        assert items[1]["quantity"] == 1.0

    def test_extract_financials_from_tokens(self):
        engine = DeepOCREngine()
        tokens = [
            SpatialToken("SUBTOTAL", 0.98, [], [0, 448, 445, 549, 465], 448, 445, 549, 465),
            SpatialToken("19.92", 0.98, [], [0, 606, 441, 677, 463], 606, 441, 677, 463),
            SpatialToken("TAX1", 0.95, [], [0, 359, 458, 416, 478], 359, 458, 416, 478),
            SpatialToken("6.7500 %", 0.95, [], [0, 448, 462, 551, 482], 448, 462, 551, 482),
            SpatialToken("1.34", 0.98, [], [0, 618, 458, 676, 480], 618, 458, 676, 480),
            SpatialToken("TOTAL", 0.99, [], [0, 482, 478, 551, 501], 482, 478, 551, 501),
            SpatialToken("21.26", 0.99, [], [0, 606, 476, 677, 498], 606, 476, 677, 498),
        ]
        fin = engine.extract_financials_from_tokens(tokens)
        assert fin["subtotal"] == 19.92
        assert fin["tax_amount"] == 1.34
        assert fin["grand_total"] == 21.26

    def test_file_not_found_raises(self):
        with pytest.raises(FileNotFoundError):
            deep_ocr.extract("non_existent_file_path.jpg")

