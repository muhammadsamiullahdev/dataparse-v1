"""
Unit tests for Export Engine (JSON & Excel).

Validates schema compliance of JSON exports and formatting of Excel spreadsheets.
"""

import io
import json
import pytest
from openpyxl import load_workbook

from src.database.models import Document, LineItem, DocStatus
from src.export.json_export import build_verified_payload, export_json
from src.export.excel_export import export_excel


@pytest.fixture
def sample_document() -> Document:
    doc = Document(
        document_id="550e8400-e29b-41d4-a716-446655440000",
        file_name="invoice_march.pdf",
        file_path="/storage/uploads/invoice_march.pdf",
        status=DocStatus.VERIFIED,
        vendor_name="Global Office Direct",
        invoice_number="INV-2026-0042",
        invoice_date="2026-03-15",
        currency="USD",
        address="100 Enterprise Way, Suite 400",
        subtotal=100.00,
        tax_amount=8.25,
        shipping_amount=15.00,
        grand_total=123.25,
        math_verified=True,
        math_discrepancy=0.00,
        confidence_score=0.985,
        processing_time_ms=1250,
    )
    doc.line_items = [
        LineItem(
            line_id="item-1",
            document_id=doc.document_id,
            line_number=1,
            description="Ergonomic Mouse",
            quantity=2,
            unit_price=35.00,
            total_price=70.00,
            confidence=0.99,
        ),
        LineItem(
            line_id="item-2",
            document_id=doc.document_id,
            line_number=2,
            description="USB-C Hub",
            quantity=1,
            unit_price=30.00,
            total_price=30.00,
            confidence=0.98,
        ),
    ]
    return doc


class TestExportEngine:

    def test_json_payload_structure(self, sample_document: Document):
        payload = build_verified_payload(sample_document)
        assert payload["document_id"] == "550e8400-e29b-41d4-a716-446655440000"
        assert payload["status"] == "VERIFIED"
        assert payload["processing_metadata"]["math_verified"] is True
        assert payload["vendor"]["name"] == "Global Office Direct"
        assert payload["invoice_details"]["currency"] == "USD"
        assert len(payload["line_items"]) == 2
        assert payload["line_items"][0]["description"] == "Ergonomic Mouse"
        assert payload["financial_summary"]["grand_total"] == 123.25

    def test_json_export_string(self, sample_document: Document):
        json_str = export_json(sample_document)
        parsed = json.loads(json_str)
        assert parsed["document_id"] == sample_document.document_id

    def test_excel_export_bytes(self, sample_document: Document):
        excel_bytes = export_excel(sample_document)
        assert isinstance(excel_bytes, bytes)
        assert len(excel_bytes) > 0

        # Load back into openpyxl to verify workbook integrity
        wb = load_workbook(filename=io.BytesIO(excel_bytes))
        assert "Invoice Data" in wb.sheetnames
        ws = wb["Invoice Data"]

        # Check title and content in worksheet
        title = ws.cell(row=1, column=1).value
        assert "DataParse" in title

        # Verify vendor name is in the sheet
        found_vendor = any(
            ws.cell(row=r, column=2).value == "Global Office Direct"
            for r in range(1, 15)
        )
        assert found_vendor is True

    def test_csv_export_single_document(self, sample_document: Document):
        from src.export.csv_export import export_csv
        csv_str = export_csv(sample_document)
        lines = csv_str.strip().split("\n")
        assert len(lines) == 3  # Header + 2 line items
        header = lines[0]
        assert "document_id" in header
        assert "vendor_name" in header
        assert "line_total" in header
        assert "Global Office Direct" in lines[1]
        assert "Ergonomic Mouse" in lines[1]
        assert "USB-C Hub" in lines[2]

    def test_csv_export_batch(self, sample_document: Document):
        from src.export.csv_export import export_batch_csv
        doc2 = Document(
            document_id="doc-2",
            file_name="receipt_lunch.png",
            status=DocStatus.VERIFIED,
            vendor_name="Corner Cafe",
            grand_total=18.50,
            subtotal=18.50,
            math_verified=True,
        )
        csv_str = export_batch_csv([sample_document, doc2])
        lines = csv_str.strip().split("\n")
        assert len(lines) == 4  # Header + 2 line items from doc 1 + 1 summary line from doc 2
        assert "Global Office Direct" in lines[1]
        assert "Corner Cafe" in lines[3]

    def test_excel_batch_export(self, sample_document: Document):
        from src.export.excel_export import export_batch_excel
        doc2 = Document(
            document_id="doc-2",
            file_name="receipt_lunch.png",
            status=DocStatus.REQUIRES_AUDIT,
            vendor_name="Corner Cafe",
            grand_total=25.00,
            subtotal=20.00,
            tax_amount=5.00,
            math_verified=False,
            math_discrepancy=0.00,
        )
        doc2.line_items = [
            LineItem(
                line_id="item-2-1",
                document_id="doc-2",
                line_number=1,
                description="Lunch Special",
                quantity=1,
                unit_price=20.00,
                total_price=20.00,
            )
        ]

        excel_bytes = export_batch_excel([sample_document, doc2])
        assert isinstance(excel_bytes, bytes)
        assert len(excel_bytes) > 0

        wb = load_workbook(filename=io.BytesIO(excel_bytes))
        assert "Executive Summary" in wb.sheetnames
        assert "All Line Items" in wb.sheetnames

        ws_sum = wb["Executive Summary"]
        assert ws_sum.cell(row=1, column=1).value == "DataParse — Multi-Document Batch Financial Report"
        # Check vendors in summary
        assert ws_sum.cell(row=4, column=4).value == "Global Office Direct"
        assert ws_sum.cell(row=5, column=4).value == "Corner Cafe"

        # Check native SUM formula in Grand Total column (col 12)
        total_formula_cell = ws_sum.cell(row=6, column=12)
        assert str(total_formula_cell.value).startswith("=SUM(")

        # Check All Line Items sheet
        ws_items = wb["All Line Items"]
        assert ws_items.cell(row=2, column=4).value == "Ergonomic Mouse"
        assert ws_items.cell(row=3, column=4).value == "USB-C Hub"
        assert ws_items.cell(row=4, column=4).value == "Lunch Special"

        # Line items SUM formula in Total Price col (col 7)
        item_formula_cell = ws_items.cell(row=5, column=7)
        assert str(item_formula_cell.value).startswith("=SUM(")

