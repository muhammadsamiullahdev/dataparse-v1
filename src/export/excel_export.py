"""
DataParse — Excel Export

Generates professional .xlsx files with:
  - Styled header rows (dark background, white text)
  - Auto-adjusted column widths
  - Number formatting (2 decimal places, currency)
  - Native Excel SUM formulas for line-item totals
  - Summary section with verification status
"""

from __future__ import annotations

import io
from typing import Optional

from src.database.models import Document

try:
    from openpyxl import Workbook
    from openpyxl.styles import (
        Alignment,
        Border,
        Font,
        PatternFill,
        Side,
        numbers,
    )
    from openpyxl.utils import get_column_letter

    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False


def export_excel(doc: Document) -> bytes:
    """
    Export a document as a professional .xlsx file.

    Returns the file as bytes (ready for streaming response).
    Raises ImportError if openpyxl is not installed.
    """
    if not HAS_OPENPYXL:
        raise ImportError(
            "openpyxl is required for Excel export. "
            "Install with: pip install openpyxl"
        )

    wb = Workbook()
    ws = wb.active
    ws.title = "Invoice Data"

    # ── Styles ────────────────────────────────────────────────────────────
    header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    header_font = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
    section_fill = PatternFill(start_color="D6E4F0", end_color="D6E4F0", fill_type="solid")
    section_font = Font(name="Calibri", bold=True, size=11, color="1F4E79")
    normal_font = Font(name="Calibri", size=11)
    money_fmt = '#,##0.00'
    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )

    row = 1

    # ── Document Header ───────────────────────────────────────────────────
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=6)
    cell = ws.cell(row=row, column=1, value="DataParse — Invoice / Receipt Report")
    cell.font = Font(name="Calibri", bold=True, size=14, color="1F4E79")
    cell.alignment = Alignment(horizontal="center")
    row += 2

    # ── Document Info Section ─────────────────────────────────────────────
    info_pairs = [
        ("Document ID:", doc.document_id),
        ("File Name:", doc.file_name),
        ("Status:", doc.status),
        ("Vendor:", doc.vendor_name or "—"),
        ("Invoice Date:", doc.invoice_date or "—"),
        ("Currency:", doc.currency or "USD"),
        ("Math Verified:", "✓ Yes" if doc.math_verified else "✗ No"),
    ]
    for label, value in info_pairs:
        ws.cell(row=row, column=1, value=label).font = Font(
            name="Calibri", bold=True, size=11
        )
        ws.cell(row=row, column=2, value=value).font = normal_font
        row += 1

    row += 1

    # ── Line Items Table ──────────────────────────────────────────────────
    ws.cell(row=row, column=1, value="Line Items").font = section_font
    ws.cell(row=row, column=1).fill = section_fill
    for c in range(1, 7):
        ws.cell(row=row, column=c).fill = section_fill
    row += 1

    headers = ["#", "Description", "Quantity", "Unit Price", "Total Price", "Confidence"]
    for col_idx, header in enumerate(headers, 1):
        cell = ws.cell(row=row, column=col_idx, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")
        cell.border = thin_border
    row += 1

    items = sorted(doc.line_items, key=lambda x: x.line_number)
    first_data_row = row

    for item in items:
        ws.cell(row=row, column=1, value=item.line_number).font = normal_font
        ws.cell(row=row, column=2, value=item.description).font = normal_font
        ws.cell(row=row, column=3, value=float(item.quantity)).font = normal_font
        ws.cell(row=row, column=3).number_format = '#,##0.000'

        ws.cell(row=row, column=4, value=float(item.unit_price)).font = normal_font
        ws.cell(row=row, column=4).number_format = money_fmt

        ws.cell(row=row, column=5, value=float(item.total_price)).font = normal_font
        ws.cell(row=row, column=5).number_format = money_fmt

        conf = float(item.confidence) if item.confidence else None
        ws.cell(row=row, column=6, value=conf).font = normal_font
        ws.cell(row=row, column=6).number_format = '0.000'

        for c in range(1, 7):
            ws.cell(row=row, column=c).border = thin_border

        row += 1

    last_data_row = row - 1

    # ── SUM Formula Row ───────────────────────────────────────────────────
    if items:
        ws.cell(row=row, column=4, value="TOTAL:").font = Font(
            name="Calibri", bold=True, size=11
        )
        ws.cell(row=row, column=4).alignment = Alignment(horizontal="right")

        sum_cell = ws.cell(
            row=row, column=5,
            value=f"=SUM(E{first_data_row}:E{last_data_row})"
        )
        sum_cell.font = Font(name="Calibri", bold=True, size=11)
        sum_cell.number_format = money_fmt
        sum_cell.border = Border(top=Side(style="double"), bottom=Side(style="double"))
        row += 1

    row += 1

    # ── Financial Summary ─────────────────────────────────────────────────
    ws.cell(row=row, column=1, value="Financial Summary").font = section_font
    ws.cell(row=row, column=1).fill = section_fill
    for c in range(1, 4):
        ws.cell(row=row, column=c).fill = section_fill
    row += 1

    summary_rows = [
        ("Subtotal:", doc.subtotal),
        ("Discount Amount:", getattr(doc, "discount_amount", 0.0)),
        ("Tax Amount:", doc.tax_amount),
        ("Shipping / Service Charge:", doc.shipping_amount),
        ("Tip / Gratuity:", getattr(doc, "tip_amount", 0.0)),
        ("Grand Total:", doc.grand_total),
        ("Math Discrepancy:", doc.math_discrepancy),
    ]
    for label, value in summary_rows:
        ws.cell(row=row, column=1, value=label).font = Font(
            name="Calibri", bold=True, size=11
        )
        val_cell = ws.cell(row=row, column=2, value=float(value or 0))
        val_cell.font = normal_font
        val_cell.number_format = money_fmt
        row += 1

    # ── Auto-adjust Column Widths ─────────────────────────────────────────
    for col_idx in range(1, 7):
        max_len = 12
        col_letter = get_column_letter(col_idx)
        for cell in ws[col_letter]:
            if cell.value:
                max_len = max(max_len, len(str(cell.value)) + 2)
        ws.column_dimensions[col_letter].width = min(max_len, 40)

    # ── Save to bytes ─────────────────────────────────────────────────────
    buffer = io.BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    return buffer.read()


def export_batch_excel(docs: list[Document]) -> bytes:
    """
    Export a batch of documents as a consolidated multi-sheet Excel workbook.
    Sheet 1: 'Executive Summary' with per-invoice totals, status, and SUM formulas.
    Sheet 2: 'All Line Items' with line items across all documents and SUM formula.
    """
    if not HAS_OPENPYXL:
        raise ImportError(
            "openpyxl is required for Excel export. "
            "Install with: pip install openpyxl"
        )

    wb = Workbook()

    # ── Styles ────────────────────────────────────────────────────────────
    header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    header_font = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
    title_font = Font(name="Calibri", bold=True, size=14, color="1F4E79")
    normal_font = Font(name="Calibri", size=11)
    bold_font = Font(name="Calibri", bold=True, size=11)
    money_fmt = '#,##0.00'
    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )
    total_border = Border(top=Side(style="thin"), bottom=Side(style="double"))

    # ══════════════════════════════════════════════════════════════════════
    # Sheet 1: Executive Summary
    # ══════════════════════════════════════════════════════════════════════
    ws1 = wb.active
    ws1.title = "Executive Summary"

    ws1.merge_cells("A1:N1")
    title_cell = ws1.cell(row=1, column=1, value="DataParse — Multi-Document Batch Financial Report")
    title_cell.font = title_font
    title_cell.alignment = Alignment(horizontal="center")

    summary_headers = [
        "#",
        "Document ID",
        "File Name",
        "Vendor",
        "Date",
        "Status",
        "Subtotal",
        "Discount",
        "Tax",
        "Shipping",
        "Tip",
        "Grand Total",
        "Verified",
        "Discrepancy",
    ]
    for col_idx, h in enumerate(summary_headers, 1):
        c = ws1.cell(row=3, column=col_idx, value=h)
        c.fill = header_fill
        c.font = header_font
        c.alignment = Alignment(horizontal="center")
        c.border = thin_border

    start_row = 4
    current_row = start_row

    for i, doc in enumerate(docs, 1):
        ws1.cell(row=current_row, column=1, value=i).font = normal_font
        ws1.cell(row=current_row, column=2, value=doc.document_id).font = normal_font
        ws1.cell(row=current_row, column=3, value=doc.file_name).font = normal_font
        ws1.cell(row=current_row, column=4, value=doc.vendor_name or "—").font = normal_font
        ws1.cell(row=current_row, column=5, value=doc.invoice_date or "—").font = normal_font
        ws1.cell(row=current_row, column=6, value=doc.status).font = normal_font

        c_sub = ws1.cell(row=current_row, column=7, value=float(doc.subtotal or 0.0))
        c_sub.number_format = money_fmt
        c_sub.font = normal_font

        c_disc = ws1.cell(row=current_row, column=8, value=float(getattr(doc, "discount_amount", 0.0) or 0.0))
        c_disc.number_format = money_fmt
        c_disc.font = normal_font

        c_tax = ws1.cell(row=current_row, column=9, value=float(doc.tax_amount or 0.0))
        c_tax.number_format = money_fmt
        c_tax.font = normal_font

        c_ship = ws1.cell(row=current_row, column=10, value=float(doc.shipping_amount or 0.0))
        c_ship.number_format = money_fmt
        c_ship.font = normal_font

        c_tip = ws1.cell(row=current_row, column=11, value=float(getattr(doc, "tip_amount", 0.0) or 0.0))
        c_tip.number_format = money_fmt
        c_tip.font = normal_font

        c_grand = ws1.cell(row=current_row, column=12, value=float(doc.grand_total or 0.0))
        c_grand.number_format = money_fmt
        c_grand.font = bold_font

        c_ver = ws1.cell(row=current_row, column=13, value="✓ Yes" if doc.math_verified else "✗ No")
        c_ver.font = normal_font
        c_ver.alignment = Alignment(horizontal="center")

        c_disc_amt = ws1.cell(row=current_row, column=14, value=float(doc.math_discrepancy or 0.0))
        c_disc_amt.number_format = money_fmt
        c_disc_amt.font = normal_font

        for col_idx in range(1, 15):
            ws1.cell(row=current_row, column=col_idx).border = thin_border

        current_row += 1

    end_row = current_row - 1

    if docs:
        ws1.cell(row=current_row, column=6, value="TOTALS:").font = bold_font
        ws1.cell(row=current_row, column=6).alignment = Alignment(horizontal="right")

        for col_idx, col_letter in [(7, "G"), (8, "H"), (9, "I"), (10, "J"), (11, "K"), (12, "L")]:
            formula_cell = ws1.cell(row=current_row, column=col_idx, value=f"=SUM({col_letter}{start_row}:{col_letter}{end_row})")
            formula_cell.font = bold_font
            formula_cell.number_format = money_fmt
            formula_cell.border = total_border

    for col_idx in range(1, 15):
        max_len = 10
        col_letter = get_column_letter(col_idx)
        for cell in ws1[col_letter]:
            if cell.value:
                max_len = max(max_len, len(str(cell.value)) + 2)
        ws1.column_dimensions[col_letter].width = min(max_len, 38)

    # ══════════════════════════════════════════════════════════════════════
    # Sheet 2: Consolidated Line Items
    # ══════════════════════════════════════════════════════════════════════
    ws2 = wb.create_sheet(title="All Line Items")

    line_headers = [
        "Document ID",
        "Vendor",
        "Line #",
        "Description",
        "Quantity",
        "Unit Price",
        "Total Price",
        "Confidence",
    ]
    for col_idx, h in enumerate(line_headers, 1):
        c = ws2.cell(row=1, column=col_idx, value=h)
        c.fill = header_fill
        c.font = header_font
        c.alignment = Alignment(horizontal="center")
        c.border = thin_border

    l_start_row = 2
    l_current_row = l_start_row

    for doc in docs:
        for item in sorted(doc.line_items or [], key=lambda x: x.line_number):
            ws2.cell(row=l_current_row, column=1, value=doc.document_id).font = normal_font
            ws2.cell(row=l_current_row, column=2, value=doc.vendor_name or "—").font = normal_font
            ws2.cell(row=l_current_row, column=3, value=item.line_number).font = normal_font

            ws2.cell(row=l_current_row, column=4, value=item.description).font = normal_font

            c_qty = ws2.cell(row=l_current_row, column=5, value=float(item.quantity or 1.0))
            c_qty.font = normal_font
            c_qty.number_format = '#,##0.000'

            c_u = ws2.cell(row=l_current_row, column=6, value=float(item.unit_price or 0.0))
            c_u.font = normal_font
            c_u.number_format = money_fmt

            c_t = ws2.cell(row=l_current_row, column=7, value=float(item.total_price or 0.0))
            c_t.font = normal_font
            c_t.number_format = money_fmt

            conf = float(item.confidence) if item.confidence else 0.95
            c_c = ws2.cell(row=l_current_row, column=8, value=conf)
            c_c.font = normal_font
            c_c.number_format = '0.000'

            for col_idx in range(1, 9):
                ws2.cell(row=l_current_row, column=col_idx).border = thin_border

            l_current_row += 1

    l_end_row = l_current_row - 1

    if l_end_row >= l_start_row:
        ws2.cell(row=l_current_row, column=6, value="TOTAL:").font = bold_font
        ws2.cell(row=l_current_row, column=6).alignment = Alignment(horizontal="right")

        f_cell = ws2.cell(row=l_current_row, column=7, value=f"=SUM(G{l_start_row}:G{l_end_row})")
        f_cell.font = bold_font
        f_cell.number_format = money_fmt
        f_cell.border = total_border

    for col_idx in range(1, 9):
        max_len = 10
        col_letter = get_column_letter(col_idx)
        for cell in ws2[col_letter]:
            if cell.value:
                max_len = max(max_len, len(str(cell.value)) + 2)
        ws2.column_dimensions[col_letter].width = min(max_len, 40)

    # ── Save to buffer ────────────────────────────────────────────────────
    buffer = io.BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    return buffer.read()

