"""
Unit tests for Database Models, Sessions, and CRUD operations.

Uses an isolated in-memory SQLite database to test all database operations.
"""

from datetime import datetime
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from src.database.models import Base, DocStatus, Document, LineItem, AuditLog
from src.database import crud


@pytest.fixture
def db_session() -> Session:
    """Create a fresh in-memory SQLite database for testing."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    SessionTest = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = SessionTest()
    try:
        yield session
    finally:
        session.close()


class TestDatabaseCRUD:

    def test_create_and_get_document(self, db_session: Session):
        doc = crud.create_document(
            db_session,
            file_name="receipt_01.jpg",
            file_path="/storage/uploads/receipt_01.jpg",
            status=DocStatus.PENDING,
        )
        assert doc.document_id is not None
        assert doc.file_name == "receipt_01.jpg"
        assert doc.status == DocStatus.PENDING

        fetched = crud.get_document(db_session, doc.document_id)
        assert fetched is not None
        assert fetched.document_id == doc.document_id
        assert fetched.file_name == "receipt_01.jpg"

    def test_list_and_count_documents(self, db_session: Session):
        crud.create_document(db_session, file_name="a.jpg", file_path="/a.jpg", status=DocStatus.VERIFIED)
        crud.create_document(db_session, file_name="b.jpg", file_path="/b.jpg", status=DocStatus.REQUIRES_AUDIT)
        crud.create_document(db_session, file_name="c.jpg", file_path="/c.jpg", status=DocStatus.VERIFIED)

        assert crud.count_documents(db_session) == 3
        assert crud.count_documents(db_session, status=DocStatus.VERIFIED) == 2
        assert crud.count_documents(db_session, status=DocStatus.REQUIRES_AUDIT) == 1

        all_docs = crud.list_documents(db_session, skip=0, limit=10)
        assert len(all_docs) == 3

        verified_docs = crud.list_documents(db_session, status=DocStatus.VERIFIED)
        assert len(verified_docs) == 2

    def test_update_document_status(self, db_session: Session):
        doc = crud.create_document(db_session, file_name="test.png", file_path="/test.png")
        assert doc.status == DocStatus.PENDING

        updated = crud.update_document_status(db_session, doc.document_id, DocStatus.PROCESSING)
        assert updated.status == DocStatus.PROCESSING

        fetched = crud.get_document(db_session, doc.document_id)
        assert fetched.status == DocStatus.PROCESSING

    def test_update_document_with_extraction(self, db_session: Session):
        doc = crud.create_document(db_session, file_name="inv.jpg", file_path="/inv.jpg")

        extraction = {
            "vendor": {"name": "Metro Market"},
            "invoice_details": {
                "invoice_number": "MM-9988",
                "date": "2026-10-14",
                "currency": "EUR",
                "address": "45 Boulevard Saint-Germain, Paris",
            },
            "line_items": [
                {
                    "line_number": 1,
                    "description": "Croissant",
                    "quantity": 3,
                    "unit_price": 1.50,
                    "total_price": 4.50,
                    "confidence": 0.99,
                },
                {
                    "line_number": 2,
                    "description": "Espresso",
                    "quantity": 2,
                    "unit_price": 2.00,
                    "total_price": 4.00,
                    "confidence": 0.97,
                },
            ],
            "financial_summary": {
                "subtotal": 8.50,
                "tax_amount": 0.85,
                "shipping_amount": 0.00,
                "grand_total": 9.35,
            },
        }

        updated = crud.update_document_with_extraction(
            db_session,
            doc.document_id,
            extraction=extraction,
            math_verified=True,
            math_discrepancy=0.0,
            confidence_score=0.98,
            processing_time_ms=145,
            status=DocStatus.VERIFIED,
            raw_output='{"vendor": "Metro Market"}',
        )

        assert updated is not None
        assert updated.vendor_name == "Metro Market"
        assert updated.invoice_number == "MM-9988"
        assert updated.currency == "EUR"
        assert float(updated.grand_total) == 9.35
        assert updated.math_verified is True
        assert len(updated.line_items) == 2
        assert updated.line_items[0].description == "Croissant"
        assert float(updated.line_items[0].total_price) == 4.50

    def test_audit_logs(self, db_session: Session):
        doc = crud.create_document(db_session, file_name="bill.jpg", file_path="/bill.jpg")

        log1 = crud.create_audit_log(
            db_session,
            document_id=doc.document_id,
            field_modified="grand_total",
            old_value="9.35",
            new_value="10.00",
            operator_id="auditor_jane",
        )
        assert log1.log_id is not None
        assert log1.operator_id == "auditor_jane"

        logs = crud.get_audit_logs(db_session, doc.document_id)
        assert len(logs) == 1
        assert logs[0].field_modified == "grand_total"

    def test_null_invoice_details_not_stringified_as_none(self, db_session: Session):
        doc = crud.create_document(db_session, file_name="nulls.jpg", file_path="/nulls.jpg")
        updated = crud.update_document_with_extraction(
            db_session,
            doc.document_id,
            extraction={
                "vendor": {"name": "Test Store"},
                "invoice_details": {"invoice_number": None, "date": None, "address": None, "currency": None},
                "line_items": [],
                "financial_summary": {"subtotal": 5.0, "tax_amount": 0.0, "grand_total": 5.0},
            },
            math_verified=True,
            math_discrepancy=0.0,
            confidence_score=0.95,
            processing_time_ms=20,
            status=DocStatus.VERIFIED,
        )
        assert updated.invoice_date == ""
        assert updated.invoice_number == ""
        assert updated.address == ""
        assert updated.currency == "USD"

    def test_update_document_line_items(self, db_session: Session):
        doc = crud.create_document(db_session, file_name="items.jpg", file_path="/items.jpg")
        updated = crud.update_document_line_items(
            db_session,
            doc.document_id,
            line_items=[
                {"description": "Latte", "quantity": 2, "unit_price": 4.5, "total_price": 9.0},
            ],
            operator_id="auditor_test",
        )
        assert updated is not None
        assert len(updated.line_items) == 1
        assert updated.line_items[0].description == "Latte"
        assert float(updated.line_items[0].total_price) == 9.0
