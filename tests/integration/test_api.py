"""
Integration tests for FastAPI backend endpoints.

Uses TestClient with an isolated in-memory SQLite database to test all API routes:
- Upload with validation & mock extraction
- Document retrieval & pagination
- JSON & Excel export downloads
- Auditor (HITL) corrections
- Health check
"""

import io
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from src.api.main import app
from src.database.models import Base, DocStatus
from src.database.session import get_db


from sqlalchemy.pool import StaticPool


# ── In-Memory Database Fixture for API Tests ─────────────────────────────────

@pytest.fixture(scope="function")
def test_db_session():
    """Create a completely isolated in-memory database with StaticPool for each test function."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


@pytest.fixture(scope="function")
def client(test_db_session: Session):
    """Provide a TestClient with overridden get_db dependency."""
    def override_get_db():
        try:
            yield test_db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


# ── Test Suite ───────────────────────────────────────────────────────────────

class TestAPIEndpoints:

    def test_root_index(self, client: TestClient):
        res = client.get("/")
        assert res.status_code == 200
        data = res.json()
        assert data["app"] == "DataParse"
        assert "/docs" in data["docs"]

    def test_health_check(self, client: TestClient):
        res = client.get("/api/v1/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "healthy"
        assert "total_documents" in data

    def test_top_level_health_redirect(self, client: TestClient):
        res = client.get("/health", follow_redirects=True)
        assert res.status_code == 200
        assert res.json()["status"] == "healthy"

    def test_upload_invalid_extension(self, client: TestClient):
        files = {"file": ("malicious.exe", b"binarycontent", "application/octet-stream")}
        res = client.post("/api/v1/documents/upload", files=files)
        assert res.status_code == 400
        assert "Unsupported file format" in res.json()["detail"]

    def test_upload_and_mock_process(self, client: TestClient):
        # Create a dummy image payload
        fake_image = b"\xFF\xD8\xFF\xE0" + b"\x00" * 100
        files = {"file": ("test_receipt.jpg", fake_image, "image/jpeg")}

        res = client.post("/api/v1/documents/upload?mock=true", files=files)
        assert res.status_code == 201
        data = res.json()

        assert "document_id" in data
        assert data["file_name"] == "test_receipt.jpg"
        assert data["status"] == DocStatus.VERIFIED
        assert data["math_verified"] is True
        assert data["vendor_name"] == "Mock Test Store"
        assert data["grand_total"] == 27.50
        assert data["verification"]["verified"] is True

        doc_id = data["document_id"]

        # Fetch the document by ID
        get_res = client.get(f"/api/v1/documents/{doc_id}")
        assert get_res.status_code == 200
        doc_data = get_res.json()
        assert doc_data["document_id"] == doc_id
        assert len(doc_data["line_items"]) == 2
        assert doc_data["line_items"][0]["description"] == "Standard Widget"

    def test_get_document_not_found(self, client: TestClient):
        res = client.get("/api/v1/documents/non-existent-uuid")
        assert res.status_code == 404
        assert "not found" in res.json()["detail"].lower()

    def test_list_documents_pagination_and_filter(self, client: TestClient):
        fake_image = b"\xFF\xD8\xFF\xE0" + b"\x00" * 50

        # Upload 3 documents in mock mode
        for i in range(3):
            files = {"file": (f"receipt_{i}.png", fake_image, "image/png")}
            client.post("/api/v1/documents/upload?mock=true", files=files)

        res = client.get("/api/v1/documents?skip=0&limit=2")
        assert res.status_code == 200
        data = res.json()
        assert data["total"] == 3
        assert len(data["documents"]) == 2
        assert data["skip"] == 0
        assert data["limit"] == 2

        # Filter by status
        verified_res = client.get("/api/v1/documents?status=VERIFIED")
        assert verified_res.status_code == 200
        assert len(verified_res.json()["documents"]) == 3

    def test_export_json_endpoint(self, client: TestClient):
        fake_image = b"\xFF\xD8\xFF\xE0" + b"\x00" * 50
        files = {"file": ("export_test.jpg", fake_image, "image/jpeg")}
        up_res = client.post("/api/v1/documents/upload?mock=true", files=files)
        doc_id = up_res.json()["document_id"]

        export_res = client.get(f"/api/v1/documents/{doc_id}/export/json")
        assert export_res.status_code == 200
        assert "application/json" in export_res.headers["content-type"]
        assert f'filename="{doc_id}.json"' in export_res.headers["content-disposition"]

        payload = export_res.json()
        assert payload["document_id"] == doc_id
        assert payload["vendor"]["name"] == "Mock Test Store"
        assert payload["processing_metadata"]["math_verified"] is True

    def test_export_excel_endpoint(self, client: TestClient):
        fake_image = b"\xFF\xD8\xFF\xE0" + b"\x00" * 50
        files = {"file": ("excel_test.jpg", fake_image, "image/jpeg")}
        up_res = client.post("/api/v1/documents/upload?mock=true", files=files)
        doc_id = up_res.json()["document_id"]

        excel_res = client.get(f"/api/v1/documents/{doc_id}/export/excel")
        assert excel_res.status_code == 200
        assert "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" in excel_res.headers["content-type"]

        # Validate excel file bytes
        wb = load_workbook(filename=io.BytesIO(excel_res.content))
        assert "Invoice Data" in wb.sheetnames

    def test_audit_corrections_hitl(self, client: TestClient):
        fake_image = b"\xFF\xD8\xFF\xE0" + b"\x00" * 50
        files = {"file": ("audit_test.jpg", fake_image, "image/jpeg")}
        up_res = client.post("/api/v1/documents/upload?mock=true", files=files)
        doc_id = up_res.json()["document_id"]

        # Perform human auditor correction
        audit_payload = {
            "operator_id": "operator_sarah",
            "field_modified": "vendor_name",
            "new_value": "Corrected Acme Store",
            "status": "VERIFIED",
        }
        audit_res = client.post(f"/api/v1/documents/{doc_id}/audit", json=audit_payload)
        assert audit_res.status_code == 200
        updated = audit_res.json()
        assert updated["vendor_name"] == "Corrected Acme Store"

    def test_verify_json_standalone_valid(self, client: TestClient):
        payload = {
            "extraction": {
                "vendor": {"name": "Test Vendor", "confidence": 0.95},
                "invoice_details": {"invoice_number": "123", "date": "2026-10-18", "currency": "USD"},
                "line_items": [
                    {"line_number": 1, "description": "Item 1", "quantity": 2, "unit_price": 10.0, "total_price": 20.0, "confidence": 0.98}
                ],
                "financial_summary": {
                    "subtotal": 20.0,
                    "tax_amount": 2.0,
                    "shipping_amount": 0.0,
                    "grand_total": 22.0,
                },
            }
        }
        res = client.post("/api/v1/verification/verify-json", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "VERIFIED"
        assert data["math_verified"] is True
        assert data["total_discrepancy"] == "0.00"
        assert data["breakdown"]["grand_total"] == "22.00"

    def test_verify_json_standalone_mismatch(self, client: TestClient):
        payload = {
            "extraction": {
                "vendor": {"name": "Test Vendor", "confidence": 0.95},
                "invoice_details": {"invoice_number": "123", "date": "2026-10-18"},
                "line_items": [
                    {"line_number": 1, "description": "Item 1", "quantity": 1, "unit_price": 10.0, "total_price": 10.0}
                ],
                "financial_summary": {
                    "subtotal": 10.0,
                    "tax_amount": 1.0,
                    "shipping_amount": 0.0,
                    "grand_total": 15.0,  # $4 mismatch
                },
            }
        }
        res = client.post("/api/v1/verification/verify-json", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "REQUIRES_AUDIT"
        assert data["math_verified"] is False
        flag_codes = [f["code"] for f in data["audit_flags"]]
        assert "GRAND_TOTAL_MISMATCH" in flag_codes

    def test_reverify_endpoint(self, client: TestClient):
        fake_image = b"\xFF\xD8\xFF\xE0" + b"\x00" * 50
        files = {"file": ("reverify_test.jpg", fake_image, "image/jpeg")}
        up_res = client.post("/api/v1/documents/upload?mock=true", files=files)
        doc_id = up_res.json()["document_id"]

        # Call reverify endpoint
        reverify_res = client.post(f"/api/v1/documents/{doc_id}/reverify")
        assert reverify_res.status_code == 200
        data = reverify_res.json()
        assert data["document_id"] == doc_id
        assert data["math_verified"] is True

    def test_verification_metrics_endpoint(self, client: TestClient):
        fake_image = b"\xFF\xD8\xFF\xE0" + b"\x00" * 50

        # Upload a document
        files = {"file": ("metrics_test.jpg", fake_image, "image/jpeg")}
        client.post("/api/v1/documents/upload?mock=true", files=files)

        metrics_res = client.get("/api/v1/verification/metrics")
        assert metrics_res.status_code == 200
        metrics = metrics_res.json()
        assert metrics["total_documents"] >= 1
        assert "auto_acceptance_rate_pct" in metrics
        assert "top_audit_flags" in metrics

    def test_async_upload_and_job_polling(self, client: TestClient):
        fake_image = b"\xFF\xD8\xFF\xE0" + b"\x00" * 50
        files = {"file": ("async_receipt.jpg", fake_image, "image/jpeg")}

        # Upload in async background mode
        res = client.post("/api/v1/documents/upload?mock=true&async_mode=true", files=files)
        assert res.status_code == 201
        data = res.json()
        assert data["job_id"] is not None
        assert data["status"] == "PROCESSING"

        job_id = data["job_id"]

        # Poll job status
        job_res = client.get(f"/api/v1/jobs/{job_id}")
        assert job_res.status_code == 200
        job_data = job_res.json()
        assert job_data["job_id"] == job_id
        # In TestClient, BackgroundTasks run before the response returns to client
        assert job_data["status"] == "SUCCESS"
        assert job_data["progress"] == 100
        assert job_data["result"] is not None

    def test_audit_queue_and_history_endpoints(self, client: TestClient):
        fake_image = b"\xFF\xD8\xFF\xE0" + b"\x00" * 50
        files = {"file": ("audit_queue_test.jpg", fake_image, "image/jpeg")}
        up_res = client.post("/api/v1/documents/upload?mock=true", files=files)
        doc_id = up_res.json()["document_id"]

        # Apply an audit update and set status to REQUIRES_AUDIT
        audit_payload = {
            "operator_id": "auditor_bob",
            "field_modified": "vendor_name",
            "new_value": "Flagged Store",
            "status": "REQUIRES_AUDIT",
        }
        client.post(f"/api/v1/documents/{doc_id}/audit", json=audit_payload)

        # 1. Query audit queue
        queue_res = client.get("/api/v1/audit/queue")
        assert queue_res.status_code == 200
        queue = queue_res.json()
        assert any(item["document_id"] == doc_id for item in queue)

        # 2. Query audit history
        history_res = client.get(f"/api/v1/audit/{doc_id}/history")
        assert history_res.status_code == 200
        logs = history_res.json()
        assert len(logs) >= 1
        assert logs[0]["operator_id"] == "auditor_bob"
        assert logs[0]["field_modified"] == "vendor_name"

    def test_export_csv_endpoint(self, client: TestClient):
        fake_image = b"\xFF\xD8\xFF\xE0" + b"\x00" * 50
        files = {"file": ("export_csv_test.jpg", fake_image, "image/jpeg")}
        up_res = client.post("/api/v1/documents/upload?mock=true", files=files)
        doc_id = up_res.json()["document_id"]

        csv_res = client.get(f"/api/v1/documents/{doc_id}/export/csv")
        assert csv_res.status_code == 200
        assert "text/csv" in csv_res.headers["content-type"]
        assert "document_id" in csv_res.text

    def test_batch_export_endpoints(self, client: TestClient):
        fake_image = b"\xFF\xD8\xFF\xE0" + b"\x00" * 50
        files = {"file": ("batch_export_test.jpg", fake_image, "image/jpeg")}
        client.post("/api/v1/documents/upload?mock=true", files=files)

        # Batch Excel
        excel_res = client.get("/api/v1/documents/export/batch/excel")
        assert excel_res.status_code == 200
        assert len(excel_res.content) > 0
        wb = load_workbook(filename=io.BytesIO(excel_res.content))
        assert "Executive Summary" in wb.sheetnames

        # Batch CSV
        csv_res = client.get("/api/v1/documents/export/batch/csv")
        assert csv_res.status_code == 200
        assert "text/csv" in csv_res.headers["content-type"]
        assert "document_id" in csv_res.text

        # Batch JSON
        json_res = client.get("/api/v1/documents/export/batch/json")
        assert json_res.status_code == 200
        batch_json = json_res.json()
        assert isinstance(batch_json, list)
        assert len(batch_json) >= 1
        assert "document_id" in batch_json[0]

    def test_update_line_items_and_reverify(self, client: TestClient):
        fake_image = b"\xFF\xD8\xFF\xE0" + b"\x00" * 50
        files = {"file": ("line_edit_test.jpg", fake_image, "image/jpeg")}
        up_res = client.post("/api/v1/documents/upload?mock=true", files=files)
        doc_id = up_res.json()["document_id"]

        # Update line items so subtotal matches 30.00, then update subtotal & grand_total
        res = client.put(
            f"/api/v1/documents/{doc_id}/line-items",
            json={
                "operator_id": "auditor_web",
                "line_items": [
                    {
                        "line_number": 1,
                        "description": "Updated Widget",
                        "quantity": 3,
                        "unit_price": 10.0,
                        "total_price": 30.0,
                    }
                ],
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert len(body["line_items"]) == 1
        assert body["line_items"][0]["description"] == "Updated Widget"

        client.post(f"/api/v1/documents/{doc_id}/audit", json={"field_modified": "subtotal", "new_value": "30.00"})
        client.post(f"/api/v1/documents/{doc_id}/audit", json={"field_modified": "grand_total", "new_value": "32.50"})

        rev_res = client.post(f"/api/v1/documents/{doc_id}/reverify")
        assert rev_res.status_code == 200
        rev = rev_res.json()
        assert rev["math_verified"] is True
        assert rev["status"] == DocStatus.VERIFIED

    def test_health_reflects_llm_extractor_state(self, client: TestClient):
        prev = getattr(app.state, "llm_extractor", None)
        try:
            app.state.llm_extractor = object()
            res = client.get("/api/v1/health")
            assert res.status_code == 200
            assert res.json()["model_loaded"] is True
        finally:
            app.state.llm_extractor = prev


