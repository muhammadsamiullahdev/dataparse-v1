"""Document API endpoints — upload, retrieve, list, and status check."""

from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile, File
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.database import get_db
from backend.app.models.document import Document, DocumentStatus
from backend.app.schemas.document import (
    DocumentListResponse,
    DocumentResponse,
    DocumentStatusResponse,
    DocumentUploadResponse,
)
from backend.app.services.storage import storage
from backend.app.utils.file_utils import (
    compute_file_hash,
    get_safe_filename,
    validate_file_size,
    validate_file_type,
)

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/upload", response_model=DocumentUploadResponse, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Upload a receipt or invoice for processing.

    Accepts PDF, PNG, JPEG, TIFF, and WebP files up to 25 MB.
    Performs SHA-256 hash deduplication — re-uploading the same file
    returns the existing document record instead of creating a duplicate.
    """
    # --- Validate file type ---
    if not validate_file_type(file.content_type):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {file.content_type}. "
            f"Accepted: PDF, PNG, JPEG, TIFF, WebP.",
        )

    # --- Read and validate file size ---
    file_bytes = await file.read()
    if not validate_file_size(len(file_bytes), settings.max_upload_size_mb):
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.max_upload_size_mb} MB limit.",
        )

    # --- Hash deduplication ---
    file_hash = compute_file_hash(file_bytes)
    existing = db.execute(
        select(Document).where(Document.file_hash == file_hash)
    ).scalar_one_or_none()

    if existing:
        return DocumentUploadResponse(
            document_id=existing.document_id,
            file_name=existing.file_name,
            status=existing.status,
            message="Duplicate file detected. Returning existing document.",
        )

    # --- Save to storage ---
    safe_name = get_safe_filename(file.filename or "unknown", file_hash)
    file_path = await storage.save(safe_name, file_bytes)

    # --- Create database record ---
    document = Document(
        file_name=file.filename or "unknown",
        file_path=file_path,
        file_hash=file_hash,
        status=DocumentStatus.PENDING.value,
    )
    db.add(document)
    db.commit()
    db.refresh(document)

    # TODO (Week 4): Dispatch Celery task here
    # process_document.delay(document.document_id)

    return DocumentUploadResponse(
        document_id=document.document_id,
        file_name=document.file_name,
        status=document.status,
    )


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(document_id: str, db: Session = Depends(get_db)):
    """Retrieve a single document with all extracted data, line items, and vendor info."""
    document = db.execute(
        select(Document).where(Document.document_id == document_id)
    ).scalar_one_or_none()

    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    return document


@router.get("/", response_model=DocumentListResponse)
def list_documents(
    page: int = Query(1, ge=1, description="Page number"),
    per_page: int = Query(20, ge=1, le=100, description="Items per page"),
    status: str | None = Query(None, description="Filter by status"),
    db: Session = Depends(get_db),
):
    """List all documents with pagination and optional status filtering."""
    query = select(Document)

    if status:
        # Validate status value
        valid_statuses = [s.value for s in DocumentStatus]
        if status.upper() not in valid_statuses:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid status. Must be one of: {valid_statuses}",
            )
        query = query.where(Document.status == status.upper())

    # Get total count
    count_query = select(func.count()).select_from(query.subquery())
    total = db.execute(count_query).scalar() or 0

    # Apply pagination
    query = query.order_by(Document.created_at.desc())
    query = query.offset((page - 1) * per_page).limit(per_page)
    documents = db.execute(query).scalars().all()

    return DocumentListResponse(
        documents=documents,
        total=total,
        page=page,
        per_page=per_page,
    )


@router.get("/{document_id}/status", response_model=DocumentStatusResponse)
def get_document_status(document_id: str, db: Session = Depends(get_db)):
    """Lightweight status check — useful for polling during async processing."""
    document = db.execute(
        select(Document).where(Document.document_id == document_id)
    ).scalar_one_or_none()

    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    return DocumentStatusResponse(
        document_id=document.document_id,
        status=document.status,
        math_verified=document.math_verified,
        confidence_score=document.confidence_score,
        processing_time_ms=document.processing_time_ms,
    )
