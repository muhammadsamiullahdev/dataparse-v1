"""Document API endpoints — upload, retrieve, list, and status check."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from backend.app.core.database import get_db
from backend.app.models.document import Document, DocumentStatus
from backend.app.schemas.document import (
    DocumentListResponse,
    DocumentResponse,
    DocumentStatusResponse,
    DocumentUploadResponse,
)
from backend.app.services.storage import (
    compute_file_hash,
    save_file,
    validate_file,
)

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document for processing",
    description="Accepts PDF, PNG, JPEG, TIFF, and WebP files up to 25 MB. "
    "Returns a document ID for tracking processing status.",
)
async def upload_document(
    file: UploadFile = File(..., description="Document file to process"),
    db: Session = Depends(get_db),
) -> DocumentUploadResponse:
    """Upload a receipt or invoice for OCR + AI extraction.

    Validates file type and size, computes SHA-256 hash for dedup,
    saves to local storage, and creates a PENDING database record.
    """
    # Read file contents
    file_bytes = await file.read()
    file_size = len(file_bytes)

    # --- Validation ---
    errors = validate_file(
        file_name=file.filename or "unknown",
        content_type=file.content_type,
        file_size=file_size,
    )
    if errors:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"errors": errors},
        )

    # --- Deduplication via SHA-256 hash ---
    file_hash = compute_file_hash(file_bytes)
    existing = db.execute(
        select(Document).where(Document.file_hash == file_hash)
    ).scalar_one_or_none()

    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": "Duplicate file detected. This document has already been uploaded.",
                "existing_document_id": existing.document_id,
                "existing_status": existing.status,
            },
        )

    # --- Create document record ---
    doc = Document(
        file_name=file.filename or "unknown",
        file_path="",  # Will be updated after save
        file_hash=file_hash,
        status=DocumentStatus.PENDING.value,
    )
    db.add(doc)
    db.flush()  # Get the generated document_id

    # --- Save file to storage ---
    saved_path = await save_file(
        file_bytes=file_bytes,
        file_name=file.filename or "unknown",
        document_id=doc.document_id,
    )
    doc.file_path = saved_path
    db.commit()
    db.refresh(doc)

    # --- Dispatch async processing task ---
    from backend.app.tasks.process_document import process_document

    process_document.delay(doc.document_id)

    return DocumentUploadResponse(
        document_id=doc.document_id,
        file_name=doc.file_name,
        status=doc.status,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get document details",
    description="Returns full document details including extracted data, "
    "line items, vendor info, and financial summary.",
)
def get_document(
    document_id: str,
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Retrieve a single document by ID with all relationships loaded."""
    doc = db.execute(
        select(Document).where(Document.document_id == document_id)
    ).scalar_one_or_none()

    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )

    return DocumentResponse.model_validate(doc)


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List all documents",
    description="Returns a paginated list of all uploaded documents, "
    "optionally filtered by status.",
)
def list_documents(
    page: int = Query(1, ge=1, description="Page number"),
    per_page: int = Query(20, ge=1, le=100, description="Items per page"),
    status_filter: str | None = Query(
        None, alias="status", description="Filter by document status"
    ),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    """List documents with pagination and optional status filtering."""
    query = select(Document)

    # Apply status filter if provided
    if status_filter:
        # Validate status value
        valid_statuses = [s.value for s in DocumentStatus]
        if status_filter.upper() not in valid_statuses:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status '{status_filter}'. "
                f"Valid values: {valid_statuses}",
            )
        query = query.where(Document.status == status_filter.upper())

    # Get total count
    count_query = select(func.count()).select_from(query.subquery())
    total = db.execute(count_query).scalar() or 0

    # Apply pagination
    query = (
        query
        .order_by(Document.created_at.desc())
        .offset((page - 1) * per_page)
        .limit(per_page)
    )
    documents = db.execute(query).scalars().all()

    return DocumentListResponse(
        documents=[DocumentResponse.model_validate(doc) for doc in documents],
        total=total,
        page=page,
        per_page=per_page,
    )


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    summary="Check document processing status",
    description="Lightweight endpoint for polling document processing progress.",
)
def get_document_status(
    document_id: str,
    db: Session = Depends(get_db),
) -> DocumentStatusResponse:
    """Quick status check — lighter than full document detail."""
    doc = db.execute(
        select(Document).where(Document.document_id == document_id)
    ).scalar_one_or_none()

    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )

    return DocumentStatusResponse(
        document_id=doc.document_id,
        status=doc.status,
        math_verified=doc.math_verified,
        confidence_score=doc.confidence_score,
        processing_time_ms=doc.processing_time_ms,
    )
