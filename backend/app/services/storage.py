"""File storage service — abstracts local filesystem storage with an interface
that can be swapped to MinIO/S3 in production."""

import hashlib
import os
import shutil
from pathlib import Path

import aiofiles

from backend.app.core.config import settings

# Allowed MIME types matching spec: PDF, PNG, JPEG, TIFF, WebP
ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/tiff",
    "image/webp",
}

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".webp"}


def get_upload_dir() -> Path:
    """Return the upload directory, creating it if needed."""
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def validate_file(file_name: str, content_type: str | None, file_size: int) -> list[str]:
    """Validate uploaded file against type, extension, and size constraints.

    Returns a list of error messages (empty if valid).
    """
    errors = []

    # Check extension
    ext = Path(file_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        errors.append(
            f"File extension '{ext}' not allowed. "
            f"Accepted: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )

    # Check content type (if provided by client)
    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        errors.append(
            f"Content type '{content_type}' not allowed. "
            f"Accepted: {', '.join(sorted(ALLOWED_CONTENT_TYPES))}"
        )

    # Check file size (spec: max 25 MB)
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if file_size > max_bytes:
        errors.append(
            f"File size ({file_size / 1024 / 1024:.1f} MB) exceeds "
            f"maximum of {settings.max_upload_size_mb} MB."
        )

    return errors


def compute_file_hash(file_bytes: bytes) -> str:
    """Compute SHA-256 hash for deduplication."""
    return hashlib.sha256(file_bytes).hexdigest()


async def save_file(file_bytes: bytes, file_name: str, document_id: str) -> str:
    """Save uploaded file to local storage.

    Files are stored as: <upload_dir>/<document_id>/<original_filename>
    This ensures unique paths even for duplicate filenames.

    Returns the relative file path from project root.
    """
    upload_dir = get_upload_dir()
    doc_dir = upload_dir / document_id
    doc_dir.mkdir(parents=True, exist_ok=True)

    file_path = doc_dir / file_name

    async with aiofiles.open(file_path, "wb") as f:
        await f.write(file_bytes)

    # Return path relative to project root for DB storage
    return str(file_path)


def delete_file(file_path: str) -> bool:
    """Delete a stored file and its parent directory if empty.

    Returns True if deletion was successful.
    """
    path = Path(file_path)
    if path.exists():
        path.unlink()
        # Clean up empty parent directory
        parent = path.parent
        if parent.exists() and not any(parent.iterdir()):
            parent.rmdir()
        return True
    return False
