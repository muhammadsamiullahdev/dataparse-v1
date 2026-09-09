"""File utility functions for validation, hashing, and path management."""

import hashlib
from pathlib import Path

# Allowed MIME types matching the spec's multi-format ingestion requirement
ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/tiff",
    "image/webp",
}

# Map content types to file extensions for consistent storage naming
CONTENT_TYPE_TO_EXT = {
    "application/pdf": ".pdf",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/tiff": ".tiff",
    "image/webp": ".webp",
}


def validate_file_type(content_type: str) -> bool:
    """Check if the uploaded file's MIME type is supported."""
    return content_type in ALLOWED_CONTENT_TYPES


def validate_file_size(size_bytes: int, max_mb: int = 25) -> bool:
    """Check if file size is within the allowed limit (default 25 MB per spec)."""
    return size_bytes <= max_mb * 1024 * 1024


def compute_file_hash(file_bytes: bytes) -> str:
    """Compute SHA-256 hash of file contents for deduplication."""
    return hashlib.sha256(file_bytes).hexdigest()


def get_safe_filename(original_name: str, file_hash: str) -> str:
    """Generate a collision-safe filename using the content hash.

    Format: {hash_prefix}_{original_stem}{ext}
    This preserves the original name for readability while ensuring uniqueness.
    """
    path = Path(original_name)
    stem = path.stem[:50]  # Truncate long filenames
    ext = path.suffix.lower()
    return f"{file_hash[:12]}_{stem}{ext}"
