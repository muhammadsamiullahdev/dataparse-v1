"""Local filesystem storage adapter.

Implements the same interface that a future S3/MinIO adapter would use,
so swapping to cloud storage only requires changing the adapter — no
endpoint code changes needed.
"""

import aiofiles
from pathlib import Path

from backend.app.core.config import settings


class LocalStorageAdapter:
    """Store and retrieve files on the local filesystem.

    Files are organized by date prefix for manageable directory sizes:
        data/uploads/{YYYY-MM}/{hash_filename}
    """

    def __init__(self, base_dir: str | None = None):
        self.base_dir = Path(base_dir or settings.upload_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    async def save(self, filename: str, content: bytes) -> str:
        """Save file bytes to disk and return the relative storage path.

        Args:
            filename: The safe filename (from file_utils.get_safe_filename)
            content: Raw file bytes

        Returns:
            Relative path string from project root (e.g., "data/uploads/invoice.pdf")
        """
        file_path = self.base_dir / filename
        async with aiofiles.open(file_path, "wb") as f:
            await f.write(content)
        return str(file_path)

    async def read(self, file_path: str) -> bytes:
        """Read file bytes from a stored path."""
        async with aiofiles.open(file_path, "rb") as f:
            return await f.read()

    def exists(self, file_path: str) -> bool:
        """Check if a file exists at the given path."""
        return Path(file_path).exists()

    def delete(self, file_path: str) -> bool:
        """Delete a file. Returns True if deleted, False if not found."""
        path = Path(file_path)
        if path.exists():
            path.unlink()
            return True
        return False


# Singleton instance
storage = LocalStorageAdapter()
