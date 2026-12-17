"""
DataParse — In-Process Job Manager (Week 10)

Lightweight, thread-safe asynchronous job tracker for non-production development.
Enables immediate HTTP response with a job ID and background status polling
without requiring external infrastructure like Redis or Celery.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)


class JobStatus:
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class JobInfo:
    """State of an asynchronous background document processing job."""
    job_id: str
    document_id: str
    status: str = JobStatus.PENDING
    progress: int = 0  # 0 to 100 percentage
    message: str = "Job queued"
    error: Optional[str] = None
    created_at: datetime = field(default_factory=_now)
    completed_at: Optional[datetime] = None
    processing_time_ms: Optional[int] = None
    result: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "document_id": self.document_id,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "error": self.error,
            "created_at": self.created_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "processing_time_ms": self.processing_time_ms,
            "result": self.result,
        }


class JobManager:
    """Thread-safe in-memory registry of background jobs."""

    def __init__(self, max_history: int = 1000) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobInfo] = {}
        self._max_history = max_history

    def create_job(self, document_id: str) -> JobInfo:
        """Create and register a new job in PENDING state."""
        job_id = str(uuid.uuid4())
        job = JobInfo(job_id=job_id, document_id=document_id)
        with self._lock:
            # Maintain bounded history
            if len(self._jobs) >= self._max_history:
                oldest = min(self._jobs.values(), key=lambda j: j.created_at)
                del self._jobs[oldest.job_id]
            self._jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> Optional[JobInfo]:
        """Retrieve job status by ID."""
        with self._lock:
            return self._jobs.get(job_id)

    def update_job(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        progress: Optional[int] = None,
        message: Optional[str] = None,
        error: Optional[str] = None,
        processing_time_ms: Optional[int] = None,
        result: Optional[dict[str, Any]] = None,
    ) -> Optional[JobInfo]:
        """Update job progress and state."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None

            if status is not None:
                job.status = status
                if status in (JobStatus.SUCCESS, JobStatus.FAILED):
                    job.completed_at = _now()
            if progress is not None:
                job.progress = max(0, min(100, progress))
            if message is not None:
                job.message = message
            if error is not None:
                job.error = error
            if processing_time_ms is not None:
                job.processing_time_ms = processing_time_ms
            if result is not None:
                job.result = result

            return job

    def clear(self) -> None:
        """Clear all registered jobs (useful for testing)."""
        with self._lock:
            self._jobs.clear()


# Global singleton instance for application use
job_manager = JobManager()
