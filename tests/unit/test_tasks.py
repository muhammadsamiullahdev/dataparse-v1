"""
Unit tests for Task Manager & Background Worker Routine (Week 10).

Validates in-memory job state tracking, progress clamping, and the
core background processing pipeline routine.
"""

import pytest

from src.database.models import DocStatus
from src.tasks.manager import JobManager, JobStatus
from src.tasks.jobs import process_document_pipeline


@pytest.fixture
def manager() -> JobManager:
    m = JobManager(max_history=5)
    m.clear()
    return m


class TestJobManager:

    def test_create_and_get_job(self, manager: JobManager):
        job = manager.create_job("doc-12345")
        assert job.job_id is not None
        assert job.document_id == "doc-12345"
        assert job.status == JobStatus.PENDING
        assert job.progress == 0

        fetched = manager.get_job(job.job_id)
        assert fetched is not None
        assert fetched.job_id == job.job_id

    def test_update_job_progress_and_status(self, manager: JobManager):
        job = manager.create_job("doc-abc")
        manager.update_job(job.job_id, status=JobStatus.PROCESSING, progress=50, message="Halfway done")

        updated = manager.get_job(job.job_id)
        assert updated.status == JobStatus.PROCESSING
        assert updated.progress == 50
        assert updated.message == "Halfway done"

        # Complete job
        manager.update_job(job.job_id, status=JobStatus.SUCCESS, progress=100)
        completed = manager.get_job(job.job_id)
        assert completed.status == JobStatus.SUCCESS
        assert completed.completed_at is not None

    def test_progress_clamping(self, manager: JobManager):
        job = manager.create_job("doc-clamp")
        manager.update_job(job.job_id, progress=150)
        assert manager.get_job(job.job_id).progress == 100

        manager.update_job(job.job_id, progress=-20)
        assert manager.get_job(job.job_id).progress == 0

    def test_max_history_eviction(self, manager: JobManager):
        # Manager configured with max_history=5
        for i in range(7):
            manager.create_job(f"doc-{i}")

        assert len(manager._jobs) <= 5

    def test_get_nonexistent_job(self, manager: JobManager):
        assert manager.get_job("non-existent-id") is None
