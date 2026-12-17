"""
DataParse — Celery Distributed Task Worker Configuration (Week 10)

Provides a standard Celery task interface for distributed background processing
when Redis/RabbitMQ message brokers are available.

Usage:
    celery -A src.tasks.celery_app worker --loglevel=info
"""

from __future__ import annotations

import os
from typing import Any, Optional

from celery import Celery

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "dataparse",
    broker=REDIS_URL,
    backend=REDIS_URL,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
)


@celery_app.task(bind=True, name="process_document_celery_task")
def process_document_celery_task(
    self,
    job_id: str,
    document_id: str,
    file_path: str,
    mock: bool = False,
    preprocess: bool = True,
) -> dict[str, Any]:
    """Celery worker task that invokes the shared processing pipeline."""
    from src.tasks.jobs import process_document_pipeline

    return process_document_pipeline(
        job_id=job_id,
        document_id=document_id,
        file_path=file_path,
        mock=mock,
        preprocess=preprocess,
    )
