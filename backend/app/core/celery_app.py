"""Celery application configuration.

Uses Redis as both broker and result backend.
Workers process document ingestion tasks asynchronously.
"""

from celery import Celery

from backend.app.core.config import settings

celery_app = Celery(
    "dataparse",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["backend.app.tasks.process_document"],
)

celery_app.conf.update(
    # Serialization
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",

    # Timezone
    timezone="UTC",
    enable_utc=True,

    # Task behavior
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,

    # Result expiry
    result_expires=3600,
)
