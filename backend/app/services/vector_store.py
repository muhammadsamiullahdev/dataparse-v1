"""Vector store service — Qdrant-backed layout embedding storage.

Uses Qdrant in local file-based mode (no Docker/server needed) to store
and query layout embeddings for vendor template matching. When a document's
layout is similar to a previously-seen vendor, we can skip VLM and use
the fast-path heuristic extraction directly.

Embeddings are generated from OCR text using sentence-transformers.
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Config
QDRANT_PATH = os.getenv("QDRANT_PATH", "data/qdrant_store")
COLLECTION_NAME = "layout_embeddings"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384-dim, fast on CPU
EMBEDDING_DIM = 384
SIMILARITY_THRESHOLD = 0.85  # Above this → fast-path match

# Singleton instances
_embedding_model = None
_qdrant_client = None


@dataclass
class SimilarityResult:
    """Result of a layout similarity search."""
    vendor_id: str = ""
    vendor_name: str = ""
    score: float = 0.0
    is_match: bool = False  # score >= SIMILARITY_THRESHOLD


def _get_embedding_model():
    """Lazy-load the sentence-transformer embedding model."""
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}...")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Embedding model loaded.")
    return _embedding_model


def _get_qdrant():
    """Lazy-initialize the Qdrant client with local file storage."""
    global _qdrant_client
    if _qdrant_client is None:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        store_path = Path(QDRANT_PATH)
        store_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Initializing Qdrant at: {store_path}")
        _qdrant_client = QdrantClient(path=str(store_path))

        # Create collection if it doesn't exist
        collections = _qdrant_client.get_collections().collections
        collection_names = [c.name for c in collections]

        if COLLECTION_NAME not in collection_names:
            _qdrant_client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=EMBEDDING_DIM,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(f"Created Qdrant collection: {COLLECTION_NAME}")
        else:
            logger.info(f"Using existing collection: {COLLECTION_NAME}")

    return _qdrant_client


def generate_layout_text(ocr_regions: list[dict]) -> str:
    """Generate a text representation of a document's spatial layout.

    Combines OCR text with normalized spatial position to create a
    layout-aware text string for embedding. This captures both content
    and spatial structure.

    Args:
        ocr_regions: List of dicts with 'text' and 'bbox' [x0,y0,x1,y1] keys.

    Returns:
        Layout text string for embedding.
    """
    if not ocr_regions:
        return ""

    # Sort by reading order (top-to-bottom, left-to-right)
    sorted_regions = sorted(ocr_regions, key=lambda r: (r.get("bbox", [0, 0])[1], r.get("bbox", [0, 0])[0]))

    parts = []
    for region in sorted_regions:
        text = region.get("text", "").strip()
        bbox = region.get("bbox", [0, 0, 0, 0])
        if text and len(bbox) >= 4:
            # Include spatial position hints
            y_zone = "TOP" if bbox[1] < 333 else ("MID" if bbox[1] < 666 else "BOT")
            x_zone = "L" if bbox[0] < 333 else ("C" if bbox[0] < 666 else "R")
            parts.append(f"[{y_zone}-{x_zone}] {text}")

    return "\n".join(parts)


def generate_embedding(text: str) -> list[float]:
    """Generate a vector embedding from layout text.

    Args:
        text: Layout text from generate_layout_text().

    Returns:
        384-dimensional float vector.
    """
    model = _get_embedding_model()
    embedding = model.encode(text, show_progress_bar=False)
    return embedding.tolist()


def store_vendor_layout(
    vendor_id: str,
    vendor_name: str,
    document_id: str,
    embedding: list[float],
) -> str:
    """Store a vendor's layout embedding in the vector store.

    Args:
        vendor_id: UUID of the vendor
        vendor_name: Human-readable vendor name
        document_id: UUID of the source document
        embedding: 384-dim layout embedding vector

    Returns:
        Point ID (same as document_id for traceability)
    """
    from qdrant_client.models import PointStruct
    import uuid

    client = _get_qdrant()

    # Qdrant requires valid UUIDs for point IDs
    try:
        point_id = str(uuid.UUID(document_id))
    except ValueError:
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, document_id))

    point = PointStruct(
        id=point_id,
        vector=embedding,
        payload={
            "vendor_id": vendor_id,
            "vendor_name": vendor_name,
            "document_id": document_id,
        },
    )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[point],
    )

    logger.info(f"Stored layout embedding for vendor '{vendor_name}' (doc={document_id})")
    return document_id


def find_similar_layout(
    embedding: list[float],
    threshold: float = SIMILARITY_THRESHOLD,
) -> SimilarityResult:
    """Find the most similar vendor layout in the store.

    Args:
        embedding: Query embedding vector (384-dim)
        threshold: Minimum cosine similarity for a match

    Returns:
        SimilarityResult with best match info.
    """
    client = _get_qdrant()

    # Check if collection has any points
    collection_info = client.get_collection(COLLECTION_NAME)
    if collection_info.points_count == 0:
        return SimilarityResult()

    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=embedding,
        limit=1,
    )

    if not hits.points:
        return SimilarityResult()

    best = hits.points[0]
    score = best.score
    payload = best.payload or {}

    result = SimilarityResult(
        vendor_id=payload.get("vendor_id", ""),
        vendor_name=payload.get("vendor_name", ""),
        score=score,
        is_match=score >= threshold,
    )

    logger.info(
        f"Layout similarity: score={score:.3f}, "
        f"vendor='{result.vendor_name}', match={result.is_match}"
    )

    return result
