# DataParse — Project Progress Log

> **Last Updated:** 2026-09-19  
> **Current Phase:** Week 9 — Vector Store & Layout Embedding ✅ COMPLETE  
> **Current Step:** Ready for Week 10 — Template Caching Loop & Benchmark  
> **Total Hours Logged:** ~9 hrs

---

## Session History

### Session 1 — 2026-09-09
**Duration:** ~1 hr (planning + scaffolding)  
**What we did:**
- [x] Read and analyzed `DataParse_Project_Specification_gemini.md`
- [x] Created the complete 14-week part-time execution roadmap
- [x] Defined the full project directory structure (59 files across all modules)
- [x] Created all placeholder files and `__init__.py` modules
- [x] Created `.venv` with Python 3.11.15, upgraded pip to 26.2.1
- [x] Installed 47 packages: FastAPI 0.115.12, SQLAlchemy 2.0.41, Alembic 1.16.1, Celery 5.5.3, Pydantic 2.11.4, Redis 5.2.1, Uvicorn 0.34.3, pytest 8.4.1, httpx 0.28.1, aiofiles 24.1.0
- [x] Froze `requirements.txt` (47 pinned dependencies)
- [x] Created `pyproject.toml` (pytest + ruff config), `.gitignore`, `.env.example`, `.env`
- [x] Initialized git repo, first commit (59 files, 644 insertions)
- [x] Verified all core imports successful
- [x] Created this progress log (`PROJECT_PROGRESS.md`)

**Decisions made:**
- Using SQLite for local dev (PostgreSQL deferred to deployment)
- Using Gemini 2.5 Pro API for VLM slow path (no self-hosted Qwen2-VL — no NVIDIA GPU)
- Gemini API setup deferred to Week 8
- Node.js 18+ already installed (confirmed by user)
- Using sentence-transformers or LayoutLMv3 feature extractor for layout embeddings (CPU-friendly)
- Full HITL canvas editing, enterprise exports, Docker orchestration deferred to post-MVP
- Fixed redis version conflict: kombu caps redis at ≤5.2.1, so installed redis 5.2.1 (not 6.x)

**Blockers:** None  
**Next action:** Write SQLAlchemy 2.0 models — Vendor, Document, LineItem, AuditLog (Step 2.1)

### Session 2 — 2026-09-09
**Duration:** ~1 hr (models + migrations + schemas)  
**What we did:**
- [x] Created `backend/app/core/config.py` — pydantic-settings config with .env loading
- [x] Created `backend/app/core/database.py` — SQLAlchemy 2.0 engine, session factory, WAL mode for SQLite, `get_db` FastAPI dependency
- [x] Wrote all 4 ORM models matching spec schema:
  - `Vendor`: 5 columns (vendor_id, name, tax_id, template_vector_id, created_at)
  - `Document`: 19 columns (all financial fields as Decimal, file_hash for dedup, processing_path)
  - `LineItem`: 10 columns (bbox_coordinates as JSON for SQLite compat)
  - `AuditLog`: 7 columns (immutable correction trail)
- [x] Initialized Alembic with autogenerate wired to Base.metadata
- [x] Generated + applied initial migration (revision d28d89610977)
- [x] Verified all 4 tables created in SQLite with correct column counts
- [x] Created 7 Pydantic V2 schemas: VendorCreate, VendorResponse, DocumentUploadResponse, DocumentResponse, DocumentListResponse, DocumentStatusResponse, LineItemResponse
- [x] Verified schema validation with test data
- [x] Git commit: 17 files changed, 853 insertions

**Decisions made:**
- UUIDs stored as String(36) for SQLite compatibility (auto-migrates to PostgreSQL UUID type via Alembic)
- bbox_coordinates stored as JSON array instead of PostgreSQL INTEGER[] (SQLite compat)
- Added `file_hash` column (not in spec) for hash-based deduplication
- Added `processing_path` column to track FAST_PATH_TEMPLATE vs SLOW_PATH_VLM
- SQLite WAL mode enabled for better concurrent access

**Blockers:** None  
**Next action:** Build FastAPI upload endpoint with file validation (Step 3.1)

### Session 3 — 2026-09-10
**Duration:** ~1 hr (endpoints + storage + E2E tests)  
**What we did:**
- [x] Built `backend/app/services/storage.py` — file validation (type, extension, size), SHA-256 hashing, async file write, cleanup
- [x] Built `backend/app/api/v1/documents.py` — 4 endpoints:
  - `POST /api/v1/documents/upload` — validates, deduplicates (409), stores file, creates PENDING record
  - `GET /api/v1/documents/{id}` — full detail with nested vendor/line_items/audit_logs
  - `GET /api/v1/documents` — paginated list with optional status filter
  - `GET /api/v1/documents/{id}/status` — lightweight polling endpoint
- [x] Built `backend/app/main.py` — FastAPI app with CORS, router mounting, health check
- [x] Ran 7 E2E curl tests — all passing:
  - Upload → 201 with document_id
  - Duplicate upload → 409 with existing_document_id
  - Invalid file type → 422 with error list
  - List documents → paginated response
  - Get document by ID → full detail
  - Status check → lightweight response
  - Non-existent ID → 404
- [x] Git commit: 6 files changed, 221 insertions

**Decisions made:**
- Files stored at `data/uploads/<document_id>/<filename>` for unique paths
- File hash stored in DB with unique index for dedup
- Swagger docs auto-available at `/docs` and `/redoc`

**Blockers:** None  
**Next action:** Set up Redis + Celery task queue (Step 4.1)

### Session 4 — 2026-09-10
**Duration:** ~1 hr (Redis + Celery + async pipeline)  
**What we did:**
- [x] Installed Redis 8.10.1 via `brew install redis`
- [x] Created `backend/app/core/celery_app.py` — Celery app with Redis broker/backend
- [x] Created `backend/app/tasks/process_document.py` — 4-phase pipeline skeleton:
  - Phase 1: OCR extraction (placeholder)
  - Phase 2: Layout embedding + routing (placeholder)
  - Phase 3: Data extraction (placeholder)
  - Phase 4: Financial verification (placeholder)
- [x] Wired task dispatch into upload endpoint (`process_document.delay(doc_id)`)
- [x] Fixed task registration: autodiscover_tasks doesn't work without Django — used explicit `include=[]` in Celery constructor
- [x] E2E tested: upload → Celery picks up → PENDING → PROCESSING → VERIFIED in 533ms
- [x] Git commit: 7 files changed, 195 insertions

**Decisions made:**
- Celery `include` over `autodiscover_tasks` (non-Django project)
- `task_acks_late=True` for crash resilience
- `worker_prefetch_multiplier=1` for heavy ML tasks (one at a time)
- 3 retries with 30s delay on failure

**Blockers:** None  
**Next action:** Download SROIE + CORD datasets (Step 5.1)

### Session 5 — 2026-09-13
**Duration:** ~1 hr (datasets + PaddleOCR + pipeline integration)  
**What we did:**
- [x] Wrote `scripts/download_datasets.py` — downloads from Hugging Face
- [x] Downloaded SROIE dataset: 987 images + 987 annotations (845.5 MB)
- [x] Downloaded CORD v2 subset: 300 images + 300 annotations (478.7 MB)
- [x] Installed PaddleOCR 3.7.0 + PaddlePaddle 3.3.1 for M1 CPU
- [x] Discovered PaddleOCR 3.7 API changes: `predict()` replaces `ocr()`, no `use_gpu`/`show_log` params
- [x] Created `backend/app/services/ocr_engine.py`:
  - Singleton PaddleOCR instance (model loading is expensive)
  - `extract_text_and_bboxes()` → structured `OCRResult` dataclass
  - Bbox normalization to 1000×1000 grid (spec requirement)
  - Reading-order sorted regions (top-to-bottom, left-to-right)
- [x] Wired real OCR into Celery task (replaced Phase 1 placeholder)
- [x] E2E verified on SROIE receipt: 44 regions, 97.5% avg confidence, 13.6s processing
- [x] Git commit: 10 files changed, 398 insertions

**Decisions made:**
- PaddleOCR 3.7.0 `predict()` API (not deprecated `ocr()`)
- Singleton pattern for OCR instance to avoid reloading 5 model files per task
- OCR confidence stored as document-level `confidence_score`
- Datasets excluded from git via `.gitignore`

**Blockers:** None  
**Next action:** Build spatial layout parser for table/line-item detection (Step 6.1)

### Session 6 — 2026-09-16
**Duration:** ~1 hr (layout parser + extractor + DB integration)  
**What we did:**
- [x] Created `backend/app/services/layout_parser.py`:
  - Merges OCR regions into text blocks by y-proximity
  - 5 semantic zones: HEADER, META, LINE_ITEMS, TOTALS, FOOTER
  - Keyword matching + positional heuristics + contiguous zone propagation
- [x] Created `backend/app/services/extractor.py`:
  - Vendor name/address/tax ID from HEADER zone
  - Invoice number via regex, date parsing (3 format families)
  - Line item detection: qty × price pattern matching
  - Financial totals: subtotal/tax/grand_total from TOTALS zone
- [x] Wired into Celery task: OCR → layout → extraction → DB persistence
  - Auto-creates Vendor records, saves invoice fields + line items
- [x] Fixed `bbox_coordinates` serialization bug: Pydantic field_validator for JSON string → list[int]
- [x] E2E verified: SROIE receipt → vendor, date=2019-01-15, total=193.00, 3 line items in API response
- [x] Git commit: 7 files changed, 701 insertions

**Decisions made:**
- Keyword-based zone classification (no ML needed for MVP)
- Position-based refinement: top 20% = HEADER, top 35% = META, bottom 15% = FOOTER
- Contiguous zone propagation for blocks between LINE_ITEMS zones
- Vendor auto-creation (upsert by name)

**Blockers:** None  
**Next action:** Build 3-Way Financial Math Verification engine (Step 7.1)

### Session 7 — 2026-09-17
**Duration:** ~1 hr (math engine + tests + integration)  
**What we did:**
- [x] Created `backend/app/services/math_engine.py`:
  - 3-Way verification using `decimal.Decimal` (no floating-point errors)
  - Check 1: Line item (qty × unit_price ≈ total_price)
  - Check 2: Subtotal (Σ line_totals ≈ subtotal)
  - Check 3: Grand total (subtotal + tax + shipping ≈ grand_total)
  - ±0.02 tolerance for receipt rounding
  - Confidence scoring: passed_checks / total_checks
- [x] Created `tests/test_math_engine.py`: 21 unit tests, all passing
- [x] Wired into Celery task Phase 4:
  - VERIFIED when all checks pass
  - REQUIRES_AUDIT when any check fails
- [x] E2E verified: receipt correctly flagged as REQUIRES_AUDIT (0.60)
  because OCR noise in line items (qty=111 vs qty=1)
- [x] Git commit: 6 files changed, 594 insertions

**Decisions made:**
- `decimal.Decimal` for all financial arithmetic (avoids FP errors)
- ±0.02 tolerance covers common receipt rounding differences
- REQUIRES_AUDIT is correct behavior for noisy OCR line items
- Confidence = pass_ratio (e.g., 3/5 = 0.60)

**Blockers:** None  
**Next action:** Gemini API + VLM slow-path extraction (Step 8.1)

### Session 8 — 2026-09-17
**Duration:** ~1 hr (VLM client + routing + testing)  
**What we did:**
- [x] Installed `google-genai` 2.24.0 SDK
- [x] Created `backend/app/services/vlm_client.py`:
  - Sends images to Gemini with structured extraction prompt
  - Returns `VLMExtractionResult` (vendor, items, totals)
  - Graceful error when `GEMINI_API_KEY` not set
- [x] Wired VLM into Celery task as Phase 2b fallback:
  - `FAST_PATH_HEURISTIC` runs first (no API needed)
  - If weak results + API key → `SLOW_PATH_VLM` override
  - `processing_path` field reflects which path was used
- [x] E2E verified: pipeline uses FAST_PATH_HEURISTIC without API key
- [x] Git commit: 6 files changed, 308 insertions

**Decisions made:**
- Gemini 2.5 Flash as default model (fast + cheap for receipts)
- VLM triggers only when heuristic is weak (no vendor OR no total OR <3 fields)
- VLM overrides heuristic data but keeps OCR bboxes
- Pipeline works fully without GEMINI_API_KEY (heuristic-only mode)

**Blockers:** None  
**Next action:** Qdrant vector store + layout embeddings (Step 9.1)

### Session 9 — 2026-09-19
**Duration:** ~1 hr (vector store + embeddings + template cache)  
**What we did:**
- [x] Installed `qdrant-client` + `sentence-transformers` (all-MiniLM-L6-v2)
- [x] Created `backend/app/services/vector_store.py`:
  - Qdrant local file mode (no Docker needed)
  - Layout text with spatial zone prefixes: `[TOP-L]`, `[MID-C]`, `[BOT-R]`
  - 384-dim embeddings via sentence-transformers
  - Cosine similarity with 0.85 threshold
- [x] Created `backend/app/services/template_cache.py`:
  - `match_template()` → routing decision (FAST/SLOW path)
  - `learn_template()` → store successful extractions
- [x] Verified: same-layout=1.0 (match), diff-layout=0.4 (no match)
- [x] Git commit: vector store + template cache

**Decisions made:**
- `all-MiniLM-L6-v2` (384-dim, fast on M1 CPU, ~90MB)
- Qdrant local file mode avoids Docker dependency
- Spatial zone prefixes capture document structure in text
- 0.85 cosine threshold separates same vs different vendors cleanly

**Blockers:** None  
**Next action:** Wire template cache into pipeline + benchmark (Step 10.1)

---

## Completed Steps

| Week | Step | Description | Status | Date |
|------|------|-------------|--------|------|
| 1 | 1.1 | Create project directory tree | ✅ Done | 2026-09-09 |
| 1 | 1.2 | Create `.venv`, install core deps | ✅ Done | 2026-09-09 |
| 1 | 1.3 | `pyproject.toml`, `.gitignore`, git init | ✅ Done | 2026-09-09 |
| 2 | 2.1 | SQLAlchemy models | ✅ Done | 2026-09-09 |
| 2 | 2.2 | Alembic config + initial migration | ✅ Done | 2026-09-09 |
| 2 | 2.3 | Pydantic V2 schemas | ✅ Done | 2026-09-09 |
| 3 | 3.1 | Document upload endpoint | ✅ Done | 2026-09-10 |
| 3 | 3.2 | Local file storage adapter | ✅ Done | 2026-09-10 |
| 3 | 3.3 | GET endpoints (detail + list) | ✅ Done | 2026-09-10 |
| 3 | 3.4 | End-to-end upload verification | ✅ Done | 2026-09-10 |
| 4 | 4.1 | Redis + Celery setup | ✅ Done | 2026-09-10 |
| 4 | 4.2 | `process_document` task skeleton | ✅ Done | 2026-09-10 |
| 4 | 4.3 | Status polling/WebSocket endpoint | ✅ Done | 2026-09-10 |
| 5 | 5.1 | Download SROIE + CORD datasets | ✅ Done | 2026-09-13 |
| 5 | 5.2 | PaddleOCR M1 setup + test | ✅ Done | 2026-09-13 |
| 5 | 5.3 | Wire OCR into Celery task | ✅ Done | 2026-09-13 |
| 6 | 6.1 | Spatial layout data model | ✅ Done | 2026-09-16 |
| 6 | 6.2 | Table detection heuristics | ✅ Done | 2026-09-16 |
| 6 | 6.3 | JSON extraction pipeline | ✅ Done | 2026-09-16 |
| 7 | 7.1 | 3-Way Financial Match engine | ✅ Done | 2026-09-17 |
| 7 | 7.2 | Confidence routing logic | ✅ Done | 2026-09-17 |
| 7 | 7.3 | Math engine unit tests | ✅ Done | 2026-09-17 |
| 8 | 8.1 | Gemini API + instructor setup | ✅ Done | 2026-09-17 |
| 8 | 8.2 | Slow-path extraction pipeline | ✅ Done | 2026-09-17 |
| 8 | 8.3 | Wire VLM into Celery routing | ✅ Done | 2026-09-17 |
| 9 | 9.1 | Qdrant setup | ✅ Done | 2026-09-19 |
| 9 | 9.2 | Layout embedding generation | ✅ Done | 2026-09-19 |
| 9 | 9.3 | Similarity routing implementation | ✅ Done | 2026-09-19 |
| 10 | 10.1 | Template caching loop | ⬜ Not started | — |
| 10 | 10.2 | Error handling + retries | ⬜ Not started | — |
| 10 | 10.3 | Pipeline benchmark (50 receipts) | ⬜ Not started | — |
| 11 | 11.1 | Next.js 14 scaffold | ⬜ Not started | — |
| 11 | 11.2 | Upload page with dropzone | ⬜ Not started | — |
| 11 | 11.3 | Document list/dashboard | ⬜ Not started | — |
| 12 | 12.1 | Split-screen document viewer | ⬜ Not started | — |
| 12 | 12.2 | Bounding box overlays | ⬜ Not started | — |
| 12 | 12.3 | Financial summary display | ⬜ Not started | — |
| 13 | 13.1 | JSON/CSV export endpoints | ⬜ Not started | — |
| 13 | 13.2 | Excel export with openpyxl | ⬜ Not started | — |
| 13 | 13.3 | End-to-end integration test | ⬜ Not started | — |
| 14 | 14.1 | Full benchmark on SROIE + CORD | ⬜ Not started | — |
| 14 | 14.2 | API documentation | ⬜ Not started | — |
| 14 | 14.3 | Demo script/walkthrough | ⬜ Not started | — |
| 14 | 14.4 | Final cleanup + README | ⬜ Not started | — |

---

## Datasets

| Dataset | Size | Location | Status |
|---------|------|----------|--------|
| SROIE (ICDAR 2019) | ~1,000 receipt images | `data/datasets/sroie/` | ⬜ Not downloaded |
| CORD v2 (Naver CLOVA) | ~11,000 receipt images | `data/datasets/cord/` | ⬜ Not downloaded |

---

## Environment

| Component | Status | Notes |
|-----------|--------|-------|
| Python 3.11+ | ⬜ TBD | Check with `python3 --version` |
| `.venv` virtual environment | ⬜ Not created | — |
| Core Python dependencies | ⬜ Not installed | — |
| Redis | ⬜ Not installed | Needed for Week 4 |
| Node.js 18+ | ⬜ TBD | Needed for Week 11 |
| Qdrant | ⬜ Not installed | Needed for Week 9 |

---

## Key Architecture Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Dev database | SQLite | Avoid Docker/PostgreSQL setup; swap via Alembic later |
| VLM path | Gemini 2.5 Pro API | No NVIDIA GPU available; API-based inference |
| Layout embeddings | sentence-transformers / LayoutLMv3 (CPU) | M1 CPU-compatible; GPU optional |
| File storage (dev) | Local filesystem | MinIO/S3 adapter interface for prod swap |
| Self-hosted Qwen2-VL | Deferred (post-MVP) | Requires NVIDIA GPU |
| HITL bbox editing | Deferred (post-MVP) | Read-only bbox overlay in MVP |

---

## Blockers & Issues

| # | Issue | Status | Resolution |
|---|-------|--------|------------|
| — | None yet | — | — |
