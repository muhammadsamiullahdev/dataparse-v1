# DataParse Engineering Progress & Applied Research Log

**Project:** DataParse — Intelligent Receipt & Invoice Processor  
**Architecture:** Two-Stage Decoupled Perception & Cognition Engine (RapidOCR DBNet/SVTR + Fine-Tuned Qwen2.5-1.5B QLoRA + Spatial Coordinate Alignment + Deterministic 3-Way Math Verification)  
**Repository:** `.`  
**Status:** Web stack and first React Native simulator builds completed — **158/158** Backend Tests Passing, **0** Frontend TypeScript Errors

---

## 1. Executive Summary: Architectural Evolution

Early iterations explored single-stage compact Vision-Language Models (SmolDocling / Granite-Docling 256M) for end-to-end receipt-image-to-JSON extraction. Empirical testing on real smartphone camera captures revealed three structural bottlenecks:
1. **Conflation of Perception & Cognition:** Compact VLMs distribute limited parameter capacity across pixel-level OCR detection, layout segmentation, and structured JSON generation in one pass.
2. **Vision Patch Downsampling:** High-resolution receipt images downsampled into coarse vision patches lose decimal points (`.` vs `,`) and low-contrast thermal receipt characters.
3. **Bounding-Box Drift & Token Bloat:** Generating 5-token bounding boxes `[page, x0, y0, x1, y1]` inline inside autoregressive JSON saturates context windows and degrades syntax validity.

### The Two-Stage Decoupled Pipeline
DataParse resolves these bottlenecks by cleanly separating **Visual Perception** from **Semantic Cognition**:
1. **Preprocessing (`src/preprocessing/pipeline.py`):** OpenCV deskewing, CLAHE contrast normalization, and denoising.
2. **Stage 1 — Visual Perception (`src/ocr/deep_ocr.py`):** `rapidocr_onnxruntime` (DBNet + SVTR) extracts high-resolution text tokens and normalizes them onto a `1000x1000` coordinate grid in reading order.
3. **Stage 1.5 — Tabular Line-Item & Financial Calibration (`src/ocr/deep_ocr.py`):** Dynamic perspective tilt compensation ($\Delta y$), 10–14 digit UPC barcode stripping, OCR typo normalization (`0` $\rightarrow$ `O`), and ground-truth `SUBTOTAL`/`TAX`/`TOTAL` token calibration.
4. **Stage 2 — Semantic Cognition (`src/model/llm_extractor.py`):** Fine-tuned `Qwen/Qwen2.5-1.5B-Instruct` (4-bit QLoRA) consumes numbered reading-order text lines (`L01: ...`) and outputs strictly validated JSON.
5. **Stage 3 — Spatial Coordinate Alignment (`src/ocr/coordinate_aligner.py`):** Maps semantic JSON entities back to RapidOCR's physical `1000x1000` bounding boxes for 1-click visual verification.
6. **Stage 4 — Deterministic 3-Way Math Enforcer (`src/verification/math_engine.py`, `router.py`):** Python `decimal` fixed-point arithmetic enforces exact reconciliation ($\sum (\text{qty} \times \text{unit\_price}) == \text{subtotal}$ and $\text{subtotal} - \text{discount} + \text{tax} + \text{shipping} + \text{tip} == \text{grand\_total}$).

---

## 2. Development Phases & Milestones

### Phase 1: Data Foundation & Preprocessing
- Consolidated **1,421 training**, **100 validation**, and **447 test** samples from CORD and SROIE into ChatML format (`data/llm_dataset/`).
- Implemented OpenCV preprocessing (`deskew`, `CLAHE`, `denoise`, `resize_image`) and synthetic camera augmentations (`src/preprocessing/augmentation.py`).

### Phase 2: Qwen2.5-1.5B-Instruct QLoRA Fine-Tuning
- Fine-tuned `Qwen/Qwen2.5-1.5B-Instruct` with 4-bit NF4 QLoRA ($r=16$, $\alpha=32$, dropout $0.05$) for 3 epochs (267 optimization steps) via `scripts/train_qwen_molab.py`.
- **Recorded Metrics (`models/qwen2.5-receipt-adapter/thesis_training_metrics.json`):**
  - Final Training Loss: **0.3552**
  - Final Validation Loss: **0.2321**
  - Unseen Test JSON Syntax Validity: **100.0%**
  - Exported LoRA adapter weights (`models/qwen2.5-receipt-adapter/adapter_model.safetensors`) and convergence plot (`loss_curve.png`).

### Phase 3: Decoupled Backend, Verification & Exports
- Built FastAPI REST API (`src/api/main.py`, `routes.py`, `schemas.py`) with SQLAlchemy 2.0 ORM (`src/database/models.py`, `crud.py`, `session.py`) and Alembic migrations (`alembic/`).
- Implemented in-process asynchronous job tracking (`src/tasks/manager.py`, `jobs.py`) and Celery task wrapper (`src/tasks/celery_app.py`).
- Built enterprise exporters (`src/export/excel_export.py` with native `=SUM(...)` formulas, `csv_export.py`, `json_export.py`).
- Removed legacy Granite-Docling VLM code and unused archives, updating `src/config.py` and `src/export/json_export.py` to `Qwen/Qwen2.5-1.5B-Instruct`.

### Phase 4: Next.js 16 HITL Audit Canvas Frontend
- Built the Next.js (`App Router`, `Turbopack`, `TypeScript`, `Tailwind CSS v4`, `Zustand`) dashboard and split-screen audit interface (`frontend/src/components/views/DashboardView.tsx`, `AuditView.tsx`).
- Implemented interactive HTML5 Canvas bounding-box viewer (`frontend/src/components/canvas/DocumentCanvas.tsx`) with zoom, pan, hover tooltips, and bidirectional field highlighting.
- Added resilient background job polling, live 3-way math checks, and batch export controls.

### Phase 5: Tabular Reconciliation, Reliability & Security Hardening
- **Tabular & Financial Calibration:** Solved SROIE single-total bias (`_is_placeholder_line_items`), perspective tilt misalignment ($\Delta y$), UPC barcode fusion (`OS IM0RG6031200021270F` $\rightarrow$ `OS IMORG`), and `SUBTOTAL`/`TAX` calibration (`$0.00` discrepancy on real Walmart and Tesco camera receipts).
- **Environment & Launcher (`run.sh`):** Configured unified 1-command launcher with `pyenv` Python `3.11.15`, port conflict cleanup, direct `uvicorn` PID tracking, fail-fast health checks, and offline-first HuggingFace cache loading (`local_files_only=True`).
- **Audit Persistence & UI Fixes:**
  - Added `PUT /api/v1/documents/{document_id}/line-items` to persist edited, added, and deleted line items before backend reverification.
  - Fixed null field serialization (`"None"` string prevention in `crud.py`), `health_check` `model_loaded` flag (`app.state.llm_extractor`), `AuditHistorySheet` `modified_at` timestamp, `DocumentCanvas` scaled pointer coordinates, conditional `"Backend not connected"` sidebar indicator, and uniform Batch Export button sizing.
- **Next.js Security Upgrade:** Upgraded `next` and `eslint-config-next` from `16.4.2` to `16.5.0` (0 production vulnerabilities via `npm audit --omit=dev`).

---

## 3. Verification Status

| Check | Command | Result |
| :--- | :--- | :--- |
| **Backend Unit & Integration Suite** | `.venv/bin/pytest tests/ -q` | **158 passed** |
| **Frontend TypeScript Check** | `frontend/node_modules/.bin/tsc -p frontend/tsconfig.json --noEmit` | **0 errors** |
| **Next.js Production Build** | `npm --prefix frontend run build` | **Passed** (`Next.js 16.5.0`) |
| **Web Full-Stack Live Launch** | `./run.sh` | **Healthy** (`model_loaded: true` on `mps`, HTTP 200 on `:3000` & `:8000`) |
| **Full Web + Mobile Launch** | `./run.sh` | **Verified**: backend healthy, Next.js HTTP 200, Expo Metro running, iPhone 17 and Android API 37 booted with DataParse dashboard visible |

### Phase 6: React Native iOS & Android Client
- Added an Expo / React Native client in `mobile/` that mirrors the Next.js dashboard and audit workflows and connects to the existing FastAPI API. It includes document listing/filtering, image/PDF upload, camera and photo library access, job polling, audit edits, line-item reconciliation, re-verification, history, exports, and persistent light/dark theme selection.
- Updated the unified launcher so `./run.sh` starts the backend, Next.js frontend, iOS Simulator, Android Emulator, and mobile Expo Metro server together. Use `./run.sh --web-only`, `./run.sh --ios-only`, or `./run.sh --android-only` to limit which clients are launched. Simulator defaults are iPhone 17 and `Medium_Phone_API_37.0`; override them with `IOS_SIMULATOR_NAME` and `ANDROID_AVD_NAME`. Metro uses LAN binding so both the iOS host simulator and Android's `10.0.2.2` host gateway can reach the bundle. Mobile logs go to `storage/mobile.log`; iOS native build output goes to `storage/ios-build.log`.
- Resolved simulator startup failures: Xcode 27 uses Device Hub rather than the old `Simulator.app`, so iOS now builds with `xcodebuild` and installs/launches with `simctl`. Android's first launch could not reach a localhost-only Metro server; Expo now binds Metro in LAN mode and the Android emulator loads the JS bundle from the shared server.
- Hardened Android AVD discovery for launcher environments by exporting the selected Android SDK, Android user home, and AVD home explicitly, preferring the AVD directory configured by Android Studio. Removed the check's dependency on `rg` because plain Terminal sessions may not have ripgrep on `PATH`; standard `grep` now validates names, and AVD list output is normalized. If discovery fails, `run.sh` prints the SDK/AVD paths and emulator-reported AVD list. Re-ran the full launcher successfully after this change.
- Local API defaults are `http://127.0.0.1:8000` for iOS Simulator and `http://10.0.2.2:8000` for Android Emulator. Android Metro traffic is forwarded with `adb reverse`.
- **Build verification:** iOS Simulator build, install, and launch passed on iPhone 17 (iOS 27.2); Android debug build, install, and launch passed on `Medium_Phone_API_37.0` (API 37). Android dashboard showed the live backend documents and metrics.
- **Mobile checks:** `npm --prefix mobile run typecheck` passed; `npx expo install --check` reported dependencies up to date.
- Native builds emitted non-fatal upstream deprecation and manifest warnings. PDF upload works; PDF page preview is not yet implemented in the mobile audit screen. The mobile app has not had a production signing/distribution build yet.
