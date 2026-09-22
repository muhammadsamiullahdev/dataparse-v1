# DataParse: Intelligent Receipt & Invoice Processor
## Technical Specification & Architecture Design (SmolDocling Hybrid Engine)

---

## 1. Project Title
**DataParse: Intelligent Receipt & Invoice Processor (SmolDocling Hybrid Engine)**

---

## 2. Problem Statement

In modern financial and accounting workflows, organizations process thousands of physical and digital documents—primarily invoices, receipts, purchase orders, and tax forms. This critical financial data remains trapped in static unstructured formats (scanned PDFs, smartphone photographs, digital raster images). 

### Key Operational Bottlenecks & Failure Modes:
1. **Manual Transcription Overhead & Error Rates:** Human operators manually re-key data into Enterprise Resource Planning (ERP) systems and accounting spreadsheets. This process consumes hundreds of labor hours monthly and introduces baseline human error rates between 3% and 5%.
2. **Spatial and Relational Destruction:** Traditional Optical Character Recognition (OCR) engines flatten multi-column document layouts into sequential text strings. This destroys the spatial relationships between table columns, causing line-item descriptions to misalign with quantities, unit prices, and tax rates.
3. **Brittle Rule-Based Parsing:** Hardcoded regular expressions (regex) and spatial coordinate templates fail immediately when vendors update their invoice layouts, shift table columns, or introduce new terminology.
4. **LLM Arithmetic Hallucinations:** While modern Vision-Language Models (VLMs) excel at semantic data extraction, they are probabilistic text generators rather than deterministic calculators. When processing complex invoices with background noise or irregular formatting, VLMs frequently hallucinate line-item totals or tax rounding. This leads to silent data corruption where individual line items do not sum to the invoice grand total—a fatal flaw in financial accounting.

---

## 3. Proposed Solution

**DataParse** implements a **Hybrid Lightweight Architecture** that merges localized document vision-language extraction, deterministic mathematical verification, and interactive spatial audit tooling. This eliminates the need for external, fragile OCR pipelines and heavy multi-billion-parameter LLMs while guaranteeing **99%+ financial data accuracy**.

### Core Architecture Pillars:
1. **Automated Image Preprocessing Layer:** Physical photographs and scans pass through an automated OpenCV preprocessing pipeline that deskews angles, removes background noise, and normalizes contrast before reaching the AI model.
2. **Direct Spatial-Semantic Extraction (SmolDocling Core):** Documents are processed directly by a fine-tuned, ultra-compact document vision-language model (**SmolDocling**, 256M parameters: 93M vision encoder + 135M language model). The model reads the preprocessed image in a single forward pass and outputs structured JSON containing merchant details, dates, currency, line items, and absolute bounding-box coordinates `[page_idx, x0, y0, x1, y1]`.
   * *Token Optimization Strategy:* To prevent context-window saturation and latency bloat, bounding boxes are extracted at the macro-field level (vendor name, invoice date, subtotal, grand total) and row level (full line-item rows), rather than word-by-word.
3. **Deterministic Financial Verification Layer (3-Way Math Enforcer):** AI-extracted numbers are stripped of floating-point representation inaccuracies and executed against a strict Python mathematical engine utilizing the exact `decimal` library. The engine enforces a strict **3-Way Financial Match**:
   $$\sum_{i=1}^{n} (	ext{Quantity}_i 	imes 	ext{UnitPrice}_i) == 	ext{Subtotal}$$
   $$	ext{Subtotal} + 	ext{Tax} + 	ext{Shipping} == 	ext{GrandTotal}$$
4. **Confidence & Arithmetic Routing:** The system enforces a fail-safe routing gate. Records that fail the deterministic mathematical check (discrepancy $> \$0.00$) or fall below model confidence thresholds ($< 0.85$) are automatically halted and routed to an audit queue. Mathematically verified, high-confidence records auto-pass directly to production databases.
5. **Spatial Traceability & HITL Audit Canvas:** Documents requiring review route to an interactive Human-In-The-Loop (HITL) interface built in Next.js. Extracted JSON form fields map directly to the original document's bounding boxes rendered on an HTML5 Canvas. Clicking a form field highlights the exact visual region on the document, enabling 1-click visual verification and rapid operator correction without manual re-typing.

---

## 4. Tech Stack

### Frontend & Human-In-The-Loop (HITL) Interface
* **Framework:** Next.js 14+ (React 19, TypeScript, App Router) for server-side rendering, static optimization, and modular component architecture.
* **UI Components & Styling:** Tailwind CSS, Shadcn/ui, and Lucide Icons for responsive, enterprise-grade data dashboards.
* **Document Canvas & Spatial Overlays:** HTML5 Canvas API and `react-pdf` for rendering multi-page PDFs and images while drawing interactive, scalable bounding-box highlights over extracted data fields.
* **State Management:** Zustand for lightweight, reactive state management during real-time line-item editing and instant total recalculation.
* **Data Fetching & Caching:** TanStack Query (React Query) for asynchronous state management, pagination, and optimistic UI updates.
* **Mobile Capture:** Native Browser API (`mediaDevices.getUserMedia`) for high-resolution document camera capture from mobile devices.

### AI Engine & Document Intelligence ("The Brain")
* **Vision-Language Model:** Fine-tuned **SmolDocling** (256M params) served via Hugging Face Transformers and PyTorch. Chosen for its exceptional latency-to-accuracy ratio (~0.35s per page on GPU) and minimal memory footprint (<500MB VRAM).
* **Image Preprocessing:** OpenCV for automated image deskewing, grayscale contrast normalization, adaptive thresholding, and morphological denoising.
* **Schema Enforcement & Output Parsing:** Pydantic V2 and `instructor` for strict JSON schema validation, ensuring the VLM's generated tokens strictly adhere to data definitions.

### Backend Infrastructure & Verification Engine
* **API Gateway & Core Services:** FastAPI (Python 3.11+) utilizing asynchronous endpoints (`asyncio`) for high-throughput, non-blocking document ingestion.
* **Distributed Task Queue:** Celery paired with Redis as the in-memory message broker to decouple GPU inference and mathematical verification from HTTP request lifecycles.
* **Mathematical Verification:** Python `decimal` module for exact fixed-point arithmetic, eliminating binary floating-point rounding errors common in standard floating-point operations.
* **Relational Database:** PostgreSQL 16+ configured with SQLAlchemy 2.0 ORM and Alembic for structured data storage, relationship management, and schema migrations.
* **Object Storage:** AWS S3 or self-hosted MinIO for secure persistence of raw uploaded images, processed document crops, and exported accounting payloads.

### DevOps, Serving & Observability
* **Containerization & Orchestration:** Docker & Docker Compose for standardized multi-service local development, testing, and deployment.
* **ML Model Serving:** vLLM or Hugging Face Text Generation Inference (TGI) optimized for small-footprint models with continuous batching.
* **Observability & Monitoring:** OpenTelemetry, Prometheus, and Grafana for latency tracking, GPU memory monitoring, token generation metrics, and automated failure alerting.

---

## 5. Requirements for Building the Project

### Hardware Requirements
* **Minimum Development Environment:**
  * CPU: 8 Cores (AMD Ryzen 7 or Intel Core i7)
  * RAM: 32 GB DDR4/DDR5 (Required for running PostgreSQL, Redis, FastAPI, and Next.js concurrently)
  * GPU: NVIDIA RTX 3090 (24 GB VRAM) or RTX 4080 (16 GB VRAM) for local fine-tuning of SmolDocling and rapid inference testing.
  * Storage: 512 GB NVMe SSD for dataset caching and Docker layer storage.
* **Recommended Production Infrastructure:**
  * Compute Node: AWS `g5.xlarge` (1x NVIDIA A10G 24GB VRAM, 4 vCPUs, 16 GB RAM) or equivalent dedicated GPU VPS for low-latency model serving.
  * Worker Nodes: 4x vCPU, 16 GB RAM for FastAPI application servers, Celery task workers, and database connections.

### Functional Requirements
* **Multi-Format Ingestion:** Accept single/multi-page PDFs, PNG, JPEG, TIFF, and WebP images up to 25 MB per file via drag-and-drop or mobile camera capture.
* **Spatial Traceability:** Every extracted data field (vendor name, invoice date, totals, line items) must persist normalized bounding-box coordinates `[page_idx, x0, y0, x1, y1]`.
* **Deterministic Math Enforcer:** Automatically compute line-item extensions and grand totals using exact arithmetic; reject any document where internal calculations differ from extracted totals by $> \$0.00$.
* **Interactive Audit Queue:** Provide a split-screen HITL dashboard where users can view flagged documents, click fields to highlight bounding boxes, edit text/numbers, and auto-recalculate totals.
* **Enterprise Exports:** Export validated records to schema-valid JSON, CSV, and Microsoft Excel (`.xlsx` with professional styling, auto-adjusting column widths, and embedded native Excel SUM formulas).

### Non-Functional Requirements
* **Processing Latency:** Target end-to-end processing latency of $< 3.0	ext{ seconds}$ per page on production GPU hardware from image upload to validated database persistence.
* **Throughput & Scalability:** The backend task queue must horizontally scale across multiple Celery workers to process up to 50,000 pages per day without API gateway timeouts.
* **Fail-Safe Reliability:** Zero silent error propagation. If a field cannot be extracted or mathematically reconciled, the system must explicitly flag the record for human review rather than guessing.
* **Data Security & Privacy:** All data in transit must be encrypted via TLS 1.3, and data at rest via AES-256. Zero external data transmission to third-party proprietary LLM APIs; all inference executes locally or on private cloud infrastructure.

### Data Requirements
* **Base Training/Evaluation Datasets:**
  * **CORD:** ~1,000 retail receipts with full line-item annotations and bounding boxes.
  * **SROIE:** 1,000 scanned documents with macro-field annotations (company, date, address, total).
* **Self-Collected Domain Dataset:** Curate and annotate a custom dataset of real-world invoices and receipts across diverse lighting conditions, camera angles, physical creases, and layout structures.
* **Synthetic Augmentation Pipeline:** Implement a programmatic augmentation pipeline applying random rotation ($\pm 15^\circ$), motion blur, brightness/contrast jitter, perspective warping, and synthetic shadow overlays to simulate harsh mobile camera captures.

### Tooling & Skill Requirements
* **Machine Learning & Python:** Advanced Python, PyTorch, Hugging Face Transformers, fine-tuning methodologies (LoRA/Full fine-tuning), and model evaluation metrics (Edit Distance, F1-score).
* **Full-Stack Web Development:** Next.js/React, TypeScript, Tailwind CSS, HTML5 Canvas manipulation, RESTful API design, and asynchronous Python (FastAPI/Celery).
* **Database & DevOps:** Relational schema design in PostgreSQL, SQL query optimization, Docker containerization, and basic Linux server administration.
* **Annotation Tooling:** Proficiency with Label Studio or Roboflow for bounding-box and key-value pair dataset curation.

---

## 6. Phases of Development

| Phase | Focus Area | Key Deliverables | Estimated Time |
| :--- | :--- | :--- | :--- |
| **Phase 1** | **Data Foundation & Preprocessing** | • Setup Docker Compose environment (PostgreSQL, Redis, MinIO, FastAPI).<br>• Implement OpenCV image preprocessing pipeline (deskew, denoise, contrast).<br>• Download CORD & SROIE datasets; collect and label self-sourced receipt images.<br>• Build synthetic image augmentation pipeline for mobile capture simulation. | Weeks 1–3 |
| **Phase 2** | **Model Fine-Tuning & Evaluation** | • Configure Hugging Face training script for SmolDocling (256M).<br>• Fine-tune model on combined dataset to output JSON schema + bounding boxes.<br>• Evaluate on held-out real photograph test set.<br>• Benchmark field-level accuracy and independently measure hallucination rates. | Weeks 4–6 |
| **Phase 3** | **Backend & Deterministic Engine** | • Implement FastAPI asynchronous upload and retrieval endpoints.<br>• Integrate Celery workers for non-blocking background model inference.<br>• Build Python `decimal` verification engine enforcing 3-Way Financial Match.<br>• Implement confidence and arithmetic routing logic to trigger audit states. | Weeks 7–9 |
| **Phase 4** | **Frontend HITL Canvas Dashboard** | • Build Next.js web application with drag-and-drop and camera capture UI.<br>• Develop split-screen audit interface (Canvas document viewer + editable form).<br>• Implement bidirectional highlighting (clicking form field highlights Canvas bbox).<br>• Connect Zustand state manager for instant line-item recalculation on edit. | Weeks 10–12 |
| **Phase 5** | **Integration, Testing & Exports** | • Wire Next.js frontend to FastAPI backend; conduct end-to-end testing.<br>• Develop professional `.xlsx` export builder using `openpyxl` with embedded SUM formulas.<br>• Implement CSV and JSON export utilities.<br>• Perform load testing, latency benchmarking, and error-handling refinement. | Weeks 13–15 |
| **Phase 6** | **Polish, Documentation & Deploy** | • Finalize Docker production container builds and CI/CD deployment scripts.<br>• Write comprehensive API documentation and developer setup guides.<br>• Deploy live demo on cloud infrastructure (e.g., AWS / Render / Vercel). | Week 16 |

---

## 7. Detail of the Goal We Are Trying to Achieve

### Primary Engineering Goal
Build an enterprise-grade, fail-safe document processing engine that converts noisy physical receipts and invoices into structured, mathematically flawless data with sub-3-second latency. The system must eliminate reliance on external proprietary LLM APIs by demonstrating how a specialized, ultra-compact vision-language model (SmolDocling), when paired with deterministic software engineering, outperforms generic multi-billion-parameter models in accuracy, cost, and reliability.

### Secondary Applied ML Goal
Demonstrate end-to-end applied machine learning engineering competency:
1. **Dataset Engineering:** Curating, cleaning, augmenting, and labeling a robust multimodal dataset that bridges synthetic scans and real-world mobile captures.
2. **Compact Model Specialization:** Fine-tuning a 256M-parameter model to perform complex spatial-semantic extraction previously assumed to require massive LLMs.
3. **Honest Metric Tracking:** Establishing evaluation harnesses that track field-level extraction accuracy and hallucination rates independently on real-world out-of-distribution test sets.
4. **Systems Resiliency:** Designing an architecture that acknowledges probabilistic AI failure modes and wraps them in deterministic verification and ergonomic human-in-the-loop tooling.

### Success Metrics (The 99/5/3 Target)
* **99%+ Mathematical Accuracy:** Zero exported records contain arithmetic discrepancies; line-item totals strictly reconcile with invoice grand totals.
* **< 5% Human Intervention Rate at Steady State:** Over 95% of standard domain invoices and receipts pass model confidence ($>0.85$) and mathematical verification ($==\$0.00$ discrepancy) automatically without human review.
* **< 3.0 Seconds Total Latency:** Processing time from file upload to database persistence averages under 3 seconds per page on standard GPU hardware.

---

## 8. Architecture & System Flow

### Processing Pipeline Diagram
```mermaid
graph TD
    A[Raw Document Upload / Camera Capture] --> B[OpenCV Preprocessing Engine<br>Deskew, Denoise, Contrast Normalize]
    B --> C[Fine-Tuned SmolDocling Inference<br>Direct Image-to-JSON + Bounding Boxes]
    C --> D[Pydantic Schema Validation<br>Structural JSON Check]
    D --> E[Deterministic Math Verification Engine<br>Exact Python Decimal Fixed-Point Arithmetic]
    
    E -->|Check 3-Way Math| F{Math Discrepancy == $0.00<br>AND Confidence >= 0.85?}
    
    F -->|YES (Auto-Accept)| G[Update Status: VERIFIED<br>Persist to PostgreSQL]
    F -->|NO (Route to Review)| H[Update Status: REQUIRES_AUDIT<br>Route to HITL Audit Queue]
    
    H --> I[Next.js Interactive Canvas UI<br>Render Image & Overlay Bounding Boxes]
    I -->|Operator 1-Click Visual Correction| J[Recalculate Totals & Verify]
    J --> G
    
    G --> K[Enterprise Export Engine<br>XLSX with Formulas / CSV / JSON]
```

---

### System Architecture & Component Interaction
```mermaid
flowchart LR
    subgraph Client [Frontend Layer]
        UI[Next.js 14 Web App]
        CANVAS[HTML5 Canvas Bounding Box Viewer]
    end

    subgraph Gateway [API & Queue Layer]
        API[FastAPI Gateway]
        REDIS[Redis Message Broker]
        CELERY[Celery Distributed Workers]
    end

    subgraph Intelligence [AI & Verification Engine]
        PRE[OpenCV Preprocessor]
        VLM[SmolDocling Model Server]
        MATH[Python Decimal Math Engine]
    end

    subgraph Storage [Persistence Layer]
        DB[(PostgreSQL Database)]
        S3[(AWS S3 / MinIO Storage)]
    end

    UI -->|Upload Image/PDF| API
    API -->|Save Raw File| S3
    API -->|Dispatch Job| REDIS
    REDIS --> CELERY
    CELERY --> PRE
    PRE -->|Normalized Image| VLM
    VLM -->|JSON + Bboxes| MATH
    MATH -->|Verification Result| DB
    UI -->|Poll Status / Fetch Audit Data| API
    API -->|Read Records| DB
    CANVAS -->|Bidirectional Highlight| UI
```

---

### Database Schema (PostgreSQL / SQLAlchemy)

```sql
-- Core Vendors Table
CREATE TABLE vendors (
    vendor_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(255) NOT NULL,
    tax_id VARCHAR(100),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Documents Table with Verification Metadata
CREATE TYPE doc_status AS ENUM ('PENDING', 'PROCESSING', 'VERIFIED', 'REQUIRES_AUDIT', 'REJECTED');

CREATE TABLE documents (
    document_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    vendor_id UUID REFERENCES vendors(vendor_id),
    file_name VARCHAR(255) NOT NULL,
    file_path VARCHAR(512) NOT NULL,
    status doc_status DEFAULT 'PENDING',
    confidence_score NUMERIC(4, 3),
    math_verified BOOLEAN DEFAULT FALSE,
    math_discrepancy NUMERIC(12, 4) DEFAULT 0.0000,
    invoice_number VARCHAR(100),
    invoice_date DATE,
    currency VARCHAR(10) DEFAULT 'USD',
    subtotal NUMERIC(12, 2),
    tax_amount NUMERIC(12, 2),
    shipping_amount NUMERIC(12, 2),
    grand_total NUMERIC(12, 2),
    processing_time_ms INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Line Items Table with Spatial Traceability (Normalized Bounding Boxes)
CREATE TABLE line_items (
    line_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID REFERENCES documents(document_id) ON DELETE CASCADE,
    line_number INTEGER NOT NULL,
    description TEXT NOT NULL,
    quantity NUMERIC(10, 3) NOT NULL,
    unit_price NUMERIC(12, 4) NOT NULL,
    total_price NUMERIC(12, 2) NOT NULL,
    confidence NUMERIC(4, 3),
    bbox_page_idx INTEGER DEFAULT 0,
    bbox_coordinates INTEGER[] NOT NULL -- Stored as [x0, y0, x1, y1] normalized to 1000x1000 grid
);

-- Audit Trail & Human Corrections Log
CREATE TABLE audit_logs (
    log_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID REFERENCES documents(document_id) ON DELETE CASCADE,
    operator_id VARCHAR(100) NOT NULL,
    field_modified VARCHAR(100) NOT NULL,
    old_value TEXT,
    new_value TEXT,
    modified_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
```

---

### Standardized JSON Schema Output Payload

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "DataParseVerifiedPayload",
  "type": "object",
  "properties": {
    "document_id": { "type": "string", "format": "uuid" },
    "status": { "type": "string", "enum": ["VERIFIED", "REQUIRES_AUDIT", "REJECTED"] },
    "processing_metadata": {
      "model_version": { "type": "string", "default": "smoldocling-256m-v1.2" },
      "latency_ms": { "type": "integer" },
      "math_verified": { "type": "boolean" },
      "discrepancy_amount": { "type": "number" }
    },
    "vendor": {
      "type": "object",
      "properties": {
        "name": { "type": "string" },
        "confidence": { "type": "number", "minimum": 0, "maximum": 1 },
        "bbox": { "$ref": "#/definitions/BoundingBox" }
      },
      "required": ["name", "confidence", "bbox"]
    },
    "invoice_details": {
      "type": "object",
      "properties": {
        "invoice_number": { "type": "string" },
        "date": { "type": "string", "format": "date" },
        "currency": { "type": "string", "default": "USD" },
        "bbox": { "$ref": "#/definitions/BoundingBox" }
      },
      "required": ["invoice_number", "date", "currency"]
    },
    "line_items": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "line_number": { "type": "integer" },
          "description": { "type": "string" },
          "quantity": { "type": "number" },
          "unit_price": { "type": "number" },
          "total_price": { "type": "number" },
          "confidence": { "type": "number" },
          "bbox": { "$ref": "#/definitions/BoundingBox" }
        },
        "required": ["line_number", "description", "quantity", "unit_price", "total_price", "bbox"]
      }
    },
    "financial_summary": {
      "type": "object",
      "properties": {
        "subtotal": { "type": "number" },
        "tax_amount": { "type": "number" },
        "shipping_amount": { "type": "number" },
        "grand_total": { "type": "number" },
        "confidence": { "type": "number" },
        "bbox": { "$ref": "#/definitions/BoundingBox" }
      },
      "required": ["subtotal", "tax_amount", "shipping_amount", "grand_total", "bbox"]
    }
  },
  "definitions": {
    "BoundingBox": {
      "type": "array",
      "description": "Normalized bounding box coordinates [page_idx, x0, y0, x1, y1] on a 1000x1000 grid.",
      "items": { "type": "integer", "minimum": 0, "maximum": 1000 },
      "minItems": 5,
      "maxItems": 5
    }
  },
  "required": ["document_id", "status", "processing_metadata", "vendor", "invoice_details", "line_items", "financial_summary"]
}
```
