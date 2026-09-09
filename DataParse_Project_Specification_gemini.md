# Project Specification: DataParse
## Intelligent Receipt & Invoice Processor

---

## 1. Project Title
**DataParse: Intelligent Receipt & Invoice Processor**

---

## 2. Problem Statement
In modern financial workflows, businesses and individuals process thousands of unstructured and semi-structured physical documents—primarily invoices, receipts, purchase orders, and tax forms. This critical financial data is trapped in static image formats (scanned PDFs, smartphone photos, digital raster images). 

### Key Operational Bottlenecks:
* **Manual Transcription Overhead:** Human operators manually re-key data into Enterprise Resource Planning (ERP) systems and spreadsheets, consuming hundreds of labor hours monthly and introducing human error rates between 3% and 5%.
* **Spatial and Relational Complexity:** Traditional Optical Character Recognition (OCR) engines flatten document layouts into sequential text strings. This destroys the spatial relationships between table columns, causing line-item descriptions to misalign with quantities, unit prices, and tax rates.
* **Brittle Rule-Based Parsing:** Hardcoded regular expressions (regex) and spatial template rules fail immediately when vendors update their invoice layouts, shift table columns, or introduce new terminology.
* **LLM Arithmetic Hallucinations:** While modern Vision-Language Models (VLMs) excel at semantic extraction, they are probabilistic text generators rather than deterministic calculators. When processing complex invoices with background noise, VLMs frequently hallucinate line-item totals or tax rounding, leading to silent data corruption where row totals do not sum to the invoice grand total.

---

## 3. Proposed Solution
**DataParse** implements a **Hybrid Layout-Aware Architecture** that merges spatial document intelligence, confidence-routed multimodal AI, and deterministic mathematical verification. This architecture guarantees 99%+ data accuracy while minimizing processing latency and LLM inference costs.

### Core Architecture Pillars:
1. **Layout-Preserving Structural Capture:** Documents are processed through a spatial document intelligence engine that extracts word-level text and absolute bounding-box coordinates `[x0, y0, x1, y1]` while reconstructing table hierarchies and reading order.
2. **Confidence-Routed Extraction Engine:**
   * **Fast Path (Known Layouts):** The system generates a spatial embedding of the document layout and queries a vector database. If a matching vendor template is found with $>95\%$ structural similarity, data is extracted via sub-second, low-cost deterministic mapping.
   * **Slow Path (Unknown Layouts):** Unrecognized document layouts are dynamically routed with cropped table sections to a schema-constrained Vision-Language Model (VLM) for deep semantic extraction.
3. **Deterministic Financial Verification Layer:** AI-extracted data is stripped of floating-point inaccuracies and executed against a strict Python mathematical engine that enforces a **3-Way Financial Match**:
   $$\sum_{i=1}^{n} (	ext{Quantity}_i 	imes 	ext{UnitPrice}_i) == 	ext{Subtotal}$$
   $$	ext{Subtotal} + 	ext{Tax} + 	ext{Shipping} == 	ext{GrandTotal}$$
4. **Bounding-Box HITL Audit Queue:** Documents failing the mathematical check or falling below confidence thresholds are halted. An interactive Human-In-The-Loop (HITL) interface maps extracted JSON fields directly to the original document's bounding boxes, enabling 1-click visual verification and rapid operator correction.
5. **Self-Optimizing Template Caching Loop:** When an operator resolves an unrecognized layout in the HITL UI, the corrected spatial structure is indexed back into the vector store. Future submissions from that vendor automatically route through the sub-second Fast Path.

---

## 4. Tech Stack

### Frontend & Human-In-The-Loop (HITL) Interface
* **Framework:** Next.js 14+ (React 19, TypeScript, App Router) for server-side rendering and static optimization.
* **Styling & UI Components:** Tailwind CSS, Shadcn/ui, and Lucide Icons for enterprise-grade data dashboards.
* **Document Canvas:** HTML5 Canvas API and `react-pdf` for rendering multi-page document images and overlaying interactive, scalable bounding-box highlights.
* **State Management:** Zustand for lightweight, reactive state management during real-time line-item editing and total recalculation.
* **Data Fetching:** TanStack Query (React Query) for caching, pagination, and optimistic UI updates.

### AI Engine & Document Intelligence ("The Brain")
* **Spatial OCR & Table Engine:** DocLing or PaddleOCR-VL for high-speed word bounding-box extraction and table structure recognition.
* **Structural Embedding Model:** ColPali or LayoutLMv3 for generating visual-spatial layout embeddings used in similarity routing.
* **Vision-Language Model (VLM):** 
  * **Primary (Self-Hosted for Privacy):** Qwen2-VL-7B-Instruct served via vLLM.
  * **High-Reasoning Fallback:** Google Gemini 2.5 Pro via structured JSON schema API requests.
* **Schema Enforcement:** Pydantic V2 and `instructor` for strict JSON schema validation and structured LLM outputs.

### Backend Infrastructure & Ingestion Pipeline
* **API Gateway & Core Services:** FastAPI (Python 3.11+) utilizing asynchronous endpoints (`asyncio`) for non-blocking document ingestion.
* **Distributed Task Queue:** Celery paired with Redis as the message broker to decouple heavy ML inference from HTTP request lifecycles.
* **Relational Database:** PostgreSQL 16+ configured with SQLAlchemy 2.0 ORM and Alembic for schema migrations.
* **Vector Database:** Qdrant or Milvus for high-performance, sub-millisecond similarity search of document layout embeddings.
* **Object Storage:** AWS S3 or MinIO (self-hosted) for secure storage of raw PDF/image uploads, processed table crops, and export payloads.
* **Mathematical Verification:** Python `decimal` module for exact fixed-point arithmetic, eliminating binary floating-point rounding errors.

### DevOps & Monitoring
* **Containerization:** Docker & Docker Compose for standardized multi-service local development and deployment.
* **ML Model Serving:** vLLM or Triton Inference Server for optimized GPU memory utilization and continuous batching.
* **Observability:** OpenTelemetry, Prometheus, and Grafana for latency tracking, token usage monitoring, and pipeline failure alerts.

---

## 5. Requirements for Building the Project

### Hardware Requirements (Development & Production)
* **Minimum Development Environment:**
  * CPU: 8 Cores (AMD Ryzen 7 or Intel Core i7)
  * RAM: 32 GB DDR4/DDR5 (Required for running local Docker containers and OCR engines)
  * GPU: NVIDIA RTX 3090 (24 GB VRAM) or RTX 4080 (16 GB VRAM) for local testing of Qwen2-VL-7B via 4-bit/8-bit quantization.
  * Storage: 512 GB NVMe SSD
* **Recommended Production Infrastructure:**
  * Compute Node: AWS `g5.2xlarge` (1x NVIDIA A10G 24GB VRAM, 8 vCPUs, 32 GB RAM) for self-hosted VLM serving.
  * Worker Nodes: 4x vCPU, 16 GB RAM for FastAPI workers, Celery processing, and OCR extraction.

### Functional Requirements
* **Multi-Format Ingestion:** Support PDF (single and multi-page), PNG, JPEG, TIFF, and WebP up to 25 MB per file.
* **Spatial Traceability:** Every extracted data point (vendor name, invoice date, individual line item) must persist its absolute bounding-box coordinates `[page_idx, x0, y0, x1, y1]`.
* **3-Way Math Enforcer:** The system must automatically calculate line-item totals and reject documents where internal arithmetic discrepancies exceed $\$0.00$.
* **Audit Trail & Versioning:** Maintain complete historical logs of automated extraction confidence vs. human operator modifications.
* **Export Builders:** Generate schema-valid JSON, CSV, Microsoft Excel (`.xlsx` with embedded formulas), and accounting ingestion files (QuickBooks IIF, Xero XML).

### Non-Functional Requirements
* **Processing Latency:**
  * Fast Path (Vector Match): $<800	ext{ ms}$ per page.
  * Slow Path (VLM Extraction): $<4.5	ext{ seconds}$ per page.
* **Throughput:** Capable of horizontally scaling to process 50,000 pages per day.
* **Data Security & Privacy:** End-to-end encryption in transit (TLS 1.3) and at rest (AES-256). Zero data retention on third-party LLM fallback APIs (enforcing enterprise data privacy agreements).

---

## 6. Phases of Development

### Phase 1: Core Foundation & Ingestion Engine (Weeks 1–3)
* **Goal:** Establish infrastructure, database schemas, object storage, and asynchronous processing workers.
* **Deliverables:**
  * Fully containerized Docker Compose environment (PostgreSQL, Redis, MinIO, FastAPI, Celery).
  * Document upload API endpoints with file validation, hash deduplication, and S3/MinIO storage persistence.
  * Database schema implementation using SQLAlchemy for `Documents`, `Vendors`, `LineItems`, and `AuditLogs`.
* **Milestone:** Successfully upload a multi-page PDF, store raw files, and trigger an asynchronous Celery worker task that logs status updates to PostgreSQL.

### Phase 2: Spatial Layout & Hybrid AI Routing Pipeline (Weeks 4–7)
* **Goal:** Implement layout extraction, vector database indexing, and VLM fallback integration.
* **Deliverables:**
  * Integration of PaddleOCR-VL / DocLing inside Celery workers to extract text and bounding boxes.
  * Setup of Qdrant vector store and ColPali/LayoutLMv3 embedding pipeline for layout classification.
  * Implementation of the fast-path deterministic parser for matched layouts ($>95\%$ similarity).
  * Integration of Qwen2-VL-7B (local) and Gemini 2.5 Pro (API) with strict Pydantic JSON schema prompts for unknown layouts.
* **Milestone:** Pipeline successfully processes incoming invoices, routing known layouts through fast-path (<1s) and unknown layouts through VLM slow-path, outputting raw structured JSON with bounding boxes.

### Phase 3: Deterministic Financial Engine & Caching Loop (Weeks 8–10)
* **Goal:** Eliminate arithmetic errors and implement automated template learning.
* **Deliverables:**
  * Development of Python `decimal` verification engine enforcing exact mathematical reconciliation.
  * Routing logic that flags documents with math discrepancies or confidence scores $<0.85$ to the `REQUIRES_AUDIT` state.
  * Vector caching loop: When a document is verified, extract its spatial layout structure and index it into Qdrant mapped to the vendor ID.
* **Milestone:** System automatically catches hallucinated line-item totals, halts verification, and successfully caches validated unknown layouts for subsequent fast-path routing.

### Phase 4: Frontend Dashboard & Interactive Bounding-Box Canvas (Weeks 11–13)
* **Goal:** Build the enterprise HITL audit interface for rapid human verification.
* **Deliverables:**
  * Next.js web application featuring document upload dropzones and processing status dashboards.
  * Split-screen Audit UI: Interactive HTML5 Canvas rendering document images on the left, editable form fields on the right.
  * Bidirectional visual mapping: Clicking a form field highlights the exact bounding box on the document canvas; drawing a box on the canvas populates the selected form field.
* **Milestone:** Operators can review flagged documents, visually correct data via bounding-box interactions in under 15 seconds, and commit changes back to the API.

### Phase 5: End-to-End Integration, Stress Testing & Enterprise Exports (Weeks 14–16)
* **Goal:** Optimize performance, benchmark accuracy against public datasets, and build accounting export modules.
* **Deliverables:**
  * Pipeline benchmarking against SROIE and CORD datasets to tune confidence thresholds and routing latency.
  * Generation of professional `.xlsx` export files using `openpyxl`, featuring distinct formatting, automated column widths, and embedded Excel SUM formulas.
  * Integration of CSV and QuickBooks IIF file generation utilities.
  * End-to-end security audit, error handling refinement, and API rate limiting.
* **Milestone:** Production-ready system capable of processing complex, noisy document batches with documented 99%+ mathematical accuracy and complete export versatility.

---

## 7. Detail of the Goal We Are Trying to Achieve

### Primary Success Metrics (The 99/5/1 Target)
1. **99%+ Mathematical Accuracy:** Every exported invoice must have a verified, mathematically flawless financial summary. Zero tolerance for arithmetic hallucinations.
2. **<5% Human Intervention Rate at Steady State:** Through automated vector caching, the system must learn vendor layouts over time, reducing HITL review queue volume by 95% after the first month of processing a standard vendor corpus.
3. **<1 Second Average Latency on Known Vendors:** By bypassing heavy LLM inference for cached layout templates, standard recurring invoices must process near-instantaneously.

### Long-Term Product Vision
Transform unstructured physical data ingestion from a cost center into an autonomous, self-healing data pipeline. By bridging spatial computer vision and deterministic logic, DataParse aims to serve as the unified ingestion layer for enterprise accounting software, eliminating manual data entry across AP workflows entirely.

---

## 8. Architecture & System Flow

### High-Level Architecture Diagram
```mermaid
graph TD
    A[Document Ingestion API<br>FastAPI / S3] --> B[Spatial Layout Engine<br>DocLing / PaddleOCR]
    B --> C[Layout Embedding Generator<br>ColPali / LayoutLMv3]
    C --> D{Vector Similarity Search<br>Qdrant Database}
    
    D -->|Similarity > 95%<br>Known Template| E[Fast Path: Deterministic Parser<br>Sub-second Execution]
    D -->|Similarity < 95%<br>Unknown Layout| F[Slow Path: Schema VLM<br>Qwen2-VL / Gemini 2.5 Pro]
    
    E --> G[Deterministic Math Engine<br>3-Way Financial Match]
    F --> G
    
    G -->|Math Valid & Conf > 85%| H[Auto-Verified Database<br>PostgreSQL]
    G -->|Math Fails OR Conf < 85%| I[HITL Audit Queue<br>Next.js Canvas UI]
    
    I -->|Operator Corrects & Approves| H
    I -->|Trigger Template Learn| J[Index New Template<br>Update Vector Store]
    J --> D
    
    H --> K[Enterprise Export Engine<br>XLSX / JSON / CSV / IIF]
```

---

### Sequence Diagram: Processing Lifecycle
```mermaid
sequenceDiagram
    autonumber
    actor User
    participant API as FastAPI Gateway
    participant Worker as Celery Task Worker
    participant OCR as Spatial OCR Engine
    participant Vec as Qdrant Vector Store
    participant VLM as Vision-Language Model
    participant Math as Math Verification Engine
    participant DB as PostgreSQL Database

    User->>API: Upload Invoice (PDF/Image)
    API->>DB: Create Document Record (Status: PENDING)
    API-->>User: Return Document ID & Task Status
    API->>Worker: Dispatch Ingestion Task

    Worker->>OCR: Extract Text & Bounding Boxes [x0, y0, x1, y1]
    OCR-->>Worker: Return Spatial Layout Data
    Worker->>Vec: Query Structural Embedding Similarity

    alt Fast Path (Known Template > 95%)
        Vec-->>Worker: Return Match (Vendor ID, Mapping Rules)
        Worker->>Worker: Execute Deterministic Parsing
    else Slow Path (Unknown Layout)
        Vec-->>Worker: No Match Found (< 95%)
        Worker->>VLM: Send Image Crops + Schema Prompt
        VLM-->>Worker: Return Extracted JSON Payload
    end

    Worker->>Math: Execute 3-Way Math Verification
    Math-->>Worker: Return Verification Result (Pass/Fail)

    alt Verification Pass & Confidence High
        Worker->>DB: Update Status -> VERIFIED
        Worker->>Vec: Cache Structural Layout (If new vendor)
    else Verification Fail OR Low Confidence
        Worker->>DB: Update Status -> REQUIRES_AUDIT (Flag Errors)
    end
```

---

### Database Schema Structure (PostgreSQL / SQLAlchemy)

```sql
-- Core Vendors Table
CREATE TABLE vendors (
    vendor_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(255) NOT NULL,
    tax_id VARCHAR(100),
    template_vector_id VARCHAR(100) UNIQUE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Documents Table
CREATE TYPE doc_status AS ENUM ('PENDING', 'PROCESSING', 'VERIFIED', 'REQUIRES_AUDIT', 'REJECTED');

CREATE TABLE documents (
    document_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    vendor_id UUID REFERENCES vendors(vendor_id),
    file_name VARCHAR(255) NOT NULL,
    file_path VARCHAR(512) NOT NULL,
    status doc_status DEFAULT 'PENDING',
    confidence_score NUMERIC(4, 3),
    math_verified BOOLEAN DEFAULT FALSE,
    invoice_number VARCHAR(100),
    invoice_date DATE,
    due_date DATE,
    currency VARCHAR(10) DEFAULT 'USD',
    subtotal NUMERIC(12, 2),
    tax_amount NUMERIC(12, 2),
    shipping_amount NUMERIC(12, 2),
    grand_total NUMERIC(12, 2),
    processing_time_ms INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Line Items Table with Spatial Bounding Boxes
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
    bbox_coordinates INTEGER[] NOT NULL -- Stored as [x0, y0, x1, y1] normalized to 1000x1000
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
      "processing_path": { "type": "string", "enum": ["FAST_PATH_TEMPLATE", "SLOW_PATH_VLM"] },
      "latency_ms": { "type": "integer" },
      "template_id": { "type": "string", "nullable": true },
      "math_verified": { "type": "boolean" }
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
        "due_date": { "type": "string", "format": "date", "nullable": true },
        "currency": { "type": "string", "default": "USD" }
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
        "grand_total": { "type": "number" }
      },
      "required": ["subtotal", "tax_amount", "shipping_amount", "grand_total"]
    }
  },
  "definitions": {
    "BoundingBox": {
      "type": "array",
      "description": "Normalized bounding box coordinates [x0, y0, x1, y1] on a 1000x1000 grid.",
      "items": { "type": "integer", "minimum": 0, "maximum": 1000 },
      "minItems": 4,
      "maxItems": 4
    }
  },
  "required": ["document_id", "status", "processing_metadata", "vendor", "invoice_details", "line_items", "financial_summary"]
}
```