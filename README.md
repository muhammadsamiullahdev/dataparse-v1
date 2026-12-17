# DataParse v1

**An AI-assisted receipt and invoice extraction and review system.** DataParse turns receipt images and PDF invoices into structured financial records, checks their arithmetic, and routes uncertain documents to a human reviewer.

> Version 1 is a research and demonstration prototype. It is not intended for unattended or compliance-critical financial processing.

## Demo

**[Watch the DataParse v1 demo video (MP4)](demo/assets/dataparse-v1-demo.mp4)**

<video controls width="100%" src="https://github.com/muhammadsamiullahdev/dataparse-v1/raw/refs/heads/main/demo/assets/dataparse-v1-demo.mp4">
  Your browser cannot play the embedded video. [Open the MP4](demo/assets/dataparse-v1-demo.mp4).
</video>

The walkthrough demonstrates document upload, extraction, financial verification, the audit/review flow, corrections and exports. Sample data shown in the demo is for demonstration purposes.

## What it does

- Accepts receipt and invoice images and PDFs.
- Prepares images for OCR and extracts text and page geometry with RapidOCR/ONNX.
- Uses a Qwen2.5-1.5B-Instruct model with a project LoRA adapter to produce structured fields and line items.
- Checks line extensions, subtotal and grand-total relationships using Python `Decimal` arithmetic.
- Routes low-confidence, inconsistent or unreadable documents to a human review workflow.
- Shows source document regions and bounding boxes in the web audit interface.
- Records corrections and supports JSON, CSV and Excel exports.
- Provides web and mobile clients backed by one FastAPI service.

## Workflow

```mermaid
flowchart LR
    A[Receipt image or PDF] --> B[Upload and file validation]
    B --> C[Image preprocessing]
    C --> D[OCR text and bounding boxes]
    D --> E[Qwen structured extraction]
    E --> F[Schema and coordinate alignment]
    F --> G[Decimal arithmetic and confidence routing]
    G -->|Verified| H[Save and display result]
    G -->|Review required| I[Human audit and correction]
    I --> J[Re-verify]
    J --> H
    H --> K[JSON, CSV or Excel export]
```

## System architecture

```mermaid
flowchart TB
    subgraph Clients
      WEB[Next.js web dashboard and audit UI]
      MOB[Expo / React Native iOS and Android]
    end
    WEB -->|HTTP / JSON / multipart| API
    MOB -->|HTTP / JSON / multipart| API
    subgraph Backend[FastAPI application]
      API[REST API and Pydantic schemas]
      JOB[Background job manager]
      PREP[OpenCV preprocessing]
      OCR[RapidOCR / ONNX]
      LLM[Qwen2.5 + LoRA adapter]
      VERIFY[Confidence router and Decimal math engine]
      EXPORT[JSON / CSV / Excel exporters]
    end
    API --> JOB
    JOB --> PREP --> OCR --> LLM --> VERIFY
    VERIFY --> DB[(SQLite via SQLAlchemy)]
    API --> DB
    API --> EXPORT
    JOB --> FILES[(Local uploaded files)]
    API --> FILES
```

The local SQLite database and file storage keep the prototype easy to run on one development machine. A production deployment would need durable job processing, managed storage/database, authenticated access and operational monitoring.

## Data flow

```mermaid
sequenceDiagram
    actor Reviewer
    participant Client as Web or mobile client
    participant API as FastAPI
    participant OCR as Preprocessing and OCR
    participant Model as Qwen extractor
    participant Verify as Verification router
    participant Store as SQLite and file storage

    Reviewer->>Client: Select receipt or invoice
    Client->>API: Multipart upload
    API->>Store: Save source and create processing record
    API-->>Client: Document ID and job ID
    API->>OCR: Prepare image and recognize text/geometry
    OCR->>Model: OCR content and layout context
    Model-->>API: Candidate structured fields
    API->>Verify: Schema, confidence and arithmetic checks
    Verify->>Store: Save fields, line items, flags and status
    Client->>API: Poll job / fetch document
    API-->>Client: Result and review status
    opt Human review needed
      Reviewer->>Client: Inspect source and correct values
      Client->>API: Save correction and request re-verification
      API->>Verify: Re-check corrected values
      Verify->>Store: Update status and audit record
    end
    Reviewer->>Client: Export JSON, CSV or Excel
```

## Verification rules

The deterministic math engine checks:

1. `Σ(quantity × unit price) = subtotal`
2. `Σ(line totals) = subtotal`
3. `subtotal − discount + tax + shipping/service + tip = grand total`

The configured tolerance for the core checks is `0.00`. A tax sanity rule flags negative tax and tax greater than 50% of the subtotal; the 50% threshold is a heuristic and is not a universal tax rule. Passing these checks means the extracted values are internally consistent, not that they are guaranteed to match or authenticate the source receipt.

## Technology stack

| Area | Technology |
| --- | --- |
| Backend API | Python, FastAPI, Pydantic |
| OCR | RapidOCR, ONNX Runtime; OpenCV preprocessing |
| Extraction model | Qwen2.5-1.5B-Instruct with a project LoRA adapter |
| Verification | Python `Decimal`, confidence-based routing |
| Persistence | SQLAlchemy and SQLite |
| Web | Next.js, React, TypeScript, Tailwind CSS |
| Mobile | Expo and React Native for iOS and Android |
| Exports | JSON, CSV and Excel |

## Repository layout

```text
src/                    FastAPI, OCR, model, database, verification and exports
frontend/               Next.js web client
mobile/                 Expo / React Native client
models/                 Project LoRA adapter (base model is downloaded separately)
data/llm_dataset/       Prepared training/validation/test examples
scripts/                Data preparation, training and development utilities
tests/                  Backend unit and integration tests
results/                Recorded evaluation artifacts
demo/assets/            Project demo recording
```

Raw and processed datasets, local uploads, local databases, dependencies, simulator builds, environment secrets and machine-specific configuration are excluded by `.gitignore`.

## Run locally

### Requirements

- macOS for the included all-in-one launcher and iOS Simulator.
- Python 3.11 and Node.js/npm.
- Xcode and iOS Simulator for iOS development.
- Android Studio, Android SDK and an installed AVD for Android development.
- The Qwen base model is downloaded from Hugging Face on first initialization; the project adapter is in `models/qwen2.5-receipt-adapter/`.

Create the Python environment and install backend requirements:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install client dependencies:

```bash
npm --prefix frontend install
npm --prefix mobile install
```

Start web and backend only:

```bash
./run.sh --web-only
```

Start web, backend and both mobile simulators:

```bash
./run.sh
```

Open the web app at <http://localhost:3000>, the API docs at <http://127.0.0.1:8000/docs>, and the health endpoint at <http://127.0.0.1:8000/api/v1/health>. See `./run.sh --help` for individual simulator modes. The launcher expects the local Python environment, mobile tooling and Android AVD to be configured first.

## Evaluation and limitations

The saved MoLab validation report describes a 447-sample run and records 446/447 valid JSON responses (99.78%), 438/447 schema-valid responses (97.99%), 302/447 grand-total matches (67.56%), and approximately 20.8 seconds mean inference latency. These metrics describe that evaluation artifact only. A separate training metrics artifact uses different split labels and timing, so the results should not be combined into a single accuracy claim. Reproducible evaluation requires a reconciled fixed split manifest, documented hardware/timing protocol and field-level metrics.

The reported grand-total match rate means DataParse v1 should retain human oversight. Current local storage, SQLite, in-process background job tracking, and unauthenticated audit operator IDs are prototype choices. Before real deployment, add authentication and role-based access, secure file handling, durable jobs, managed storage, migrations, monitoring, retention controls and a new independently documented evaluation.

## Development checks

`progress_log.md` records the project's implementation and earlier backend/frontend/mobile build checks. Consult it for historical development status; those recorded checks are not a claim that every supported device configuration was freshly rebuilt from this checkout.

## License and model/data notes

No open-source license is declared for this repository yet. The Qwen base model, OCR/runtime dependencies and source datasets may each have separate terms. Review their upstream terms before redistributing weights or datasets or using DataParse commercially.

## Project documents

- [FYP defence presentation](presentations/DataParse_Project_Presentation.pptx)
- [Architecture specification](DataParse_Hybrid_Project_Specification.md)
- [Progress log](progress_log.md)
- [Defence Q&A guide](DEFENSE_QA_GUIDE.md)
