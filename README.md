# DataParse: Intelligent Receipt & Invoice Processor

## Overview
Enterprise-grade document processing engine that converts receipts and invoices into structured, mathematically verified financial data using a fine-tuned Granite-Docling-258M vision-language model.

## Architecture
- **AI Engine:** Granite-Docling-258M (LoRA fine-tuned) — direct image-to-JSON extraction
- **Backend:** FastAPI + Celery + Redis + SQLite
- **Frontend:** Next.js 14 + Tailwind CSS + Shadcn/ui — HITL audit dashboard
- **Verification:** Deterministic 3-Way Financial Match using Python `decimal`

## Project Structure
```
dataparse-v1/
├── src/                     # Core application source code
│   ├── preprocessing/       # OpenCV image preprocessing pipeline
│   ├── model/               # Model loading, inference, fine-tuning utils
│   ├── api/                 # FastAPI endpoints and middleware
│   ├── verification/        # Deterministic math verification engine
│   ├── export/              # XLSX, CSV, JSON export builders
│   └── database/            # SQLAlchemy models, SQLite config
├── tests/                   # Test suite
│   ├── unit/                # Unit tests
│   └── integration/         # Integration tests
├── data/                    # Datasets (git-ignored)
│   ├── raw/                 # Original datasets (CORD, SROIE, custom)
│   ├── processed/           # Preprocessed images
│   └── augmented/           # Synthetically augmented images
├── storage/                 # Runtime file storage (git-ignored)
│   ├── uploads/             # User-uploaded documents
│   └── processed/           # Processed document outputs
├── notebooks/               # Jupyter/Colab notebooks
├── configs/                 # Configuration files
├── scripts/                 # Utility scripts
└── frontend/                # Next.js 14 app (created in Week 11)
```

## Quick Start
```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify setup
python scripts/verify_setup.py
```

## Development Environment
- **Local:** MacBook Pro M1 + Antigravity IDE
- **Training:** Molab ([molab.marimo.io](https://molab.marimo.io)) — NVIDIA RTX Pro 6000 (Blackwell 96GB GPU, native BFloat16)
- **Python:** 3.11+ with `python -m venv`

## Success Metrics (99/5/3 Target)
- **99%+** mathematical accuracy (zero arithmetic discrepancies)
- **<5%** human intervention rate at steady state
- **<3.0s** end-to-end processing latency on GPU
