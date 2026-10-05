"""
DataParse — Project Configuration

Central configuration for all components. Uses pathlib for
cross-platform path resolution anchored to the project root.
"""

from pathlib import Path

# ============================================================
# Path Configuration
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CORD_DATA_DIR = RAW_DATA_DIR / "cord"
SROIE_DATA_DIR = RAW_DATA_DIR / "sroie"
CUSTOM_DATA_DIR = RAW_DATA_DIR / "custom"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
AUGMENTED_DATA_DIR = DATA_DIR / "augmented"

# Storage directories
STORAGE_DIR = PROJECT_ROOT / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
PROCESSED_STORAGE_DIR = STORAGE_DIR / "processed"

# Model directories
MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"

# Database
DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_URL = f"sqlite:///{DATABASE_DIR / 'dataparse.db'}"

# ============================================================
# Model Configuration
# ============================================================
MODEL_NAME = "ibm-granite/granite-docling-258M"  # Base model on HuggingFace
MODEL_REVISION = "main"
MAX_NEW_TOKENS = 4096
CONFIDENCE_THRESHOLD = 0.85  # Below this → route to audit queue

# ============================================================
# Preprocessing Configuration
# ============================================================
PREPROCESS_TARGET_DPI = 300
PREPROCESS_MAX_DIMENSION = 2048  # Resize images larger than this
PREPROCESS_GRAYSCALE = False     # Keep color by default

# ============================================================
# Financial Verification Configuration
# ============================================================
MATH_TOLERANCE = "0.00"  # Exact match required (no tolerance)
DEFAULT_CURRENCY = "USD"
DECIMAL_PLACES = 2

# ============================================================
# API Configuration
# ============================================================
API_HOST = "0.0.0.0"
API_PORT = 8000
API_WORKERS = 1  # Single worker for M1 dev
MAX_UPLOAD_SIZE_MB = 25
ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".webp"}

# ============================================================
# Application Metadata
# ============================================================
APP_NAME = "DataParse"
APP_VERSION = "0.1.0"
APP_DESCRIPTION = "Intelligent Receipt & Invoice Processor"
