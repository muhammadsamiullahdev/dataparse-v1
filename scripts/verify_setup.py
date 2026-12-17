#!/usr/bin/env python3
"""
DataParse — Environment Verification Script

Run this after setting up the venv and installing dependencies.
It checks: Python version, key packages, directory structure,
and config import. All checks must PASS.

Usage:
    python scripts/verify_setup.py
"""

import sys
import importlib
from pathlib import Path

# ============================================================
# ANSI colors for terminal output
# ============================================================
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

passed = 0
failed = 0
warnings = 0


def check(name: str, condition: bool, detail: str = ""):
    """Print a PASS/FAIL line and update counters."""
    global passed, failed
    if condition:
        passed += 1
        print(f"  {GREEN}✓ PASS{RESET}  {name}")
    else:
        failed += 1
        print(f"  {RED}✗ FAIL{RESET}  {name}")
        if detail:
            print(f"           → {detail}")


def warn(name: str, detail: str = ""):
    """Print a warning (non-blocking)."""
    global warnings
    warnings += 1
    print(f"  {YELLOW}⚠ WARN{RESET}  {name}")
    if detail:
        print(f"           → {detail}")


def main():
    global passed, failed, warnings

    project_root = Path(__file__).resolve().parent.parent

    print(f"\n{BOLD}{CYAN}{'=' * 60}{RESET}")
    print(f"{BOLD}{CYAN}  DataParse — Environment Verification{RESET}")
    print(f"{BOLD}{CYAN}{'=' * 60}{RESET}\n")

    # ── 1. Python Version ──────────────────────────────────
    print(f"{BOLD}1. Python Environment{RESET}")
    py_version = sys.version_info
    check(
        f"Python >= 3.11 (found {py_version.major}.{py_version.minor}.{py_version.micro})",
        py_version >= (3, 11),
        "Install Python 3.11+ from python.org or Homebrew",
    )

    # Check we're in a venv
    in_venv = hasattr(sys, "real_prefix") or (
        hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix
    )
    check(
        "Running inside virtual environment",
        in_venv,
        "Activate with: source .venv/bin/activate",
    )
    print()

    # ── 2. Core Packages ───────────────────────────────────
    print(f"{BOLD}2. Core Python Packages{RESET}")
    core_packages = {
        "torch": "PyTorch (ML framework)",
        "torchvision": "TorchVision (image transforms)",
        "transformers": "HuggingFace Transformers (model loading)",
        "accelerate": "Accelerate (training optimization)",
        "peft": "PEFT (LoRA fine-tuning)",
        "datasets": "HuggingFace Datasets (data loading)",
        "cv2": "OpenCV (image preprocessing)",
        "numpy": "NumPy (numerical computing)",
        "PIL": "Pillow (image I/O)",
    }
    for module_name, description in core_packages.items():
        try:
            mod = importlib.import_module(module_name)
            version = getattr(mod, "__version__", "installed")
            check(f"{description} — v{version}", True)
        except ImportError:
            check(f"{description}", False, f"`pip install` required")
    print()

    # ── 3. Backend Packages ────────────────────────────────
    print(f"{BOLD}3. Backend Packages{RESET}")
    backend_packages = {
        "fastapi": "FastAPI (API framework)",
        "uvicorn": "Uvicorn (ASGI server)",
        "pydantic": "Pydantic V2 (schema validation)",
        "sqlalchemy": "SQLAlchemy (ORM)",
        "alembic": "Alembic (migrations)",
        "openpyxl": "openpyxl (Excel export)",
    }
    for module_name, description in backend_packages.items():
        try:
            mod = importlib.import_module(module_name)
            version = getattr(mod, "__version__", "installed")
            check(f"{description} — v{version}", True)
        except ImportError:
            check(f"{description}", False, f"`pip install` required")
    print()

    # ── 4. Directory Structure ─────────────────────────────
    print(f"{BOLD}4. Directory Structure{RESET}")
    expected_dirs = [
        "src",
        "src/preprocessing",
        "src/model",
        "src/api",
        "src/verification",
        "src/export",
        "src/database",
        "tests",
        "tests/unit",
        "tests/integration",
        "data/raw/cord",
        "data/raw/sroie",
        "data/raw/custom",
        "data/processed",
        "data/augmented",
        "storage/uploads",
        "storage/processed",
        "notebooks",
        "configs",
        "scripts",
    ]
    for dir_path in expected_dirs:
        full_path = project_root / dir_path
        check(f"{dir_path}/", full_path.is_dir(), f"Create with: mkdir -p {dir_path}")
    print()

    # ── 5. Config Import ───────────────────────────────────
    print(f"{BOLD}5. Configuration{RESET}")
    try:
        sys.path.insert(0, str(project_root))
        from src.config import (
            PROJECT_ROOT,
            APP_NAME,
            APP_VERSION,
            MODEL_NAME,
            DATABASE_URL,
        )

        check(f"src.config imports successfully", True)
        check(f"PROJECT_ROOT = {PROJECT_ROOT}", PROJECT_ROOT.is_dir())
        check(f"APP_NAME = '{APP_NAME}'", APP_NAME == "DataParse")
        check(f"MODEL_NAME = '{MODEL_NAME}'", len(MODEL_NAME) > 0)
        check(f"DATABASE_URL configured", "sqlite" in DATABASE_URL)
    except Exception as e:
        check(f"src.config import", False, str(e))
    print()

    # ── 6. Platform Info ───────────────────────────────────
    print(f"{BOLD}6. Platform Info{RESET}")
    import platform

    print(f"  System:  {platform.system()} {platform.machine()}")
    print(f"  Python:  {sys.executable}")

    try:
        import torch

        if torch.backends.mps.is_available():
            print(f"  GPU:     {GREEN}Apple MPS (Metal) available ✓{RESET}")
        elif torch.cuda.is_available():
            print(f"  GPU:     {GREEN}CUDA available ({torch.cuda.get_device_name()}) ✓{RESET}")
        else:
            print(f"  GPU:     {YELLOW}CPU only (MPS/CUDA not available){RESET}")
    except Exception:
        print(f"  GPU:     {YELLOW}Could not detect (torch not loaded){RESET}")
    print()

    # ── Summary ────────────────────────────────────────────
    print(f"{BOLD}{CYAN}{'=' * 60}{RESET}")
    total = passed + failed
    if failed == 0:
        print(
            f"{BOLD}{GREEN}  ALL {passed}/{total} CHECKS PASSED ✓{RESET}"
        )
        print(f"  {warnings} warning(s)")
        print(f"\n  {GREEN}Your DataParse environment is ready!{RESET}")
    else:
        print(
            f"{BOLD}{RED}  {failed}/{total} CHECKS FAILED ✗{RESET}"
        )
        print(f"  {passed} passed, {warnings} warning(s)")
        print(f"\n  {RED}Fix the failed checks above before continuing.{RESET}")
    print(f"{BOLD}{CYAN}{'=' * 60}{RESET}\n")

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
