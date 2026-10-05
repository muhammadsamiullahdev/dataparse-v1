#!/usr/bin/env python3
"""
DataParse — Colab Data Upload Preparation Script

Packages the training data (JSONL + images) into a zip file
ready to upload to Google Drive for Colab fine-tuning.

Usage:
    python scripts/prepare_colab_upload.py

Output:
    Creates data/colab_upload.zip containing:
    - training/train.jsonl
    - training/val.jsonl
    - training/test.jsonl
    - raw/cord/*/images/*.png (referenced by train/val/test)
    - raw/sroie/*/images/*.png (referenced by train/val/test)
"""

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR

GREEN = "\033[92m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
BOLD = "\033[1m"
RESET = "\033[0m"

TRAINING_DIR = DATA_DIR / "training"
OUTPUT_ZIP = DATA_DIR / "colab_upload"  # .zip added by shutil


def collect_referenced_images() -> set[str]:
    """Collect all image paths referenced in the training JSONL files."""
    image_paths = set()
    for jsonl_file in ["train.jsonl", "val.jsonl", "test.jsonl"]:
        path = TRAINING_DIR / jsonl_file
        if not path.exists():
            continue
        with open(path) as f:
            for line in f:
                sample = json.loads(line)
                image_paths.add(sample["image_path"])
    return image_paths


def rewrite_jsonl_with_colab_paths(
    src_jsonl: Path,
    dst_jsonl: Path,
    drive_base: str = "/content/drive/MyDrive/DataParse",
):
    """Rewrite image_path entries to use Colab/Drive mount paths."""
    project_root_str = str(PROJECT_ROOT)
    with open(src_jsonl) as f_in, open(dst_jsonl, "w") as f_out:
        for line in f_in:
            sample = json.loads(line)
            # Replace local path with Drive path
            sample["image_path"] = sample["image_path"].replace(
                project_root_str, drive_base
            )
            f_out.write(json.dumps(sample, ensure_ascii=False) + "\n")


def main():
    print(f"\n{BOLD}{'=' * 60}{RESET}")
    print(f"{BOLD}  DataParse — Colab Upload Preparation{RESET}")
    print(f"{BOLD}{'=' * 60}{RESET}")

    # Create staging directory
    staging_dir = DATA_DIR / "colab_staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)

    # 1. Rewrite JSONL files with Colab paths
    print(f"\n{CYAN}  Rewriting JSONL paths for Colab...{RESET}")
    training_staging = staging_dir / "training"
    training_staging.mkdir()

    for jsonl_file in ["train.jsonl", "val.jsonl", "test.jsonl"]:
        src = TRAINING_DIR / jsonl_file
        dst = training_staging / jsonl_file
        if src.exists():
            rewrite_jsonl_with_colab_paths(src, dst)
            line_count = sum(1 for _ in open(dst))
            print(f"    {GREEN}✓{RESET} {jsonl_file}: {line_count} samples")

    # 2. Collect and copy referenced images
    print(f"\n{CYAN}  Collecting referenced images...{RESET}")
    image_paths = collect_referenced_images()
    print(f"    Found {len(image_paths)} unique image references")

    copied = 0
    for img_path_str in sorted(image_paths):
        img_path = Path(img_path_str)
        if not img_path.exists():
            continue

        # Preserve relative path from project root
        rel_path = img_path.relative_to(PROJECT_ROOT)
        dst_path = staging_dir / rel_path
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dst_path)
        copied += 1

    print(f"    {GREEN}✓{RESET} Copied {copied} images")

    # 3. Create zip archive
    print(f"\n{CYAN}  Creating zip archive...{RESET}")
    zip_path = shutil.make_archive(
        str(OUTPUT_ZIP), "zip", staging_dir
    )
    zip_size_mb = Path(zip_path).stat().st_size / (1024 * 1024)
    print(f"    {GREEN}✓{RESET} Created: {zip_path}")
    print(f"    Size: {zip_size_mb:.1f} MB")

    # 4. Cleanup staging
    shutil.rmtree(staging_dir)

    print(f"\n{BOLD}{'─' * 60}{RESET}")
    print(f"  {GREEN}{BOLD}Upload package ready!{RESET}")
    print(f"\n  {BOLD}Instructions:{RESET}")
    print(f"  1. Upload {Path(zip_path).name} to Google Drive")
    print(f"  2. Unzip into: MyDrive/DataParse/")
    print(f"     (so you have MyDrive/DataParse/training/ and MyDrive/DataParse/data/)")
    print(f"  3. Open notebooks/finetune_granite_docling.py in Colab")
    print(f"  4. Run all cells in order\n")


if __name__ == "__main__":
    main()
