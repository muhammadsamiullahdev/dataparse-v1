#!/usr/bin/env python3
"""
DataParse — Dataset Download Script

Downloads CORD v2 and SROIE datasets from HuggingFace Hub,
saves images and annotations to data/raw/{cord,sroie}/.

Usage:
    python scripts/download_datasets.py
"""

import json
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CORD_DATA_DIR, SROIE_DATA_DIR

# ============================================================
# ANSI colors
# ============================================================
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"


def download_cord_v2():
    """Download CORD v2 dataset from HuggingFace."""
    from datasets import load_dataset

    print(f"\n{BOLD}{CYAN}{'=' * 60}{RESET}")
    print(f"{BOLD}{CYAN}  Downloading CORD v2 Dataset{RESET}")
    print(f"{BOLD}{CYAN}{'=' * 60}{RESET}")
    print(f"  Source: huggingface.co/datasets/naver-clova-ix/cord-v2\n")

    dataset = load_dataset("naver-clova-ix/cord-v2")

    for split_name, split_data in dataset.items():
        split_dir = CORD_DATA_DIR / split_name
        images_dir = split_dir / "images"
        annotations_dir = split_dir / "annotations"
        images_dir.mkdir(parents=True, exist_ok=True)
        annotations_dir.mkdir(parents=True, exist_ok=True)

        print(f"  {BOLD}Processing split: {split_name}{RESET} ({len(split_data)} samples)")

        for idx, sample in enumerate(split_data):
            # Save image
            image = sample["image"]
            image_path = images_dir / f"cord_{split_name}_{idx:04d}.png"
            image.save(str(image_path))

            # Save annotation (ground_truth is a JSON string)
            gt = sample.get("ground_truth", "{}")
            if isinstance(gt, str):
                try:
                    gt_parsed = json.loads(gt)
                except json.JSONDecodeError:
                    gt_parsed = {"raw": gt}
            else:
                gt_parsed = gt

            annotation_path = annotations_dir / f"cord_{split_name}_{idx:04d}.json"
            with open(annotation_path, "w") as f:
                json.dump(gt_parsed, f, indent=2)

            if (idx + 1) % 100 == 0 or idx == 0:
                print(f"    Saved {idx + 1}/{len(split_data)}...")

        print(f"    {GREEN}✓ {split_name}: {len(split_data)} images + annotations saved{RESET}")

    # Summary
    total = sum(len(s) for s in dataset.values())
    print(f"\n  {GREEN}{BOLD}CORD v2 Complete: {total} total samples{RESET}")
    print(f"  Location: {CORD_DATA_DIR}")
    return total


def download_sroie():
    """Download SROIE dataset from HuggingFace."""
    from datasets import load_dataset

    print(f"\n{BOLD}{CYAN}{'=' * 60}{RESET}")
    print(f"{BOLD}{CYAN}  Downloading SROIE Dataset{RESET}")
    print(f"{BOLD}{CYAN}{'=' * 60}{RESET}")
    print(f"  Source: huggingface.co/datasets/rth/sroie-2019-v2\n")

    dataset = load_dataset("rth/sroie-2019-v2")

    for split_name, split_data in dataset.items():
        split_dir = SROIE_DATA_DIR / split_name
        images_dir = split_dir / "images"
        annotations_dir = split_dir / "annotations"
        images_dir.mkdir(parents=True, exist_ok=True)
        annotations_dir.mkdir(parents=True, exist_ok=True)

        print(f"  {BOLD}Processing split: {split_name}{RESET} ({len(split_data)} samples)")

        # Inspect available columns
        columns = split_data.column_names
        print(f"    Columns: {columns}")

        for idx, sample in enumerate(split_data):
            # Save image
            image = sample["image"]
            image_path = images_dir / f"sroie_{split_name}_{idx:04d}.png"
            image.save(str(image_path))

            # Build annotation from available fields
            annotation = {}
            for col in columns:
                if col == "image":
                    continue
                val = sample[col]
                annotation[col] = val

            annotation_path = annotations_dir / f"sroie_{split_name}_{idx:04d}.json"
            with open(annotation_path, "w") as f:
                json.dump(annotation, f, indent=2, default=str)

            if (idx + 1) % 100 == 0 or idx == 0:
                print(f"    Saved {idx + 1}/{len(split_data)}...")

        print(f"    {GREEN}✓ {split_name}: {len(split_data)} images + annotations saved{RESET}")

    total = sum(len(s) for s in dataset.values())
    print(f"\n  {GREEN}{BOLD}SROIE Complete: {total} total samples{RESET}")
    print(f"  Location: {SROIE_DATA_DIR}")
    return total


def main():
    print(f"\n{BOLD}{'=' * 60}{RESET}")
    print(f"{BOLD}  DataParse — Dataset Downloader{RESET}")
    print(f"{BOLD}{'=' * 60}{RESET}")

    cord_total = download_cord_v2()
    sroie_total = download_sroie()

    print(f"\n{BOLD}{CYAN}{'=' * 60}{RESET}")
    print(f"{BOLD}{GREEN}  All Downloads Complete!{RESET}")
    print(f"  CORD v2:  {cord_total} samples")
    print(f"  SROIE:    {sroie_total} samples")
    print(f"  Combined: {cord_total + sroie_total} samples")
    print(f"{BOLD}{CYAN}{'=' * 60}{RESET}\n")


if __name__ == "__main__":
    main()
