#!/usr/bin/env python3
"""
DataParse — Training Data Preparation Script

Converts CORD v2 and SROIE datasets into a unified training format
for Granite-Docling fine-tuning. Creates train/val/test JSONL splits.

Usage:
    python scripts/prepare_training_data.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CORD_DATA_DIR, SROIE_DATA_DIR, DATA_DIR
from src.model.data_formatter import (
    convert_cord_annotation,
    convert_sroie_annotation,
    format_dataset,
)

GREEN = "\033[92m"
RED = "\033[91m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"

OUTPUT_DIR = DATA_DIR / "training"


def process_cord() -> dict[str, list[dict]]:
    """Process all CORD splits."""
    print(f"\n{BOLD}{CYAN}  Processing CORD v2:{RESET}")
    splits = {}

    for split_name in ["train", "validation", "test"]:
        split_dir = CORD_DATA_DIR / split_name
        images_dir = split_dir / "images"
        annotations_dir = split_dir / "annotations"

        if not annotations_dir.exists():
            print(f"    {YELLOW}⚠ Split '{split_name}' not found{RESET}")
            continue

        samples = format_dataset(
            images_dir, annotations_dir,
            convert_cord_annotation, "cord"
        )

        # Map CORD's "validation" → our "val"
        key = "val" if split_name == "validation" else split_name
        splits[key] = samples
        print(f"    {GREEN}✓{RESET} {split_name}: {len(samples)} samples converted")

        # Show sample stats
        if samples:
            sample = json.loads(samples[0]["conversations"][1]["content"])
            items = len(sample.get("line_items", []))
            total = sample.get("financial_summary", {}).get("grand_total", 0)
            print(f"      Example: {items} line items, total={total}")

    return splits


def process_sroie() -> dict[str, list[dict]]:
    """Process all SROIE splits."""
    print(f"\n{BOLD}{CYAN}  Processing SROIE:{RESET}")
    splits = {}

    for split_name in ["train", "test"]:
        split_dir = SROIE_DATA_DIR / split_name
        images_dir = split_dir / "images"
        annotations_dir = split_dir / "annotations"

        if not annotations_dir.exists():
            print(f"    {YELLOW}⚠ Split '{split_name}' not found{RESET}")
            continue

        samples = format_dataset(
            images_dir, annotations_dir,
            convert_sroie_annotation, "sroie"
        )
        splits[split_name] = samples
        print(f"    {GREEN}✓{RESET} {split_name}: {len(samples)} samples converted")

        # Show sample stats
        if samples:
            sample = json.loads(samples[0]["conversations"][1]["content"])
            vendor = sample.get("vendor", {}).get("name", "N/A")
            total = sample.get("financial_summary", {}).get("grand_total", 0)
            print(f"      Example: vendor='{vendor[:30]}', total={total}")

    return splits


def merge_and_save(
    cord_splits: dict[str, list],
    sroie_splits: dict[str, list],
):
    """Merge CORD and SROIE splits and save as JSONL files."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    merged = {}

    # CORD has train/val/test; SROIE has train/test
    # For SROIE val: carve out 15% of SROIE train as val
    sroie_train = sroie_splits.get("train", [])
    sroie_val_size = max(1, int(len(sroie_train) * 0.15))
    sroie_val = sroie_train[:sroie_val_size]
    sroie_train_actual = sroie_train[sroie_val_size:]

    merged["train"] = cord_splits.get("train", []) + sroie_train_actual
    merged["val"] = cord_splits.get("val", []) + sroie_val
    merged["test"] = cord_splits.get("test", []) + sroie_splits.get("test", [])

    print(f"\n{BOLD}{CYAN}  Merged Split Statistics:{RESET}")

    total_samples = 0
    for split_name, samples in merged.items():
        output_path = OUTPUT_DIR / f"{split_name}.jsonl"

        with open(output_path, "w") as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")

        total_samples += len(samples)

        # Count source breakdown
        cord_count = sum(1 for s in samples if "cord" in s["image_path"])
        sroie_count = sum(1 for s in samples if "sroie" in s["image_path"])

        print(f"    {GREEN}✓{RESET} {split_name:5s}: {len(samples):4d} samples "
              f"(CORD: {cord_count}, SROIE: {sroie_count}) → {output_path.name}")

    # Save a sample for inspection
    sample_path = OUTPUT_DIR / "sample_inspection.json"
    with open(sample_path, "w") as f:
        # Take first sample from each split
        inspection = {}
        for split_name, samples in merged.items():
            if samples:
                inspection[f"{split_name}_example"] = samples[0]
        json.dump(inspection, f, indent=2, ensure_ascii=False)

    print(f"\n    Total: {total_samples} training samples")
    print(f"    Sample inspection: {sample_path}")

    return merged


def print_quality_report(merged: dict):
    """Print a quality report on the formatted data."""
    print(f"\n{BOLD}{CYAN}  Data Quality Report:{RESET}")

    for split_name, samples in merged.items():
        has_line_items = 0
        has_total = 0
        has_vendor = 0
        item_counts = []

        for s in samples:
            extraction = json.loads(s["conversations"][1]["content"])
            items = extraction.get("line_items", [])
            total = extraction.get("financial_summary", {}).get("grand_total", 0)
            vendor = extraction.get("vendor", {}).get("name", "")

            if items:
                has_line_items += 1
                item_counts.append(len(items))
            if total > 0:
                has_total += 1
            if vendor:
                has_vendor += 1

        n = len(samples)
        print(f"\n    {BOLD}{split_name}:{RESET} ({n} samples)")
        print(f"      Has line items: {has_line_items}/{n} ({100*has_line_items/n:.0f}%)")
        print(f"      Has total:      {has_total}/{n} ({100*has_total/n:.0f}%)")
        print(f"      Has vendor:     {has_vendor}/{n} ({100*has_vendor/n:.0f}%)")
        if item_counts:
            print(f"      Line items/receipt: min={min(item_counts)}, "
                  f"max={max(item_counts)}, avg={sum(item_counts)/len(item_counts):.1f}")


def main():
    print(f"\n{BOLD}{'=' * 60}{RESET}")
    print(f"{BOLD}  DataParse — Training Data Preparation{RESET}")
    print(f"{BOLD}{'=' * 60}{RESET}")

    cord_splits = process_cord()
    sroie_splits = process_sroie()
    merged = merge_and_save(cord_splits, sroie_splits)
    print_quality_report(merged)

    print(f"\n{BOLD}{'─' * 60}{RESET}")
    print(f"  {GREEN}{BOLD}Training data ready!{RESET}")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  Files: train.jsonl, val.jsonl, test.jsonl")
    print(f"  {CYAN}Upload these + images to Colab for Week 6 fine-tuning.{RESET}\n")


if __name__ == "__main__":
    main()
