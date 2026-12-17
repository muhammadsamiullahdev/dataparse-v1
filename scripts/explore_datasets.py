#!/usr/bin/env python3
"""
DataParse — Dataset Exploration Script

Analyzes downloaded CORD v2 and SROIE datasets:
- Sample counts per split
- Image dimensions and file sizes
- Annotation schema/structure
- Field coverage statistics
- Key extraction targets (vendor, date, totals, line items)

Usage:
    python scripts/explore_datasets.py
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CORD_DATA_DIR, SROIE_DATA_DIR

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def explore_cord():
    """Analyze CORD v2 dataset structure and annotation format."""
    print(f"\n{BOLD}{CYAN}{'=' * 60}{RESET}")
    print(f"{BOLD}{CYAN}  CORD v2 — Dataset Exploration{RESET}")
    print(f"{BOLD}{CYAN}{'=' * 60}{RESET}")

    if not CORD_DATA_DIR.exists():
        print(f"  {RED}✗ CORD data not found at {CORD_DATA_DIR}{RESET}")
        return

    total_images = 0
    all_widths = []
    all_heights = []
    all_sizes_kb = []
    annotation_keys = Counter()
    gt_keys = Counter()
    line_item_counts = []

    for split_dir in sorted(CORD_DATA_DIR.iterdir()):
        if not split_dir.is_dir():
            continue

        images_dir = split_dir / "images"
        annotations_dir = split_dir / "annotations"

        if not images_dir.exists():
            continue

        images = sorted(images_dir.glob("*.png"))
        annotations = sorted(annotations_dir.glob("*.json"))

        print(f"\n  {BOLD}Split: {split_dir.name}{RESET}")
        print(f"    Images:      {len(images)}")
        print(f"    Annotations: {len(annotations)}")
        total_images += len(images)

        # Sample image dimensions
        for img_path in images[:50]:  # Sample first 50
            try:
                img = Image.open(img_path)
                all_widths.append(img.width)
                all_heights.append(img.height)
                all_sizes_kb.append(img_path.stat().st_size / 1024)
            except Exception:
                pass

        # Analyze annotation structure
        for ann_path in annotations[:20]:  # Sample first 20
            try:
                with open(ann_path) as f:
                    data = json.load(f)

                # Top-level keys
                for key in data.keys():
                    annotation_keys[key] += 1

                # Parse ground truth structure
                gt = data.get("gt_parse", data)
                if isinstance(gt, dict):
                    for key in gt.keys():
                        gt_keys[key] += 1

                    # Count line items if present
                    for key in ["menu", "line_items", "items"]:
                        if key in gt and isinstance(gt[key], list):
                            line_item_counts.append(len(gt[key]))
            except Exception:
                pass

        # Show sample annotation
        if annotations:
            print(f"\n    {BOLD}Sample annotation ({annotations[0].name}):{RESET}")
            with open(annotations[0]) as f:
                sample = json.load(f)
            _print_json_structure(sample, indent=6, max_depth=3)

    # Summary statistics
    print(f"\n  {BOLD}{'─' * 50}{RESET}")
    print(f"  {BOLD}CORD v2 Summary:{RESET}")
    print(f"    Total images: {total_images}")

    if all_widths:
        print(f"    Image dimensions:")
        print(f"      Width:  min={min(all_widths)}, max={max(all_widths)}, avg={sum(all_widths)//len(all_widths)}")
        print(f"      Height: min={min(all_heights)}, max={max(all_heights)}, avg={sum(all_heights)//len(all_heights)}")
        print(f"      Size:   min={min(all_sizes_kb):.0f}KB, max={max(all_sizes_kb):.0f}KB, avg={sum(all_sizes_kb)/len(all_sizes_kb):.0f}KB")

    if annotation_keys:
        print(f"    Top-level annotation keys: {dict(annotation_keys)}")

    if gt_keys:
        print(f"    Ground truth fields: {dict(gt_keys)}")

    if line_item_counts:
        print(f"    Line items per receipt: min={min(line_item_counts)}, max={max(line_item_counts)}, avg={sum(line_item_counts)/len(line_item_counts):.1f}")


def explore_sroie():
    """Analyze SROIE dataset structure and annotation format."""
    print(f"\n{BOLD}{CYAN}{'=' * 60}{RESET}")
    print(f"{BOLD}{CYAN}  SROIE — Dataset Exploration{RESET}")
    print(f"{BOLD}{CYAN}{'=' * 60}{RESET}")

    if not SROIE_DATA_DIR.exists():
        print(f"  {RED}✗ SROIE data not found at {SROIE_DATA_DIR}{RESET}")
        return

    total_images = 0
    all_widths = []
    all_heights = []
    all_sizes_kb = []
    field_presence = Counter()
    field_examples = defaultdict(list)

    for split_dir in sorted(SROIE_DATA_DIR.iterdir()):
        if not split_dir.is_dir():
            continue

        images_dir = split_dir / "images"
        annotations_dir = split_dir / "annotations"

        if not images_dir.exists():
            continue

        images = sorted(images_dir.glob("*.png"))
        annotations = sorted(annotations_dir.glob("*.json"))

        print(f"\n  {BOLD}Split: {split_dir.name}{RESET}")
        print(f"    Images:      {len(images)}")
        print(f"    Annotations: {len(annotations)}")
        total_images += len(images)

        # Sample image dimensions
        for img_path in images[:50]:
            try:
                img = Image.open(img_path)
                all_widths.append(img.width)
                all_heights.append(img.height)
                all_sizes_kb.append(img_path.stat().st_size / 1024)
            except Exception:
                pass

        # Analyze annotation structure
        for ann_path in annotations[:20]:
            try:
                with open(ann_path) as f:
                    data = json.load(f)

                for key, val in data.items():
                    field_presence[key] += 1
                    if len(field_examples[key]) < 3 and val:
                        field_examples[key].append(str(val)[:80])
            except Exception:
                pass

        # Show sample annotation
        if annotations:
            print(f"\n    {BOLD}Sample annotation ({annotations[0].name}):{RESET}")
            with open(annotations[0]) as f:
                sample = json.load(f)
            _print_json_structure(sample, indent=6, max_depth=3)

    # Summary
    print(f"\n  {BOLD}{'─' * 50}{RESET}")
    print(f"  {BOLD}SROIE Summary:{RESET}")
    print(f"    Total images: {total_images}")

    if all_widths:
        print(f"    Image dimensions:")
        print(f"      Width:  min={min(all_widths)}, max={max(all_widths)}, avg={sum(all_widths)//len(all_widths)}")
        print(f"      Height: min={min(all_heights)}, max={max(all_heights)}, avg={sum(all_heights)//len(all_heights)}")
        print(f"      Size:   min={min(all_sizes_kb):.0f}KB, max={max(all_sizes_kb):.0f}KB, avg={sum(all_sizes_kb)/len(all_sizes_kb):.0f}KB")

    if field_presence:
        print(f"    Fields found: {dict(field_presence)}")

    if field_examples:
        print(f"\n    {BOLD}Field examples:{RESET}")
        for field, examples in field_examples.items():
            print(f"      {field}:")
            for ex in examples[:2]:
                print(f"        → {DIM}{ex}{RESET}")


def _print_json_structure(obj, indent=0, max_depth=3, current_depth=0):
    """Pretty-print JSON structure showing types and sample values."""
    prefix = " " * indent
    if current_depth >= max_depth:
        print(f"{prefix}{DIM}...{RESET}")
        return

    if isinstance(obj, dict):
        for key, val in list(obj.items())[:8]:  # Limit keys shown
            if isinstance(val, dict):
                print(f"{prefix}{YELLOW}{key}{RESET}: {{...}} ({len(val)} keys)")
            elif isinstance(val, list):
                print(f"{prefix}{YELLOW}{key}{RESET}: [...] ({len(val)} items)")
                if val and isinstance(val[0], dict) and current_depth < max_depth - 1:
                    print(f"{prefix}  Item[0] keys: {list(val[0].keys())[:6]}")
            else:
                val_str = str(val)[:60]
                print(f"{prefix}{YELLOW}{key}{RESET}: {val_str}")
        if len(obj) > 8:
            print(f"{prefix}{DIM}... and {len(obj) - 8} more keys{RESET}")
    elif isinstance(obj, list):
        print(f"{prefix}[{len(obj)} items]")
        if obj and isinstance(obj[0], dict):
            print(f"{prefix}  Item[0] keys: {list(obj[0].keys())[:6]}")


def main():
    print(f"\n{BOLD}{'=' * 60}{RESET}")
    print(f"{BOLD}  DataParse — Dataset Explorer{RESET}")
    print(f"{BOLD}{'=' * 60}{RESET}")

    explore_cord()
    explore_sroie()

    print(f"\n{BOLD}{GREEN}  Exploration complete!{RESET}\n")


if __name__ == "__main__":
    main()
