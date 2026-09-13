#!/usr/bin/env python3
"""Download SROIE and CORD datasets for DataParse development.

SROIE: 1,000 scanned English receipts with OCR annotations + key fields
CORD:  ~11,000 Indonesian receipts — we download train split only (~800 images)

Usage:
    python scripts/download_datasets.py
"""

import json
import os
import sys
from pathlib import Path

def download_sroie(output_dir: Path):
    """Download SROIE dataset from Hugging Face."""
    from datasets import load_dataset

    print("📥 Downloading SROIE dataset from Hugging Face...")
    print("   Source: jsdnrs/ICDAR2019-SROIE")

    ds = load_dataset("jsdnrs/ICDAR2019-SROIE")

    # Save images and annotations
    for split_name, split_data in ds.items():
        split_dir = output_dir / split_name
        images_dir = split_dir / "images"
        annotations_dir = split_dir / "annotations"
        images_dir.mkdir(parents=True, exist_ok=True)
        annotations_dir.mkdir(parents=True, exist_ok=True)

        print(f"   Saving {split_name} split: {len(split_data)} samples...")

        for idx, sample in enumerate(split_data):
            # Save image
            img = sample.get("image")
            if img is not None:
                img_path = images_dir / f"{idx:04d}.png"
                img.save(str(img_path))

            # Save annotation as JSON
            anno = {k: v for k, v in sample.items() if k != "image"}
            anno_path = annotations_dir / f"{idx:04d}.json"
            with open(anno_path, "w") as f:
                json.dump(anno, f, indent=2, default=str)

    print(f"   ✅ SROIE saved to {output_dir}")
    return True


def download_cord(output_dir: Path, max_samples: int = 200):
    """Download CORD v2 dataset (subset) from Hugging Face."""
    from datasets import load_dataset

    print(f"\n📥 Downloading CORD v2 dataset (first {max_samples} samples)...")
    print("   Source: naver-clova-ix/cord-v2")

    ds = load_dataset("naver-clova-ix/cord-v2")

    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue

        split_data = ds[split_name]
        # Limit samples for dev
        n = min(len(split_data), max_samples if split_name == "train" else 50)

        split_dir = output_dir / split_name
        images_dir = split_dir / "images"
        annotations_dir = split_dir / "annotations"
        images_dir.mkdir(parents=True, exist_ok=True)
        annotations_dir.mkdir(parents=True, exist_ok=True)

        print(f"   Saving {split_name} split: {n}/{len(split_data)} samples...")

        for idx in range(n):
            sample = split_data[idx]

            # Save image
            img = sample.get("image")
            if img is not None:
                img_path = images_dir / f"{idx:04d}.png"
                img.save(str(img_path))

            # Save ground truth JSON
            gt = sample.get("ground_truth")
            if gt:
                anno_path = annotations_dir / f"{idx:04d}.json"
                # ground_truth is a JSON string in CORD
                try:
                    parsed = json.loads(gt) if isinstance(gt, str) else gt
                except (json.JSONDecodeError, TypeError):
                    parsed = {"raw": gt}
                with open(anno_path, "w") as f:
                    json.dump(parsed, f, indent=2, default=str)

    print(f"   ✅ CORD v2 saved to {output_dir}")
    return True


def main():
    project_root = Path(__file__).parent.parent
    sroie_dir = project_root / "data" / "datasets" / "sroie"
    cord_dir = project_root / "data" / "datasets" / "cord"

    print("=" * 60)
    print("DataParse — Dataset Downloader")
    print("=" * 60)

    # Download SROIE
    try:
        download_sroie(sroie_dir)
    except Exception as e:
        print(f"   ❌ SROIE download failed: {e}")
        print("   You can manually download from: https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE")

    # Download CORD (subset for dev)
    try:
        download_cord(cord_dir, max_samples=200)
    except Exception as e:
        print(f"   ❌ CORD download failed: {e}")
        print("   You can manually download from: https://huggingface.co/datasets/naver-clova-ix/cord-v2")

    # Summary
    print("\n" + "=" * 60)
    print("Dataset Summary:")

    for name, path in [("SROIE", sroie_dir), ("CORD", cord_dir)]:
        if path.exists():
            img_count = sum(1 for _ in path.rglob("*.png"))
            anno_count = sum(1 for _ in path.rglob("*.json"))
            size_mb = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1024 / 1024
            print(f"  {name}: {img_count} images, {anno_count} annotations, {size_mb:.1f} MB")
        else:
            print(f"  {name}: Not downloaded")

    print("=" * 60)


if __name__ == "__main__":
    main()
