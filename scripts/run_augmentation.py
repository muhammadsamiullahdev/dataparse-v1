#!/usr/bin/env python3
"""
DataParse — Augmented Dataset Generator

Generates augmented variants of CORD + SROIE training images
and creates a visual gallery showing the original + augmented copies.

Usage:
    python scripts/run_augmentation.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CORD_DATA_DIR, SROIE_DATA_DIR, AUGMENTED_DATA_DIR
from src.preprocessing.augmentation import (
    AugmentConfig,
    augment_image,
    generate_augmented_variants,
)

GREEN = "\033[92m"
RED = "\033[91m"
CYAN = "\033[96m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"

GALLERY_DIR = AUGMENTED_DATA_DIR / "gallery"
VARIANTS_PER_IMAGE = 3


def create_gallery_strip(
    original: np.ndarray,
    variants: list,
    output_path: Path,
    img_name: str,
):
    """Create a horizontal gallery: original + N augmented variants."""
    target_h = 500
    images = [original] + [v.image for v in variants]
    labels = ["ORIGINAL"] + [
        "\n".join(v.transforms_applied[:3]) for v in variants
    ]

    resized = []
    for img in images:
        h, w = img.shape[:2]
        scale = target_h / h
        resized.append(
            cv2.resize(img, (int(w * scale), target_h), interpolation=cv2.INTER_AREA)
        )

    # Create header
    total_w = sum(r.shape[1] for r in resized) + (len(resized) - 1) * 4
    header_h = 60
    header = np.zeros((header_h, total_w, 3), dtype=np.uint8)
    header[:] = (25, 25, 25)
    cv2.putText(
        header, f"Augmentation Gallery: {img_name}",
        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2,
    )

    # Stitch images horizontally with small gaps
    gap = np.zeros((target_h, 4, 3), dtype=np.uint8)
    gap[:] = (60, 60, 60)

    strips = []
    x_offset = 0
    for i, (img_r, label) in enumerate(zip(resized, labels)):
        # Add label bar below each image
        label_bar = np.zeros((45, img_r.shape[1], 3), dtype=np.uint8)
        label_bar[:] = (35, 35, 35)
        color = (100, 100, 255) if i == 0 else (100, 255, 100)
        # Truncate label for display
        display_label = label.replace("\n", " | ")[:50]
        cv2.putText(
            label_bar, display_label,
            (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1,
        )
        strips.append(np.vstack([img_r, label_bar]))
        if i < len(resized) - 1:
            strips.append(np.vstack([gap, np.zeros((45, 4, 3), dtype=np.uint8)]))

    row = np.hstack(strips)

    # Pad header to match width
    if header.shape[1] != row.shape[1]:
        header = cv2.resize(header, (row.shape[1], header_h))

    final = np.vstack([header, row])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), final)


def augment_dataset(
    source_dir: Path,
    dataset_name: str,
    num_source_images: int = 20,
    variants_per_image: int = VARIANTS_PER_IMAGE,
):
    """Augment a subset of images from a dataset split."""
    images_dir = source_dir / "train" / "images"
    if not images_dir.exists():
        print(f"  {RED}✗ Not found: {images_dir}{RESET}")
        return 0

    output_dir = AUGMENTED_DATA_DIR / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    gallery_dir = GALLERY_DIR / dataset_name
    gallery_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(images_dir.glob("*.png"))[:num_source_images]
    total_generated = 0

    print(f"\n  {BOLD}{CYAN}Augmenting {dataset_name} ({len(image_paths)} source images × {variants_per_image} variants):{RESET}")

    for idx, img_path in enumerate(image_paths):
        original = cv2.imread(str(img_path))
        if original is None:
            print(f"    {RED}✗{RESET} Failed to load {img_path.name}")
            continue

        variants = generate_augmented_variants(
            original,
            num_variants=variants_per_image,
            base_seed=idx * 100,
        )

        # Save augmented images
        for v_idx, variant in enumerate(variants):
            stem = img_path.stem
            out_path = output_dir / f"{stem}_aug{v_idx:02d}.png"
            variant.save(out_path)
            total_generated += 1

        # Create gallery for first 5 images
        if idx < 5:
            gallery_path = gallery_dir / f"gallery_{img_path.stem}.png"
            create_gallery_strip(original, variants, gallery_path, img_path.name)

        transforms_summary = " | ".join(
            [", ".join(v.transforms_applied[:2]) for v in variants]
        )
        if len(transforms_summary) > 70:
            transforms_summary = transforms_summary[:67] + "..."
        print(f"    {GREEN}✓{RESET} {img_path.name} → {variants_per_image} variants  [{DIM}{transforms_summary}{RESET}]")

    return total_generated


def main():
    print(f"\n{BOLD}{'=' * 60}{RESET}")
    print(f"{BOLD}  DataParse — Augmented Dataset Generator{RESET}")
    print(f"{BOLD}{'=' * 60}{RESET}")

    AUGMENTED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    cord_count = augment_dataset(CORD_DATA_DIR, "cord", num_source_images=20)
    sroie_count = augment_dataset(SROIE_DATA_DIR, "sroie", num_source_images=20)

    total = cord_count + sroie_count

    print(f"\n{BOLD}{'─' * 60}{RESET}")
    print(f"  {GREEN}{BOLD}Augmentation Complete!{RESET}")
    print(f"  CORD:  {cord_count} augmented images")
    print(f"  SROIE: {sroie_count} augmented images")
    print(f"  Total: {total} augmented images generated")
    print(f"\n  Augmented images: {AUGMENTED_DATA_DIR}")
    print(f"  Visual galleries: {GALLERY_DIR}")
    print(f"  {CYAN}Open gallery images to inspect augmentation quality.{RESET}\n")


if __name__ == "__main__":
    main()
