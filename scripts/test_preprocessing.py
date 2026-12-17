#!/usr/bin/env python3
"""
DataParse — Preprocessing Pipeline Test Script

Runs the full preprocessing pipeline on sample images from CORD
and SROIE datasets, creating side-by-side before/after comparisons.

Usage:
    python scripts/test_preprocessing.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CORD_DATA_DIR, SROIE_DATA_DIR, PROCESSED_DATA_DIR
from src.preprocessing.pipeline import preprocess_image

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"

OUTPUT_DIR = PROCESSED_DATA_DIR / "preprocessing_tests"


def create_comparison(
    original_path: Path,
    result,
    output_path: Path,
):
    """Create a side-by-side before/after comparison image."""
    original = cv2.imread(str(original_path))
    processed = result.image

    # Resize both to same height for comparison
    target_h = 800
    orig_h, orig_w = original.shape[:2]
    orig_scale = target_h / orig_h
    orig_resized = cv2.resize(
        original, (int(orig_w * orig_scale), target_h), interpolation=cv2.INTER_AREA
    )

    proc_h, proc_w = processed.shape[:2]
    proc_scale = target_h / proc_h
    proc_resized = cv2.resize(
        processed, (int(proc_w * proc_scale), target_h), interpolation=cv2.INTER_AREA
    )

    # Create header bar
    total_w = orig_resized.shape[1] + proc_resized.shape[1] + 20  # 20px gap
    header_h = 50
    header = np.zeros((header_h, total_w, 3), dtype=np.uint8)
    header[:] = (30, 30, 30)

    # Labels
    cv2.putText(
        header, "ORIGINAL", (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 100, 255), 2
    )
    cv2.putText(
        header, "PREPROCESSED", (orig_resized.shape[1] + 30, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 255, 100), 2
    )

    # Steps applied label
    steps_text = " → ".join(result.steps_applied)
    if len(steps_text) > 80:
        steps_text = steps_text[:77] + "..."
    cv2.putText(
        header, steps_text, (orig_resized.shape[1] + 30, 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1
    )

    # Create gap between images
    gap = np.zeros((target_h, 20, 3), dtype=np.uint8)
    gap[:] = (50, 50, 50)

    # Stack horizontally
    comparison = np.hstack([orig_resized, gap, proc_resized])

    # Add footer with stats
    footer_h = 40
    footer = np.zeros((footer_h, total_w, 3), dtype=np.uint8)
    footer[:] = (30, 30, 30)
    stats = (
        f"Original: {result.original_size[0]}x{result.original_size[1]}  |  "
        f"Final: {result.final_size[0]}x{result.final_size[1]}  |  "
        f"Deskew: {result.deskew_angle:.1f}deg"
    )
    cv2.putText(
        footer, stats, (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
    )

    # Stack vertically
    final = np.vstack([header, comparison, footer])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), final)
    return True


def main():
    print(f"\n{BOLD}{'=' * 60}{RESET}")
    print(f"{BOLD}  DataParse — Preprocessing Pipeline Test{RESET}")
    print(f"{BOLD}{'=' * 60}{RESET}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Process CORD samples ──────────────────────────────
    print(f"\n{BOLD}{CYAN}  Testing on CORD v2 samples:{RESET}")
    cord_images = sorted((CORD_DATA_DIR / "train" / "images").glob("*.png"))[:10]
    cord_success = 0

    for img_path in cord_images:
        try:
            result = preprocess_image(img_path)
            output = OUTPUT_DIR / "cord" / f"pp_{img_path.name}"
            comparison_output = OUTPUT_DIR / "cord" / f"compare_{img_path.name}"

            result.save(output)
            create_comparison(img_path, result, comparison_output)

            print(
                f"    {GREEN}✓{RESET} {img_path.name}: "
                f"{result.original_size} → {result.final_size}, "
                f"deskew={result.deskew_angle:.1f}°, "
                f"steps=[{', '.join(result.steps_applied)}]"
            )
            cord_success += 1
        except Exception as e:
            print(f"    {RED}✗{RESET} {img_path.name}: {e}")

    # ── Process SROIE samples ─────────────────────────────
    print(f"\n{BOLD}{CYAN}  Testing on SROIE samples:{RESET}")
    sroie_images = sorted((SROIE_DATA_DIR / "train" / "images").glob("*.png"))[:10]
    sroie_success = 0

    for img_path in sroie_images:
        try:
            result = preprocess_image(img_path)
            output = OUTPUT_DIR / "sroie" / f"pp_{img_path.name}"
            comparison_output = OUTPUT_DIR / "sroie" / f"compare_{img_path.name}"

            result.save(output)
            create_comparison(img_path, result, comparison_output)

            print(
                f"    {GREEN}✓{RESET} {img_path.name}: "
                f"{result.original_size} → {result.final_size}, "
                f"deskew={result.deskew_angle:.1f}°, "
                f"steps=[{', '.join(result.steps_applied)}]"
            )
            sroie_success += 1
        except Exception as e:
            print(f"    {RED}✗{RESET} {img_path.name}: {e}")

    # ── Also test with threshold mode ─────────────────────
    print(f"\n{BOLD}{CYAN}  Testing threshold mode (1 sample):{RESET}")
    if cord_images:
        try:
            result = preprocess_image(cord_images[0], do_threshold=True)
            output = OUTPUT_DIR / "threshold_example.png"
            comparison_output = OUTPUT_DIR / "compare_threshold.png"
            result.save(output)
            create_comparison(cord_images[0], result, comparison_output)
            print(
                f"    {GREEN}✓{RESET} Threshold mode: "
                f"steps=[{', '.join(result.steps_applied)}]"
            )
        except Exception as e:
            print(f"    {RED}✗{RESET} Threshold mode: {e}")

    # ── Summary ───────────────────────────────────────────
    total = cord_success + sroie_success
    print(f"\n{BOLD}{'─' * 60}{RESET}")
    print(f"  {GREEN}{BOLD}Results: {total}/20 images processed successfully{RESET}")
    print(f"  CORD:  {cord_success}/10")
    print(f"  SROIE: {sroie_success}/10")
    print(f"\n  Output: {OUTPUT_DIR}")
    print(f"  {CYAN}Open the 'compare_*.png' files to inspect before/after.{RESET}\n")


if __name__ == "__main__":
    main()
