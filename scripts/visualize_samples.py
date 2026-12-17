#!/usr/bin/env python3
"""
DataParse — Sample Visualization Script

Renders sample receipt images with bounding-box overlays from
CORD v2 annotations. Saves annotated images to data/processed/visualizations/.

Usage:
    python scripts/visualize_samples.py
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CORD_DATA_DIR, SROIE_DATA_DIR, PROCESSED_DATA_DIR

VIZ_DIR = PROCESSED_DATA_DIR / "visualizations"

# Color palette for different field categories
COLORS = {
    "menu": (0, 200, 80),       # Green for line items
    "sub_total": (255, 165, 0),  # Orange for subtotal
    "total": (255, 50, 50),     # Red for total
    "void_menu": (150, 150, 150),  # Gray for void items
    "default": (50, 150, 255),  # Blue for other fields
}

GREEN = "\033[92m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"


def draw_cord_bboxes(image_path: Path, annotation_path: Path, output_path: Path):
    """Draw bounding boxes from CORD annotation onto the image."""
    img = cv2.imread(str(image_path))
    if img is None:
        return False

    h, w = img.shape[:2]

    with open(annotation_path) as f:
        data = json.load(f)

    # CORD v2 has 'valid_line' with word-level bounding boxes
    valid_lines = data.get("valid_line", [])

    for line in valid_lines:
        words = line.get("words", [])
        category = line.get("category", "default")
        color = COLORS.get(category, COLORS["default"])

        for word in words:
            quad = word.get("quad", {})
            if not quad:
                continue

            # Quad contains x1,y1 through x4,y4 (four corners)
            pts = []
            for i in range(1, 5):
                x = int(quad.get(f"x{i}", 0))
                y = int(quad.get(f"y{i}", 0))
                pts.append([x, y])

            if len(pts) == 4:
                pts_np = np.array(pts, np.int32).reshape((-1, 1, 2))
                cv2.polylines(img, [pts_np], True, color, 2)

                # Put text label
                text = word.get("text", "")
                if text and len(text) < 30:
                    cv2.putText(
                        img, text,
                        (pts[0][0], pts[0][1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1
                    )

    # Draw legend
    y_offset = 20
    for label, color in COLORS.items():
        if label == "default":
            continue
        cv2.rectangle(img, (w - 200, y_offset - 12), (w - 185, y_offset + 2), color, -1)
        cv2.putText(img, label, (w - 180, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        y_offset += 20

    cv2.imwrite(str(output_path), img)
    return True


def draw_sroie_sample(image_path: Path, annotation_path: Path, output_path: Path):
    """Draw SROIE annotation info overlaid on the image."""
    img = cv2.imread(str(image_path))
    if img is None:
        return False

    h, w = img.shape[:2]

    with open(annotation_path) as f:
        data = json.load(f)

    # SROIE has word-level bounding boxes in various formats
    # Draw any bounding box data available
    words = data.get("words", [])
    bboxes = data.get("bboxes", [])

    if bboxes:
        for i, bbox in enumerate(bboxes):
            if len(bbox) == 4:
                x0, y0, x1, y1 = [int(v) for v in bbox]
                cv2.rectangle(img, (x0, y0), (x1, y1), (50, 150, 255), 1)
                if i < len(words):
                    text = str(words[i])[:20]
                    cv2.putText(img, text, (x0, y0 - 3),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (50, 150, 255), 1)

    # Overlay key extraction fields as a panel
    key_fields = {}
    for field in ["company", "date", "address", "total"]:
        if field in data:
            key_fields[field] = str(data[field])[:50]

    if key_fields:
        panel_h = 30 + len(key_fields) * 25
        panel = np.zeros((panel_h, w, 3), dtype=np.uint8)
        panel[:] = (40, 40, 40)

        y_pos = 20
        cv2.putText(panel, "SROIE Key Fields:", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        y_pos += 25
        for field, value in key_fields.items():
            cv2.putText(panel, f"{field}: {value}", (20, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y_pos += 22

        img = np.vstack([panel, img])

    cv2.imwrite(str(output_path), img)
    return True


def main():
    print(f"\n{BOLD}{'=' * 60}{RESET}")
    print(f"{BOLD}  DataParse — Sample Visualizer{RESET}")
    print(f"{BOLD}{'=' * 60}{RESET}")

    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    cord_viz_dir = VIZ_DIR / "cord"
    sroie_viz_dir = VIZ_DIR / "sroie"
    cord_viz_dir.mkdir(exist_ok=True)
    sroie_viz_dir.mkdir(exist_ok=True)

    # ── Visualize CORD samples ─────────────────────────────
    print(f"\n{BOLD}{CYAN}  CORD v2 Samples:{RESET}")
    cord_train_imgs = sorted((CORD_DATA_DIR / "train" / "images").glob("*.png"))
    cord_train_anns = sorted((CORD_DATA_DIR / "train" / "annotations").glob("*.json"))

    num_cord_samples = min(8, len(cord_train_imgs))
    cord_success = 0
    for i in range(num_cord_samples):
        output = cord_viz_dir / f"cord_sample_{i:02d}.png"
        if draw_cord_bboxes(cord_train_imgs[i], cord_train_anns[i], output):
            cord_success += 1
            print(f"    {GREEN}✓{RESET} Saved {output.name}")
        else:
            print(f"    ✗ Failed to process {cord_train_imgs[i].name}")

    # ── Visualize SROIE samples ────────────────────────────
    print(f"\n{BOLD}{CYAN}  SROIE Samples:{RESET}")
    sroie_splits = sorted(SROIE_DATA_DIR.iterdir())

    sroie_success = 0
    for split_dir in sroie_splits:
        if not split_dir.is_dir():
            continue
        imgs = sorted((split_dir / "images").glob("*.png"))[:4]
        anns = sorted((split_dir / "annotations").glob("*.json"))[:4]

        for i, (img_path, ann_path) in enumerate(zip(imgs, anns)):
            output = sroie_viz_dir / f"sroie_{split_dir.name}_{i:02d}.png"
            if draw_sroie_sample(img_path, ann_path, output):
                sroie_success += 1
                print(f"    {GREEN}✓{RESET} Saved {output.name}")

    # Summary
    total = cord_success + sroie_success
    print(f"\n{BOLD}{'─' * 60}{RESET}")
    print(f"  {GREEN}{BOLD}Visualizations saved: {total} images{RESET}")
    print(f"  Location: {VIZ_DIR}")
    print(f"  CORD:  {cord_viz_dir}/ ({cord_success} files)")
    print(f"  SROIE: {sroie_viz_dir}/ ({sroie_success} files)")
    print(f"\n  {CYAN}Open these images to inspect bounding-box quality.{RESET}\n")


if __name__ == "__main__":
    main()
