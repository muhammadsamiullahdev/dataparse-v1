"""
DataParse — Prepare Instruction LLM Fine-Tuning Dataset (Phase 2)

Converts ground-truth OCR text and structured JSON completions from CORD and SROIE
into the standard ChatML format required for fine-tuning Qwen2.5-1.5B-Instruct.

Output:
- data/llm_dataset/train.jsonl (1,421 samples)
- data/llm_dataset/val.jsonl   (100 samples)
- data/llm_dataset/test.jsonl  (447 samples)
- data/llm_dataset/dataparse_llm_data.zip (Ready for Molab upload)
"""

from __future__ import annotations

import json
import logging
import zipfile
from pathlib import Path
from typing import Any, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("prepare_llm_dataset")

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "llm_dataset"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = (
    "You are DataParse AI, an expert financial document intelligence system. "
    "Your task is to extract structured receipt data from the provided OCR text into valid JSON. "
    "Extract: vendor (name), invoice_details (invoice_number, date, currency, address), "
    "line_items (list of objects with line_number, description, quantity, unit_price, total_price), "
    "and financial_summary (subtotal, discount_amount, tax_amount, tip_amount, shipping_amount, grand_total). "
    "Ensure all numbers match the receipt arithmetic. Output ONLY valid, parseable JSON."
)

USER_PROMPT_TEMPLATE = (
    "Extract all structured financial data from this receipt OCR text into JSON:\n"
    "---\n"
    "{ocr_text}\n"
    "---"
)


def get_ocr_lines_for_image(img_path_str: str) -> Optional[list[str]]:
    """Load line-level OCR annotations matching an image."""
    p = Path(img_path_str)
    stem = p.stem

    # CORD dataset
    if "cord" in str(p):
        split = "train" if "train" in str(p) else ("val" if "val" in str(p) else "test")
        if split == "val":
            split = "validation"
        ann_p = ROOT / "data" / "raw" / "cord" / split / "annotations" / f"{stem}.json"
        if ann_p.exists():
            try:
                with open(ann_p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                lines = []
                for vl in d.get("valid_line", []):
                    w_list = [w["text"] for w in vl.get("words", []) if w.get("text")]
                    if w_list:
                        lines.append(" ".join(w_list).strip())
                return [l for l in lines if l]
            except Exception:
                pass

    # SROIE dataset
    elif "sroie" in str(p):
        split = "train" if "train" in str(p) else "test"
        ann_p = ROOT / "data" / "raw" / "sroie" / split / "annotations" / f"{stem}.json"
        if ann_p.exists():
            try:
                with open(ann_p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                raw_lines = d.get("objects", {}).get("text", [])
                return [str(l).strip() for l in raw_lines if str(l).strip()]
            except Exception:
                pass

    return None


def clean_completion(raw_completion: str) -> str:
    """Ensure completion is compact, valid JSON without extra markdown fencing."""
    try:
        obj = json.loads(raw_completion)
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return raw_completion.strip()


def build_chat_sample(ocr_lines: list[str], completion_str: str) -> dict[str, Any]:
    """Format OCR lines and target JSON into standard ChatML conversation."""
    numbered_ocr = "\n".join(f"L{idx:02d}: {line}" for idx, line in enumerate(ocr_lines, 1))
    user_content = USER_PROMPT_TEMPLATE.format(ocr_text=numbered_ocr)
    clean_target = clean_completion(completion_str)

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": clean_target},
        ]
    }


def process_split(split_name: str) -> Path:
    """Process a dataset split (train, val, test) into ChatML JSONL."""
    in_file = ROOT / "data" / "formatted" / f"{split_name}_pairs.jsonl"
    out_file = OUT_DIR / f"{split_name}.jsonl"

    if not in_file.exists():
        raise FileNotFoundError(f"Source file not found: {in_file}")

    logger.info("Processing %s split from %s …", split_name, in_file.name)
    written_count = 0

    with open(in_file, "r", encoding="utf-8") as fin, open(out_file, "w", encoding="utf-8") as fout:
        for line in fin:
            data = json.loads(line)
            img_path = data.get("image_path", "")
            completion = data.get("completion", "")

            ocr_lines = get_ocr_lines_for_image(img_path)
            if not ocr_lines or not completion:
                continue

            sample = build_chat_sample(ocr_lines, completion)
            fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
            written_count += 1

    logger.info("✓ Wrote %d samples to %s", written_count, out_file)
    return out_file


def create_zip_archive(files: list[Path]) -> Path:
    """Create a single zip archive containing all splits for Molab upload."""
    zip_path = OUT_DIR / "dataparse_llm_data.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, arcname=f.name)
    logger.info("✓ Created Molab upload archive: %s (%.2f KB)", zip_path, zip_path.stat().st_size / 1024)
    return zip_path


def main():
    logger.info("Starting dataset generation for Qwen2.5-1.5B-Instruct fine-tuning …")
    generated_files = []
    for split in ["train", "val", "test"]:
        p = process_split(split)
        generated_files.append(p)

    zip_archive = create_zip_archive(generated_files)
    print("\n" + "=" * 60)
    print("  DataParse — LLM Dataset Generation Complete!")
    print("=" * 60)
    print(f"  Training samples   : {sum(1 for _ in open(OUT_DIR / 'train.jsonl'))}")
    print(f"  Validation samples : {sum(1 for _ in open(OUT_DIR / 'val.jsonl'))}")
    print(f"  Test samples       : {sum(1 for _ in open(OUT_DIR / 'test.jsonl'))}")
    print(f"  Zip Archive        : {zip_archive}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

