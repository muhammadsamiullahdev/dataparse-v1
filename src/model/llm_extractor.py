"""
DataParse — Stage 2: Fine-Tuned Qwen2.5-1.5B Instruction LLM Extractor

Loads the fine-tuned LoRA adapter (trained on CORD & SROIE) on top of
Qwen2.5-1.5B-Instruct and converts raw reading-order OCR text into strictly
structured, valid JSON schemas.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ADAPTER_DIR = ROOT / "models" / "qwen2.5-receipt-adapter"
DEFAULT_BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM_PROMPT = (
    "You are DataParse AI, an expert financial document intelligence system. "
    "Your task is to extract structured receipt data from the provided OCR text into valid JSON. "
    "Extract: vendor (name), invoice_details (invoice_number, date, currency, address), "
    "line_items (list of objects with line_number, description, quantity, unit_price, total_price), "
    "and financial_summary (subtotal, discount_amount, tax_amount, tip_amount, shipping_amount, grand_total). "
    "Ensure all numbers match the receipt arithmetic. Output ONLY valid, parseable JSON."
)


def _clean_json_response(raw_text: str) -> dict[str, Any]:
    """Parse JSON from model response, handling markdown blocks or minor syntax artifacts."""
    if not raw_text:
        return {}

    text = raw_text.strip()
    if "```json" in text:
        text = text.split("```json")[-1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[-1].split("```")[0].strip()

    # Direct JSON parse attempt
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Balanced bracket extraction fallback
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    return {}


class QwenReceiptExtractor:
    """
    Stage 2 Cognition Engine powered by fine-tuned Qwen2.5-1.5B-Instruct.
    """

    def __init__(
        self,
        adapter_path: Path | str = DEFAULT_ADAPTER_DIR,
        base_model_id: str = DEFAULT_BASE_MODEL_ID,
        device: Optional[str] = None,
    ) -> None:
        self.adapter_path = Path(adapter_path)
        self.base_model_id = base_model_id

        # Determine target device
        if device:
            self.device = device
        elif torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        self.tokenizer = None
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        """Load tokenizer, base model, and fine-tuned LoRA adapter weights."""
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not self.adapter_path.exists():
            raise FileNotFoundError(
                f"LoRA adapter directory not found at: {self.adapter_path}\n"
                "Ensure qwen2.5-receipt-adapter is placed in the models directory."
            )

        logger.info("Loading Qwen tokenizer from %s …", self.adapter_path)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.adapter_path), trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info("Loading Qwen base model (%s) on %s …", self.base_model_id, self.device)
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        if self.device == "mps":
            dtype = torch.float32  # MPS float32 provides high precision & stability

        try:
            base_model = AutoModelForCausalLM.from_pretrained(
                self.base_model_id,
                torch_dtype=dtype,
                trust_remote_code=True,
                local_files_only=True,
            )
        except OSError:
            base_model = AutoModelForCausalLM.from_pretrained(
                self.base_model_id,
                torch_dtype=dtype,
                trust_remote_code=True,
            )
        base_model = base_model.to(self.device)

        logger.info("Applying fine-tuned LoRA adapter weights from %s …", self.adapter_path)
        self.model = PeftModel.from_pretrained(base_model, str(self.adapter_path))
        self.model.eval()
        logger.info("✓ Fine-tuned Qwen2.5-1.5B Cognition Engine ready on %s", self.device)

    def extract(self, ocr_text: str | Any) -> dict[str, Any]:
        """
        Extract structured receipt data from OCR text lines.
        Returns a dict adhering to DataParse schema and latency metadata.
        """
        if hasattr(ocr_text, "formatted_prompt_text"):
            formatted_text = ocr_text.formatted_prompt_text
        elif hasattr(ocr_text, "raw_text"):
            formatted_text = ocr_text.raw_text
        else:
            formatted_text = str(ocr_text)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Extract all structured financial data from this receipt OCR text into JSON:\n"
                    f"---\n"
                    f"{formatted_text}\n"
                    f"---"
                ),
            },
        ]

        prompt_str = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt_str, return_tensors="pt").to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=384,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        latency_ms = int((time.perf_counter() - t0) * 1000)

        input_len = inputs["input_ids"].shape[1] if isinstance(inputs, dict) else inputs.input_ids.shape[1]
        gen_tokens = outputs[0][input_len:]
        raw_output = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

        parsed_json = _clean_json_response(raw_output)
        return {
            "valid": bool(parsed_json),
            "json": parsed_json,
            "raw": raw_output,
            "latency_ms": latency_ms,
        }


# Thread-safe Singleton
_EXTRACTOR_INSTANCE: Optional[QwenReceiptExtractor] = None
_EXTRACTOR_LOCK = threading.Lock()


def get_llm_extractor(auto_load: bool = True) -> Optional[QwenReceiptExtractor]:
    """Return cached singleton of QwenReceiptExtractor."""
    global _EXTRACTOR_INSTANCE
    if _EXTRACTOR_INSTANCE is not None:
        return _EXTRACTOR_INSTANCE
    if not auto_load:
        return None
    with _EXTRACTOR_LOCK:
        if _EXTRACTOR_INSTANCE is None and DEFAULT_ADAPTER_DIR.exists():
            try:
                _EXTRACTOR_INSTANCE = QwenReceiptExtractor()
            except Exception as e:
                logger.warning("Could not initialize QwenReceiptExtractor: %s", e)
                return None
    return _EXTRACTOR_INSTANCE
