"""
Unit tests for Stage 2 Instruction LLM Extractor (Qwen2.5-1.5B-Instruct).

Validates prompt generation, JSON markdown stripping, balanced bracket recovery,
and extraction handling.
"""

from unittest.mock import MagicMock, patch
import pytest

from src.model.llm_extractor import (
    SYSTEM_PROMPT,
    _clean_json_response,
    get_llm_extractor,
)
from src.ocr.deep_ocr import DeepOCRResult, OCRLine, SpatialToken


class TestLLMExtractorUtils:

    def test_clean_json_from_pure_json(self):
        raw = '{"vendor": {"name": "Test Store"}, "financial_summary": {"grand_total": 42.0}}'
        parsed = _clean_json_response(raw)
        assert parsed["vendor"]["name"] == "Test Store"
        assert parsed["financial_summary"]["grand_total"] == 42.0

    def test_clean_json_from_markdown_block(self):
        raw = """Here is the extracted receipt data:
```json
{
  "vendor": {"name": "Target"},
  "financial_summary": {"grand_total": 15.50}
}
```
Hope this helps!"""
        parsed = _clean_json_response(raw)
        assert parsed["vendor"]["name"] == "Target"
        assert parsed["financial_summary"]["grand_total"] == 15.50

    def test_clean_json_balanced_brackets(self):
        raw = """Prefix chatter {"vendor": {"name": "Costco"}, "line_items": []} trailing noise"""
        parsed = _clean_json_response(raw)
        assert parsed["vendor"]["name"] == "Costco"
        assert parsed["line_items"] == []

    def test_clean_json_empty_or_malformed(self):
        assert _clean_json_response("") == {}
        assert _clean_json_response("No valid json here") == {}
        assert _clean_json_response("{malformed json:") == {}

    def test_system_prompt_structure(self):
        assert "DataParse AI" in SYSTEM_PROMPT
        assert "vendor" in SYSTEM_PROMPT
        assert "financial_summary" in SYSTEM_PROMPT


class TestLLMExtractorMocked:

    @patch("peft.PeftModel.from_pretrained")
    @patch("transformers.AutoModelForCausalLM.from_pretrained")
    @patch("transformers.AutoTokenizer.from_pretrained")
    def test_extractor_extract_mocked(self, mock_tok_cls, mock_base_cls, mock_peft_cls, tmp_path):
        from src.model.llm_extractor import QwenReceiptExtractor

        # Create dummy adapter directory
        adapter_dir = tmp_path / "dummy_adapter"
        adapter_dir.mkdir()

        # Mock tokenizer
        mock_tok = MagicMock()
        mock_tok.pad_token = None
        mock_tok.eos_token = "<|im_end|>"
        mock_tok.pad_token_id = 0
        mock_tok.eos_token_id = 1
        mock_tok.apply_chat_template.return_value = "<mock_prompt>"
        mock_inputs = {"input_ids": MagicMock(shape=[1, 10])}
        mock_tok.return_value = MagicMock(to=lambda dev: mock_inputs)
        mock_tok.decode.return_value = '{"vendor": {"name": "Mocked Cafe"}, "financial_summary": {"grand_total": 9.99}}'
        mock_tok_cls.return_value = mock_tok

        # Mock model
        mock_base = MagicMock()
        mock_base.to.return_value = mock_base
        mock_base_cls.return_value = mock_base

        mock_peft = MagicMock()
        mock_peft.generate.return_value = [[0] * 20]
        mock_peft_cls.return_value = mock_peft

        extractor = QwenReceiptExtractor(adapter_path=adapter_dir, device="cpu")
        res = extractor.extract("L01: Mocked Cafe\nL02: Coffee 9.99\nL03: Total 9.99")

        assert res["valid"] is True
        assert res["json"]["vendor"]["name"] == "Mocked Cafe"
        assert res["json"]["financial_summary"]["grand_total"] == 9.99
        assert res["latency_ms"] >= 0
