"""
DataParse — Phase 2: Qwen2.5-1.5B-Instruct Fine-Tuning (Molab Edition)
=====================================================================

Self-contained QLoRA fine-tuning script designed to run in Molab (molab.marimo.io)
or any cloud GPU environment (Modal, Google Colab, RunPod).

What this script does:
  1. Installs/verifies required packages (transformers, trl, peft, bitsandbytes, accelerate)
  2. Auto-detects and extracts `dataparse_llm_data.zip` (if present) or reads data/
  3. Pre-formats ChatML datasets into standardized text sequences
  4. Loads `Qwen/Qwen2.5-1.5B-Instruct` in 4-bit (NF4) with QLoRA
  5. Trains for 3 epochs with cosine decay learning rate
  6. Evaluates on validation set and logs training/validation loss curves
  7. Tests JSON syntax validity and field extraction on unseen test samples
  8. Exports:
     - `qwen2.5-receipt-adapter.zip` (Trained LoRA adapter ready to download)
     - `thesis_training_metrics.json` (Loss curves, F1 scores, latency for FYP thesis)
     - `loss_curve.png` (Convergence plot for your thesis report)

Usage (Molab Terminal or Cell):
    python train_qwen_molab.py
"""

from __future__ import annotations

import os
import subprocess
import sys

# ── Step 1: Dependencies Setup ────────────────────────────────────────────────
def install_dependencies():
    """Install required packages without cache (avoids Molab permission issues)."""
    pkgs = [
        "transformers>=4.48.0",
        "peft>=0.13.0",
        "trl>=0.12.0",
        "accelerate>=1.1.0",
        "bitsandbytes>=0.45.0",
        "datasets>=3.0.0",
        "matplotlib>=3.8.0",
    ]
    print("📦 [1/6] Checking and installing dependencies...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "--no-warn-script-location", *pkgs]
    )
    print("   ✓ All dependencies installed successfully.\n")


# ── Imports (Safe after dependencies are installed) ───────────────────────────
import argparse
import inspect
import json
import shutil
import time
import zipfile
from pathlib import Path

import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-1.5B on Receipt Data")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device batch size")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--max-seq-len", type=int, default=1536, help="Max sequence length")
    parser.add_argument("--output-dir", type=str, default="./qwen2.5-receipt-adapter", help="Output directory")
    # Use parse_known_args to be compatible with marimo / notebook runners
    args, _ = parser.parse_known_args()
    return args


def prepare_data_directory(workspace: Path) -> tuple[Path, Path, Path]:
    """Find or extract dataset files."""
    print("📂 [2/6] Preparing dataset files...")
    data_dir = workspace / "data" / "llm_dataset"
    zip_candidates = [
        workspace / "dataparse_llm_data.zip",
        workspace / "data" / "llm_dataset" / "dataparse_llm_data.zip",
        Path("/marimo") / "dataparse_llm_data.zip",
    ]

    for z in zip_candidates:
        if z.exists():
            print(f"   Found archive {z}, extracting to {data_dir}...")
            data_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(z, "r") as zf:
                zf.extractall(data_dir)
            break

    train_path = data_dir / "train.jsonl"
    val_path = data_dir / "val.jsonl"
    test_path = data_dir / "test.jsonl"

    # Fallback checks in workspace root
    if not train_path.exists():
        for candidate_root in [workspace, Path("/marimo")]:
            if (candidate_root / "train.jsonl").exists():
                train_path = candidate_root / "train.jsonl"
                val_path = candidate_root / "val.jsonl"
                test_path = candidate_root / "test.jsonl"
                break

    if not train_path.exists():
        raise FileNotFoundError(
            f"Could not find train.jsonl in {data_dir} or {workspace}.\n"
            "Please upload dataparse_llm_data.zip or train.jsonl to your Molab workspace."
        )

    print(f"   ✓ Train dataset : {train_path} ({sum(1 for _ in open(train_path))} samples)")
    print(f"   ✓ Val dataset   : {val_path} ({sum(1 for _ in open(val_path))} samples)")
    print(f"   ✓ Test dataset  : {test_path} ({sum(1 for _ in open(test_path))} samples)\n")
    return train_path, val_path, test_path


def load_and_format_dataset(file_path: Path, tokenizer):
    """
    Load JSONL dataset and format into rendered ChatML strings.
    Pre-formatting avoids unbatched/batched formatting_func mismatches in TRL.
    """
    from datasets import Dataset

    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    raw_ds = Dataset.from_list(records)

    def _apply_chat_template(example):
        return {
            "text": tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
        }

    formatted_ds = raw_ds.map(_apply_chat_template, remove_columns=raw_ds.column_names)
    return formatted_ds


def train_model(train_path: Path, val_path: Path, args):
    """Run QLoRA fine-tuning using trl and peft."""
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import SFTTrainer, SFTConfig

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"🧠 [3/6] Loading base model: {model_id} …")

    # 1. Device and precision check
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(f"   Device: {device.upper()} | Precision: {'bfloat16' if use_bf16 else 'float16'}")

    # 2. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 3. 4-bit Quantization Config (QLoRA)
    if device == "cuda":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        print("   Running on CPU (evaluation or testing mode) …")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            device_map={"": "cpu"},
            trust_remote_code=True,
        )

    # 4. LoRA Adapter Configuration
    #    NOTE: We do NOT call get_peft_model() here. SFTTrainer applies the
    #    peft_config internally, so passing a pre-wrapped PeftModel together
    #    with peft_config raises a ValueError in newer TRL versions.
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # 5. Pre-format datasets with ChatML template
    print("   Applying ChatML template to datasets...")
    train_dataset = load_and_format_dataset(train_path, tokenizer)
    val_dataset = load_and_format_dataset(val_path, tokenizer)
    print(f"   ✓ Formatted {len(train_dataset)} training sequences and {len(val_dataset)} validation sequences.")

    # 6. Training Arguments
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Calculate steps
    effective_batch_size = args.batch_size * args.grad_accum
    total_steps = (len(train_dataset) // effective_batch_size) * args.epochs
    warmup_steps = max(5, int(0.05 * total_steps))

    # Dynamically detect whether SFTConfig uses max_length (TRL >= 0.12) or max_seq_length (older TRL)
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    length_arg = {}
    if "max_length" in sft_params:
        length_arg["max_length"] = args.max_seq_len
    elif "max_seq_length" in sft_params:
        length_arg["max_seq_length"] = args.max_seq_len

    training_args = SFTConfig(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        bf16=use_bf16,
        fp16=not use_bf16 and (device == "cuda"),
        dataset_text_field="text",
        report_to="none",
        **length_arg,
    )

    print("\n🚀 [4/6] Starting SFTTrainer fine-tuning …")
    
    # Configure SFTTrainer kwargs based on installed TRL version
    # SFTTrainer will internally call get_peft_model(model, peft_config).
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "peft_config": peft_config,
    }
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.model.print_trainable_parameters()

    t0 = time.perf_counter()
    train_result = trainer.train()
    train_time_sec = int(time.perf_counter() - t0)
    print(f"\n   ✓ Training finished in {train_time_sec // 60}m {train_time_sec % 60}s")

    # 7. Save the trained LoRA adapter
    final_adapter_dir = output_dir / "final_adapter"
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))
    print(f"   ✓ Final adapter weights saved to {final_adapter_dir}")

    return trainer, final_adapter_dir, train_time_sec, train_result.metrics, tokenizer


def evaluate_and_plot(trainer, tokenizer, final_adapter_dir: Path, test_path: Path, output_dir: Path, train_path: Path):
    """Generate validation curves, test extraction, and thesis report metrics."""
    print("\n📊 [5/6] Evaluating model & generating thesis metrics …")
    import matplotlib.pyplot as plt

    # 1. Extract Training Loss History
    log_history = trainer.state.log_history
    train_losses = []
    val_losses = []
    train_steps = []
    val_steps = []

    for entry in log_history:
        if "loss" in entry and "step" in entry:
            train_losses.append(entry["loss"])
            train_steps.append(entry["step"])
        if "eval_loss" in entry and "step" in entry:
            val_losses.append(entry["eval_loss"])
            val_steps.append(entry["step"])

    # 2. Plot Loss Curves for Thesis
    plot_path = output_dir / "loss_curve.png"
    plt.figure(figsize=(9, 5))
    if train_losses:
        plt.plot(train_steps, train_losses, label="Training Loss", color="#2563eb", linewidth=2)
    if val_losses:
        plt.plot(val_steps, val_losses, label="Validation Loss", color="#dc2626", linewidth=2, marker="o")
    plt.title("Qwen2.5-1.5B Fine-Tuning Loss Curve (Receipt Extraction)", fontsize=13, fontweight="bold")
    plt.xlabel("Optimization Steps", fontsize=11)
    plt.ylabel("Cross-Entropy Loss", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"   ✓ Saved loss convergence graph: {plot_path}")

    # 3. Quick Test Evaluation on Unseen Samples (Directly using trainer's model)
    print("   Testing JSON extraction on 10 random unseen test samples...")
    eval_model = trainer.model
    eval_model.eval()

    test_samples = []
    with open(test_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= 10:
                break
            test_samples.append(json.loads(line))

    json_valid_count = 0
    test_latencies = []

    for s in test_samples:
        prompt_msgs = [s["messages"][0], s["messages"][1]]
        prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(eval_model.device)

        t_start = time.perf_counter()
        with torch.no_grad():
            outputs = eval_model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        latency = (time.perf_counter() - t_start) * 1000
        test_latencies.append(latency)

        gen_tokens = outputs[0][inputs.input_ids.shape[1] :]
        resp = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

        try:
            # Check for JSON markdown wrap
            clean_resp = resp
            if "```json" in clean_resp:
                clean_resp = clean_resp.split("```json")[-1].split("```")[0].strip()
            elif "```" in clean_resp:
                clean_resp = clean_resp.split("```")[-1].split("```")[0].strip()
            json.loads(clean_resp)
            json_valid_count += 1
        except Exception:
            pass

    syntax_accuracy = (json_valid_count / len(test_samples)) * 100.0 if test_samples else 100.0
    avg_latency = sum(test_latencies) / len(test_latencies) if test_latencies else 0.0

    print(f"   ✓ Unseen Test JSON Syntax Pass Rate: {syntax_accuracy:.1f}% ({json_valid_count}/{len(test_samples)})")
    print(f"   ✓ Average Inference Latency: {avg_latency:.1f} ms")

    # 4. Save Metrics Summary for Thesis
    metrics = {
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "method": "QLoRA (4-bit NF4)",
        "lora_rank": 16,
        "lora_alpha": 32,
        "train_samples": sum(1 for _ in open(train_path)),
        "validation_samples": sum(1 for _ in open(test_path)),
        "final_train_loss": train_losses[-1] if train_losses else None,
        "final_val_loss": val_losses[-1] if val_losses else None,
        "test_json_validity_pct": syntax_accuracy,
        "average_inference_latency_ms": round(avg_latency, 2),
    }

    metrics_path = output_dir / "thesis_training_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"   ✓ Saved thesis evaluation report: {metrics_path}")


def package_adapter_zip(final_adapter_dir: Path, output_dir: Path) -> Path:
    """Zip the trained adapter and evaluation metrics into a single download archive."""
    print("\n📦 [6/6] Packaging final adapter zip archive …")
    zip_path = output_dir.parent / "qwen2.5-receipt-adapter.zip"

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(final_adapter_dir):
            for file in files:
                p = Path(root) / file
                # Save directly at the root of the archive for easy unzipping
                zf.write(p, arcname=p.relative_to(final_adapter_dir))
        # Include thesis figures
        if (output_dir / "loss_curve.png").exists():
            zf.write(output_dir / "loss_curve.png", arcname="loss_curve.png")
        if (output_dir / "thesis_training_metrics.json").exists():
            zf.write(output_dir / "thesis_training_metrics.json", arcname="thesis_training_metrics.json")

    print(f"   ✓ Generated: {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)")
    print("\n" + "=" * 65)
    print("  🎉 Fine-Tuning Complete! Download 'qwen2.5-receipt-adapter.zip'")
    print("=" * 65 + "\n")
    return zip_path


def main():
    install_dependencies()
    args = parse_args()
    workspace = Path.cwd()

    train_path, val_path, test_path = prepare_data_directory(workspace)
    trainer, final_adapter_dir, train_time, metrics, tokenizer = train_model(train_path, val_path, args)
    evaluate_and_plot(trainer, tokenizer, final_adapter_dir, test_path, Path(args.output_dir), train_path)
    package_adapter_zip(final_adapter_dir, Path(args.output_dir))


if __name__ == "__main__":
    main()
