#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════╗
║  DataParse — Granite-Docling-258M Fine-Tuning Notebook      ║
║  For Google Colab (Free Tier — T4 GPU)                       ║
║                                                              ║
║  Run each section as a separate Colab cell.                  ║
║  Sections are marked with: # ═══ CELL N ═══                 ║
╚══════════════════════════════════════════════════════════════╝

Prerequisites:
    1. Upload your data/training/ folder to Google Drive
    2. Select GPU runtime: Runtime > Change runtime type > T4 GPU
    3. Run cells in order

Expected training time: ~45-90 minutes on T4 GPU
"""

# ═══════════════════════════════════════════════════════════════
# CELL 1: Install Dependencies
# ═══════════════════════════════════════════════════════════════
# Do NOT upgrade pillow — Colab preloads PIL at startup, and upgrading it
# mid-session causes "cannot import name '_Ink' from 'PIL._typing'".
# !pip install -Uq transformers trl peft bitsandbytes accelerate datasets
#
# ⚠ After this cell finishes: Runtime → Restart session, then continue
#   from CELL 2 (do not re-run CELL 1).

# ═══════════════════════════════════════════════════════════════
# CELL 2: Mount Google Drive & Verify GPU
# ═══════════════════════════════════════════════════════════════
import torch
import os
import json
import gc
from pathlib import Path

# Check environment & Mount Google Drive if in Colab
try:
    from google.colab import drive
    drive.mount('/content/drive')
    IN_COLAB = True
    print("✓ Google Drive mounted (Colab environment)")
except ImportError:
    IN_COLAB = False
    print("✓ Running in Molab / standalone environment (no Drive mount required)")

# Verify GPU
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("⚠ No GPU found! Please attach GPU in environment specs.")

# ═══════════════════════════════════════════════════════════════
# CELL 3: Configuration
# ═══════════════════════════════════════════════════════════════

# ── Paths ─────────────────────────────────────────────────────
if IN_COLAB:
    DATA_BASE_DIR = Path("/content/drive/MyDrive/DataParse")
else:
    # In Molab or local workspace: check ./data or ./
    DATA_BASE_DIR = Path.cwd() / "data" if (Path.cwd() / "data" / "training").exists() else Path.cwd()

TRAIN_JSONL = DATA_BASE_DIR / "training" / "train.jsonl"
VAL_JSONL = DATA_BASE_DIR / "training" / "val.jsonl"
OUTPUT_DIR = Path("./dataparse-finetuned")
FINAL_ADAPTER_DIR = (Path("/content/drive/MyDrive/DataParse") if IN_COLAB else Path("./models")) / "granite-docling-receipt-adapter"

# ── Model ─────────────────────────────────────────────────────
MODEL_ID = "ibm-granite/granite-docling-258M"

# ── Training Hyperparameters ──────────────────────────────────
NUM_EPOCHS = 3
BATCH_SIZE = 2                    # Per-device batch size (T4-safe)
GRADIENT_ACCUMULATION = 8         # Effective batch = 2 * 8 = 16
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 2048             # Sanity cap only — samples are never truncated
IMAGE_LONGEST_EDGE = 1536         # Processor resize target (default 2048). Tall receipt → 7 tiles × 64 = ~448 image tokens
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01
LOGGING_STEPS = 25
SAVE_STEPS = 200

# ── LoRA Configuration ────────────────────────────────────────
LORA_R = 16                       # Rank (higher = more capacity)
LORA_ALPHA = 32                   # Scaling factor
LORA_DROPOUT = 0.05

print("✓ Configuration loaded")
print(f"  Model: {MODEL_ID}")
print(f"  Train data: {TRAIN_JSONL}")
print(f"  Epochs: {NUM_EPOCHS}, LR: {LEARNING_RATE}")
print(f"  Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION}")

# Verify data exists
assert TRAIN_JSONL.exists(), f"❌ Training data not found at {TRAIN_JSONL}"
assert VAL_JSONL.exists(), f"❌ Validation data not found at {VAL_JSONL}"
print(f"  ✓ Training data found")

# ═══════════════════════════════════════════════════════════════
# CELL 4: Load Model with 4-bit Quantization (QLoRA)
# ═══════════════════════════════════════════════════════════════
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

# 4-bit quantization config for T4 GPU
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)

print(f"Loading model: {MODEL_ID}...")
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    dtype=torch.float16,
)

processor = AutoProcessor.from_pretrained(MODEL_ID)
# Cap image resolution to control image-token count and training time.
# Saved with the adapter in Cell 10, so local inference uses the same setting.
processor.image_processor.size = {"longest_edge": IMAGE_LONGEST_EDGE}

# Print model size info
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"✓ Model loaded")
print(f"  Total parameters: {total_params / 1e6:.1f}M")
print(f"  Trainable (before LoRA): {trainable_params / 1e6:.1f}M")
print(f"  VRAM used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

# ═══════════════════════════════════════════════════════════════
# CELL 5: Prepare Dataset
# ═══════════════════════════════════════════════════════════════
from datasets import Dataset
from PIL import Image

def load_jsonl_dataset(jsonl_path: Path) -> list[dict]:
    """Load JSONL records as lightweight {image_path, prompt, response} dicts.

    Images are NOT decoded here — the collator loads them per batch.
    Decoding ~1,500 full-resolution receipts up front can exhaust Colab RAM.
    """
    samples, missing = [], []
    with open(jsonl_path) as f:
        for line in f:
            raw = json.loads(line)
            image_path = raw["image_path"]
            if not os.path.exists(image_path):
                missing.append(image_path)
                continue
            samples.append({
                "image_path": image_path,
                "prompt": raw["conversations"][0]["content"],
                # Compact JSON (no indentation): ~40% fewer target tokens
                "response": json.dumps(
                    json.loads(raw["conversations"][1]["content"]),
                    separators=(",", ":"), ensure_ascii=False,
                ),
            })

    if missing:
        print(f"  ⚠ {len(missing)} images missing, e.g. {missing[0]}")
    assert samples, f"❌ No images found for {jsonl_path} — did you unzip into {DRIVE_DATA_DIR}?"
    return samples


def build_messages(prompt: str, response: str | None = None) -> list[dict]:
    """Chat-format messages for the Idefics3 chat template."""
    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": prompt}],
    }]
    if response is not None:
        messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": response}],
        })
    return messages


print("Loading training data...")
train_samples = load_jsonl_dataset(TRAIN_JSONL)
print(f"  ✓ Train: {len(train_samples)} samples loaded")

print("Loading validation data...")
val_samples = load_jsonl_dataset(VAL_JSONL)
print(f"  ✓ Val: {len(val_samples)} samples loaded")

# Convert to HuggingFace Dataset (strings only — cheap)
train_dataset = Dataset.from_list(train_samples)
val_dataset = Dataset.from_list(val_samples)

print(f"\n✓ Datasets ready")
print(f"  Train: {len(train_dataset)} samples")
print(f"  Val: {len(val_dataset)} samples")

# Show a sample + check its token length
print(f"\n  Sample user prompt: {train_samples[0]['prompt'][:80]}...")
print(f"  Sample response: {train_samples[0]['response'][:120]}...")

_s = train_samples[0]
_text = processor.apply_chat_template(build_messages(_s["prompt"], _s["response"]), tokenize=False)
_enc = processor(text=[_text], images=[[Image.open(_s["image_path"]).convert("RGB")]], return_tensors="pt")
print(f"  Sample token length: {_enc['input_ids'].shape[-1]} (cap {MAX_SEQ_LENGTH})")

# ═══════════════════════════════════════════════════════════════
# CELL 6: Configure LoRA Adapters
# ═══════════════════════════════════════════════════════════════
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Prepare model for QLoRA training
model = prepare_model_for_kbit_training(model)

# LoRA configuration
peft_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)

model = get_peft_model(model, peft_config)

# Granite-Docling stores weights in bf16 → PEFT creates LoRA adapters in bf16.
# But fp16=True enables PyTorch's GradScaler, which crashes on bf16 gradients:
#   NotImplementedError: "_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'
# Fix: cast all trainable (LoRA) params to fp16.
n_cast = 0
for param in model.parameters():
    if param.requires_grad and param.dtype == torch.bfloat16:
        param.data = param.data.to(torch.float16)
        n_cast += 1

model.print_trainable_parameters()

print(f"\n✓ LoRA adapters applied")
print(f"  Rank: {LORA_R}")
print(f"  Alpha: {LORA_ALPHA}")
print(f"  Dropout: {LORA_DROPOUT}")
print(f"  LoRA params cast bf16→fp16: {n_cast}")
print(f"  VRAM after LoRA: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

# ═══════════════════════════════════════════════════════════════
# CELL 7: Training
# ═══════════════════════════════════════════════════════════════
from trl import SFTTrainer, SFTConfig

# ── Safety: cast any remaining bf16 trainable params to fp16 ──
# Granite-Docling stores weights in bf16. PEFT inherits that dtype for LoRA
# adapters. But fp16=True enables PyTorch's GradScaler, which crashes on bf16
# gradients. This loop ensures every trainable param is fp16.
_n_cast = 0
for _p in model.parameters():
    if _p.requires_grad and _p.dtype == torch.bfloat16:
        _p.data = _p.data.to(torch.float16)
        _n_cast += 1
if _n_cast:
    print(f"  ⚠ Cast {_n_cast} trainable params bf16→fp16 (GradScaler fix)")

# Verify: no bf16 grads will be produced
_bf16_grad = [n for n, p in model.named_parameters()
              if p.requires_grad and p.dtype == torch.bfloat16]
assert not _bf16_grad, f"Still have bf16 trainable params: {_bf16_grad[:3]}"

# Training configuration
training_args = SFTConfig(
    output_dir=str(OUTPUT_DIR),

    # Training schedule
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION,

    # Optimizer
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    warmup_steps=WARMUP_RATIO,       # float in [0,1) = ratio of total steps (transformers ≥5 removed warmup_ratio)
    lr_scheduler_type="cosine",
    optim="paged_adamw_8bit",

    # Precision — do NOT use fp16=True here.
    # fp16=True enables PyTorch's GradScaler, which crashes because
    # gradient checkpointing recomputes through the model's bf16 layers,
    # producing bf16 gradients the GradScaler can't handle.
    # The model already computes in fp16 via bnb_4bit_compute_dtype,
    # so training speed is barely affected.
    fp16=False,
    bf16=False,

    # Sequence length — None: our collator handles it; TRL must not truncate
    # (TRL ≥1.0 renamed max_seq_length → max_length)
    max_length=None,
    dataset_kwargs={"skip_prepare_dataset": True},

    # Logging & saving
    logging_steps=LOGGING_STEPS,
    save_strategy="steps",
    save_steps=SAVE_STEPS,
    eval_strategy="steps",
    eval_steps=SAVE_STEPS,
    save_total_limit=3,

    # Performance
    gradient_checkpointing=True,
    dataloader_pin_memory=True,
    remove_unused_columns=False,

    # Reporting
    report_to="none",  # No wandb on free Colab
)

# Image placeholder token — excluded from the loss
IMAGE_TOKEN_ID = getattr(processor, "image_token_id", None) or \
    processor.tokenizer.convert_tokens_to_ids("<image>")

# Create collator function for VLM
def collate_fn(examples):
    """Custom collator: loads images lazily, tokenizes, masks pad + image tokens."""
    texts = []
    images_list = []

    for example in examples:
        text = processor.apply_chat_template(
            build_messages(example["prompt"], example["response"]),
            tokenize=False,
            add_generation_prompt=False,
        )
        texts.append(text)
        images_list.append([Image.open(example["image_path"]).convert("RGB")])

    # Process batch — no truncation: cutting tokens would either drop part of
    # the JSON target or break the image-token / image-feature alignment.
    batch = processor(
        text=texts,
        images=images_list,
        return_tensors="pt",
        padding=True,
    )
    if batch["input_ids"].shape[-1] > MAX_SEQ_LENGTH:
        print(f"  ⚠ Batch length {batch['input_ids'].shape[-1]} exceeds {MAX_SEQ_LENGTH}")

    # Labels = input_ids with padding and image placeholder tokens masked
    labels = batch["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100
    labels[labels == IMAGE_TOKEN_ID] = -100
    batch["labels"] = labels

    return batch


# Initialize trainer
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=collate_fn,
    processing_class=processor.tokenizer,
)

print(f"✓ Trainer initialized")
import math
_steps_per_epoch = math.ceil(math.ceil(len(train_dataset) / BATCH_SIZE) / GRADIENT_ACCUMULATION)
print(f"  Planned optimizer steps: ~{_steps_per_epoch * NUM_EPOCHS} ({_steps_per_epoch}/epoch)")
print(f"  Gradient checkpointing: ON")
print(f"  Mixed precision: OFF (model computes in fp16 via bnb_4bit_compute_dtype)")
print(f"\n🚀 Starting training...")
print(f"   This will take approximately 45-90 minutes on a T4 GPU.\n")

# Train!
train_result = trainer.train()

# Print results
print(f"\n{'='*60}")
print(f"  Training Complete!")
print(f"{'='*60}")
print(f"  Total steps: {train_result.global_step}")
print(f"  Training loss: {train_result.training_loss:.4f}")
print(f"  Runtime: {train_result.metrics.get('train_runtime', 0)/60:.1f} minutes")
print(f"  Samples/second: {train_result.metrics.get('train_samples_per_second', 0):.2f}")

# ═══════════════════════════════════════════════════════════════
# CELL 8: Evaluate on Validation Set
# ═══════════════════════════════════════════════════════════════
print("Running evaluation on validation set...")
eval_results = trainer.evaluate()

print(f"\n  Validation Results:")
print(f"  Loss: {eval_results.get('eval_loss', 'N/A'):.4f}")
print(f"  Runtime: {eval_results.get('eval_runtime', 0):.1f}s")

# ═══════════════════════════════════════════════════════════════
# CELL 9: Test Inference on a Sample
# ═══════════════════════════════════════════════════════════════
def test_inference(image: Image.Image, prompt: str) -> str:
    """Run inference with the fine-tuned model."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        },
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,          # Compact JSON: p99 ≈ 590, max ≈ 1,030 tokens
            do_sample=False,
        )

    # Decode only the generated tokens (skip input)
    generated = outputs[0][inputs["input_ids"].shape[-1]:]
    return processor.tokenizer.decode(generated, skip_special_tokens=True)


# Test on first validation sample
print("Testing inference on a validation sample...")
test_image = Image.open(val_samples[0]["image_path"]).convert("RGB")
test_prompt = val_samples[0]["prompt"]
print(f"  Ground truth (first 300 chars): {val_samples[0]['response'][:300]}")

result = test_inference(test_image, test_prompt)
print(f"\n  Model output (first 500 chars):")
print(f"  {result[:500]}")

# ═══════════════════════════════════════════════════════════════
# CELL 10: Save Adapter to Google Drive
# ═══════════════════════════════════════════════════════════════
print("Saving fine-tuned adapter...")

# Save locally first
local_save = OUTPUT_DIR / "final-adapter"
model.save_pretrained(str(local_save))
processor.save_pretrained(str(local_save))

# Copy to Google Drive if in Colab, or package for Molab/local download
import shutil
FINAL_ADAPTER_DIR.parent.mkdir(parents=True, exist_ok=True)
if (FINAL_ADAPTER_DIR / "adapter_config.json").exists():
    shutil.rmtree(str(FINAL_ADAPTER_DIR))
shutil.copytree(str(local_save), str(FINAL_ADAPTER_DIR))

# Create zip archive for 1-click download from Molab / Cloud files sidebar
zip_dest = Path.cwd() / "final_adapter"
zip_path = shutil.make_archive(str(zip_dest), "zip", local_save)

print(f"\n✓ Adapter saved!")
print(f"  Local directory: {local_save}")
if IN_COLAB:
    print(f"  Google Drive:    {FINAL_ADAPTER_DIR}")
else:
    print(f"  Download archive:{zip_path}")
print(f"\n  To use this adapter locally:")
print(f"    1. Download final_adapter.zip or copy from models/")
print(f"    2. Place in: models/granite-docling-receipt-adapter/")
print(f"    3. Run the DataParse inference pipeline (Week 7)")

# ═══════════════════════════════════════════════════════════════
# CELL 11: Training Summary & Next Steps
# ═══════════════════════════════════════════════════════════════
print(f"""
╔══════════════════════════════════════════════════════════════╗
║  DataParse Fine-Tuning Complete!                             ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Model:     {MODEL_ID:<45}║
║  Adapter:   LoRA r={LORA_R}, alpha={LORA_ALPHA:<30}║
║  Epochs:    {NUM_EPOCHS:<47}║
║  Train loss: {train_result.training_loss:<44.4f}║
║  Val loss:   {eval_results.get('eval_loss', 0):<44.4f}║
║                                                              ║
║  Next Steps:                                                 ║
║  1. Download adapter from Google Drive                       ║
║  2. Place in models/granite-docling-receipt-adapter/         ║
║  3. Run Week 7: Local inference pipeline on MacBook          ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
""")
