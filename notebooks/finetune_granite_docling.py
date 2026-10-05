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
# !pip install -Uq transformers trl peft bitsandbytes accelerate datasets pillow

# ═══════════════════════════════════════════════════════════════
# CELL 2: Mount Google Drive & Verify GPU
# ═══════════════════════════════════════════════════════════════
import torch
import os
import json
import gc
from pathlib import Path

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Verify GPU
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    raise RuntimeError("❌ No GPU found! Go to Runtime > Change runtime type > T4 GPU")

# ═══════════════════════════════════════════════════════════════
# CELL 3: Configuration
# ═══════════════════════════════════════════════════════════════

# ── Paths ─────────────────────────────────────────────────────
# Update this to match your Google Drive folder structure
DRIVE_DATA_DIR = Path("/content/drive/MyDrive/DataParse")
TRAIN_JSONL = DRIVE_DATA_DIR / "training" / "train.jsonl"
VAL_JSONL = DRIVE_DATA_DIR / "training" / "val.jsonl"
OUTPUT_DIR = Path("/content/dataparse-finetuned")
FINAL_ADAPTER_DIR = DRIVE_DATA_DIR / "models" / "granite-docling-receipt-adapter"

# ── Model ─────────────────────────────────────────────────────
MODEL_ID = "ibm-granite/granite-docling-258M"

# ── Training Hyperparameters ──────────────────────────────────
NUM_EPOCHS = 3
BATCH_SIZE = 2                    # Per-device batch size (T4-safe)
GRADIENT_ACCUMULATION = 8         # Effective batch = 2 * 8 = 16
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 1024             # Token limit per sample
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
    torch_dtype=torch.float16,
)

processor = AutoProcessor.from_pretrained(MODEL_ID)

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
    """Load JSONL training data and format for SFTTrainer."""
    samples = []
    with open(jsonl_path) as f:
        for line in f:
            raw = json.loads(line)
            image_path = raw["image_path"]

            # Try to load image; skip if not found
            try:
                image = Image.open(image_path).convert("RGB")
            except Exception:
                continue

            # Format as chat messages for the processor
            user_content = raw["conversations"][0]["content"]
            assistant_content = raw["conversations"][1]["content"]

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": user_content},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": assistant_content},
                    ],
                },
            ]

            samples.append({
                "messages": messages,
                "images": [image],
            })

    return samples


print("Loading training data...")
train_samples = load_jsonl_dataset(TRAIN_JSONL)
print(f"  ✓ Train: {len(train_samples)} samples loaded")

print("Loading validation data...")
val_samples = load_jsonl_dataset(VAL_JSONL)
print(f"  ✓ Val: {len(val_samples)} samples loaded")

# Convert to HuggingFace Dataset
train_dataset = Dataset.from_list(train_samples)
val_dataset = Dataset.from_list(val_samples)

print(f"\n✓ Datasets ready")
print(f"  Train: {len(train_dataset)} samples")
print(f"  Val: {len(val_dataset)} samples")

# Show a sample
print(f"\n  Sample user prompt: {train_samples[0]['messages'][0]['content'][1]['text'][:80]}...")
response_preview = train_samples[0]['messages'][1]['content'][0]['text'][:120]
print(f"  Sample response: {response_preview}...")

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
model.print_trainable_parameters()

print(f"\n✓ LoRA adapters applied")
print(f"  Rank: {LORA_R}")
print(f"  Alpha: {LORA_ALPHA}")
print(f"  Dropout: {LORA_DROPOUT}")
print(f"  VRAM after LoRA: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

# ═══════════════════════════════════════════════════════════════
# CELL 7: Training
# ═══════════════════════════════════════════════════════════════
from trl import SFTTrainer, SFTConfig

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
    warmup_ratio=WARMUP_RATIO,
    lr_scheduler_type="cosine",
    optim="paged_adamw_8bit",

    # Precision
    fp16=True,
    bf16=False,  # T4 doesn't support bf16

    # Sequence length
    max_seq_length=MAX_SEQ_LENGTH,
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

# Create collator function for VLM
def collate_fn(examples):
    """Custom collator for vision-language model training."""
    texts = []
    images_list = []

    for example in examples:
        text = processor.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        texts.append(text)
        images_list.append(example["images"])

    # Process batch
    batch = processor(
        text=texts,
        images=images_list,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
    )

    # Set up labels (same as input_ids, with padding masked)
    labels = batch["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100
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
print(f"  Total training steps: {trainer.state.max_steps if hasattr(trainer.state, 'max_steps') else 'TBD'}")
print(f"  Gradient checkpointing: ON")
print(f"  Mixed precision: fp16")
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
            max_new_tokens=512,
            do_sample=False,
            temperature=1.0,
        )

    # Decode only the generated tokens (skip input)
    generated = outputs[0][inputs["input_ids"].shape[-1]:]
    return processor.tokenizer.decode(generated, skip_special_tokens=True)


# Test on first validation sample
print("Testing inference on a validation sample...")
test_image = val_samples[0]["images"][0]
test_prompt = val_samples[0]["messages"][0]["content"][1]["text"]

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

# Copy to Google Drive for persistence
FINAL_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
import shutil
if (FINAL_ADAPTER_DIR / "adapter_config.json").exists():
    shutil.rmtree(str(FINAL_ADAPTER_DIR))
shutil.copytree(str(local_save), str(FINAL_ADAPTER_DIR))

print(f"\n✓ Adapter saved!")
print(f"  Local: {local_save}")
print(f"  Drive: {FINAL_ADAPTER_DIR}")
print(f"\n  To use this adapter locally:")
print(f"    1. Download the adapter folder from Google Drive")
print(f"    2. Place it at: models/granite-docling-receipt-adapter/")
print(f"    3. Run the DataParse inference pipeline")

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
