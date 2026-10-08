# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.25.0",
#     "torch>=2.2.0",
#     "transformers>=4.48.0",
#     "trl>=0.14.0",
#     "peft>=0.13.0",
#     "accelerate>=1.1.0",
#     "bitsandbytes>=0.44.0",
#     "datasets>=3.0.0",
#     "pillow>=10.0.0",
# ]
# ///

import marimo

__generated_with = "0.25.1"
app = marimo.App(
    width="medium",
    app_title="DataParse — Fine-Tune Granite-Docling on Molab",
)


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # 🧾 DataParse — Granite-Docling-258M Fine-Tuning
    ### High-Performance Cloud Training on **Molab** (`https://molab.marimo.io`)

    > **Why Molab for Fine-Tuning?**
    > - **NVIDIA RTX Pro 6000 Blackwell GPU** with **96 GB VRAM** (free tier).
    > - **Native BFloat16 hardware support** — completely eliminates PyTorch GradScaler crashes seen on legacy Colab T4 GPUs.
    > - **12-hour continuous execution** with 90-minute inactivity limit (no sudden runtime disconnects).
    > - **`uv`-powered package management** for instant container startup.

    ---
    ### 📋 Setup Checklist
    1. In Molab header: Click **Specs** ➔ Select **NVIDIA RTX Pro 6000** (Blackwell 96GB GPU).
    2. Ensure `colab_upload.zip` (or `molab_upload.zip` / `dataparse_jsonl.zip`) is present in the Files sidebar.
    3. Run the cells sequentially (**Runtime ➔ Run All**).
    """)
    return


@app.cell
def _():
    import json
    import math
    import os
    import shutil
    import sys
    import zipfile
    from pathlib import Path
    import torch
    from PIL import Image

    # ── Verify Environment & GPU ─────────────────────────────────
    print("=" * 60)
    print("  DataParse — Molab Environment Verification")
    print("=" * 60)
    print(f"  Python  : {sys.version.split()[0]}")
    print(f"  PyTorch : {torch.__version__}")
    print(f"  CUDA    : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        bf16_ok = torch.cuda.is_bf16_supported()
        print(f"  ✓ GPU   : {gpu_name}")
        print(f"  ✓ VRAM  : {vram_gb:.1f} GB")
        print(f"  ✓ BF16  : {'Native hardware support' if bf16_ok else 'Not supported'}")
    else:
        print("  ⚠ WARNING: Running on CPU. Attach GPU via Specs ➔ NVIDIA RTX Pro 6000.")

    print("=" * 60)
    return Image, Path, json, math, os, shutil, sys, torch, zipfile


@app.cell
def _(Path, json, mo, shutil, zipfile):
    # ── Auto-Extract Data & Remap Paths ───────────────────────────
    workspace_dir = Path.cwd()
    data_dir = workspace_dir / "data"

    search_roots = [workspace_dir, Path("/workspace")]
    zip_names = [
        "colab_upload.zip",
        "molab_upload.zip",
        "dataparse_jsonl.zip",
    ]

    def _find_zip():
        for root in search_roots:
            for name in zip_names:
                cand = root / name
                if cand.exists():
                    return cand
        return None

    def _extract_and_normalize(zip_path: Path):
        print(f"📦 Extracting {zip_path.name} to {workspace_dir}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(workspace_dir)
        print("   ✓ Extracted successfully")

        # If extracted from colab_upload.zip:
        # 1. training/ sits at root; normalize to data/training/
        # 2. paths inside JSONL point to /content/drive/MyDrive/DataParse/...
        colab_training = workspace_dir / "training"
        target_training = data_dir / "training"
        target_training.mkdir(parents=True, exist_ok=True)

        if colab_training.exists() and colab_training != target_training:
            for jsonl_name in ["train.jsonl", "val.jsonl", "test.jsonl"]:
                src_f = colab_training / jsonl_name
                dst_f = target_training / jsonl_name
                if src_f.exists():
                    shutil.copy2(src_f, dst_f)
            print("   ✓ Normalized training directory into data/training/")

    # Extract if training data is not yet found
    train_target = data_dir / "training" / "train.jsonl"
    val_target = data_dir / "training" / "val.jsonl"

    if not train_target.exists():
        found_zip = _find_zip()
        if found_zip:
            _extract_and_normalize(found_zip)

    # Locate train and val JSONL files across candidates
    train_cands = [
        data_dir / "training" / "train.jsonl",
        workspace_dir / "training" / "train.jsonl",
        Path("/workspace/data/training/train.jsonl"),
        Path("/workspace/training/train.jsonl"),
    ]
    val_cands = [
        data_dir / "training" / "val.jsonl",
        workspace_dir / "training" / "val.jsonl",
        Path("/workspace/data/training/val.jsonl"),
        Path("/workspace/training/val.jsonl"),
    ]

    TRAIN_JSONL = next((p for p in train_cands if p.exists()), None)
    VAL_JSONL = next((p for p in val_cands if p.exists()), None)

    # If JSONL exists but raw receipt images are missing, auto-fetch from Hugging Face
    cord_img_dir = data_dir / "raw" / "cord" / "train" / "images"
    need_images = not cord_img_dir.exists() or len(list(cord_img_dir.glob("*.png"))) == 0

    if TRAIN_JSONL and need_images:
        print("\n📥 Raw images not found locally. Auto-fetching CORD & SROIE from Hugging Face...")
        from datasets import load_dataset

        print("  Downloading CORD v2 images...")
        ds_cord = load_dataset("naver-clova-ix/cord-v2")
        for split_name, split_data in ds_cord.items():
            out_d = data_dir / "raw" / "cord" / split_name / "images"
            out_d.mkdir(parents=True, exist_ok=True)
            for idx, sample in enumerate(split_data):
                sample["image"].save(out_d / f"cord_{split_name}_{idx:04d}.png")
        print("  ✓ CORD v2 images ready")

        print("  Downloading SROIE images...")
        ds_sroie = load_dataset("rth/sroie-2019-v2")
        for split_name, split_data in ds_sroie.items():
            out_d = data_dir / "raw" / "sroie" / split_name / "images"
            out_d.mkdir(parents=True, exist_ok=True)
            for idx, sample in enumerate(split_data):
                sample["image"].save(out_d / f"sroie_{split_name}_{idx:04d}.png")
        print("  ✓ SROIE images ready")

    if TRAIN_JSONL and VAL_JSONL:
        n_train = sum(1 for _ in open(TRAIN_JSONL))
        n_val = sum(1 for _ in open(VAL_JSONL))
        status_md = (
            f"✅ **Data Ready!**\n\n"
            f"- **Train Dataset:** `{TRAIN_JSONL}` ({n_train} samples)\n"
            f"- **Validation Dataset:** `{VAL_JSONL}` ({n_val} samples)\n"
            f"- **Images Location:** `{data_dir / 'raw'}`"
        )
    else:
        status_md = (
            "⚠️ **Dataset archive not found.**\n\n"
            "Please ensure `colab_upload.zip` or `molab_upload.zip` is in the Files sidebar, "
            "then re-run this cell."
        )

    mo.md(status_md)
    return TRAIN_JSONL, VAL_JSONL, workspace_dir


@app.cell
def _(workspace_dir):
    # ── Configuration & Hyperparameters ───────────────────────────
    MODEL_ID = "ibm-granite/granite-docling-258M"
    OUTPUT_DIR = workspace_dir / "models" / "granite-docling-receipt-finetuned"
    FINAL_ADAPTER_DIR = workspace_dir / "models" / "granite-docling-receipt-adapter"

    # Training parameters
    # On NVIDIA RTX Pro 6000 (96 GB VRAM), batch size 4 runs with massive throughput!
    NUM_EPOCHS = 3
    BATCH_SIZE = 4                  # Per-device batch size
    GRADIENT_ACCUMULATION = 4       # Effective batch size = 4 * 4 = 16
    LEARNING_RATE = 2e-4
    MAX_SEQ_LENGTH = 2048
    IMAGE_LONGEST_EDGE = 1536       # High fidelity receipt image resolution
    WARMUP_RATIO = 0.05
    WEIGHT_DECAY = 0.01
    LOGGING_STEPS = 20
    SAVE_STEPS = 100

    # LoRA parameters
    LORA_R = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05

    # 96 GB VRAM allows training in native BFloat16 with zero quantization degradation!
    USE_4BIT = False

    print("✓ Hyperparameters configured:")
    print(f"  Model ID: {MODEL_ID}")
    print(f"  Batch size: {BATCH_SIZE} (Effective batch: {BATCH_SIZE * GRADIENT_ACCUMULATION})")
    print(f"  Epochs: {NUM_EPOCHS}, Learning rate: {LEARNING_RATE}")
    print(f"  Precision: {'Native BFloat16 (Full LoRA)' if not USE_4BIT else '4-bit QLoRA'}")
    return (
        BATCH_SIZE,
        FINAL_ADAPTER_DIR,
        GRADIENT_ACCUMULATION,
        IMAGE_LONGEST_EDGE,
        LEARNING_RATE,
        LOGGING_STEPS,
        LORA_ALPHA,
        LORA_DROPOUT,
        LORA_R,
        MAX_SEQ_LENGTH,
        MODEL_ID,
        NUM_EPOCHS,
        OUTPUT_DIR,
        SAVE_STEPS,
        USE_4BIT,
        WARMUP_RATIO,
        WEIGHT_DECAY,
    )


@app.cell
def _(IMAGE_LONGEST_EDGE, MODEL_ID, USE_4BIT, torch):
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    print(f"Loading processor and model: {MODEL_ID}...")

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.image_processor.size = {"longest_edge": IMAGE_LONGEST_EDGE}

    if USE_4BIT:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
    else:
        # Full bfloat16: Granite-Docling is 258M params (~500MB), fits trivially in 96GB VRAM!
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Model loaded: {total_params / 1e6:.1f}M parameters")
    if torch.cuda.is_available():
        print(f"  VRAM allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return model, processor


@app.cell
def _(Path, TRAIN_JSONL, VAL_JSONL, json):
    from datasets import Dataset

    def resolve_image_path(raw_path_str: str) -> str | None:
        """Resolve image path across absolute, relative, or Colab-staged layouts."""
        p = Path(raw_path_str)
        if p.is_absolute() and p.exists():
            return str(p)

        cwd = Path.cwd()
        candidates = [
            cwd / raw_path_str,
            cwd / "data" / raw_path_str,
            Path("/workspace") / raw_path_str,
            Path("/workspace/data") / raw_path_str,
        ]

        # Extract "data/raw/..." or "raw/..." suffix from any Colab/local path
        parts = p.parts
        for anchor in ("raw", "data"):
            if anchor in parts:
                idx = parts.index(anchor)
                rel = Path(*parts[idx:])
                candidates.extend([
                    cwd / rel,
                    cwd / "data" / rel,
                    Path("/workspace") / rel,
                    Path("/workspace/data") / rel,
                ])

        for cand in candidates:
            if cand.exists():
                return str(cand)
        return None

    def load_jsonl_dataset(jsonl_path: Path) -> list[dict]:
        """Load JSONL records and resolve image paths."""
        samples, missing = [], []
        with open(jsonl_path) as f:
            for line in f:
                if not line.strip():
                    continue
                raw = json.loads(line)
                resolved = resolve_image_path(raw["image_path"])
                if not resolved:
                    missing.append(raw["image_path"])
                    continue
                samples.append({
                    "image_path": resolved,
                    "prompt": raw["conversations"][0]["content"],
                    "response": json.dumps(
                        json.loads(raw["conversations"][1]["content"]),
                        separators=(",", ":"),
                        ensure_ascii=False,
                    ),
                })

        if missing:
            print(f"  ⚠ {len(missing)} image references could not be located, e.g. {missing[0]}")
        assert samples, f"❌ No images found for {jsonl_path}."
        return samples

    def build_messages(prompt: str, response: str | None = None) -> list[dict]:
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

    assert TRAIN_JSONL is not None, "Please upload and extract training data before running this cell."
    train_samples = load_jsonl_dataset(TRAIN_JSONL)
    val_samples = load_jsonl_dataset(VAL_JSONL)

    train_dataset = Dataset.from_list(train_samples)
    val_dataset = Dataset.from_list(val_samples)

    print(f"✓ Datasets loaded:")
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Val:   {len(val_dataset)} samples")
    return build_messages, train_dataset, val_dataset, val_samples


@app.cell
def _(LORA_ALPHA, LORA_DROPOUT, LORA_R, USE_4BIT, model, torch):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if USE_4BIT:
        m = prepare_model_for_kbit_training(model)
    else:
        m = model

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

    lora_model = get_peft_model(m, peft_config)
    lora_model.print_trainable_parameters()

    if torch.cuda.is_available():
        print(f"✓ LoRA applied! VRAM used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return (lora_model,)


@app.cell
def _(
    BATCH_SIZE,
    GRADIENT_ACCUMULATION,
    Image,
    LEARNING_RATE,
    LOGGING_STEPS,
    NUM_EPOCHS,
    OUTPUT_DIR,
    SAVE_STEPS,
    WARMUP_RATIO,
    WEIGHT_DECAY,
    build_messages,
    lora_model,
    math,
    processor,
    torch,
    train_dataset,
    val_dataset,
):
    # ── CRITICAL MOLAB FIX: Clear stale @lru_cache in transformers ──
    # In interactive runtimes, transformers caches `is_accelerate_available` with @lru_cache.
    # We clear the cache and monkeypatch it to True so SFTConfig initializes cleanly.
    import transformers.training_args
    import transformers.utils
    import transformers.utils.import_utils

    for _mod in [transformers.utils.import_utils, transformers.utils, transformers.training_args]:
        if hasattr(_mod, "is_accelerate_available"):
            _fn = getattr(_mod, "is_accelerate_available")
            if hasattr(_fn, "cache_clear"):
                _fn.cache_clear()
            setattr(_mod, "is_accelerate_available", lambda *a, **kw: True)

    from trl import SFTTrainer, SFTConfig

    # With Blackwell GPU, bf16 is fully native in hardware! No GradScaler conflicts!
    training_args = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=False,
        max_length=None,
        dataset_kwargs={"skip_prepare_dataset": True},
        logging_steps=LOGGING_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        eval_strategy="steps",
        eval_steps=SAVE_STEPS,
        save_total_limit=2,
        gradient_checkpointing=True,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        report_to="none",
    )

    IMAGE_TOKEN_ID = getattr(processor, "image_token_id", None) or \
        processor.tokenizer.convert_tokens_to_ids("<image>")

    def collate_fn(examples):
        texts, images_list = [], []
        for example in examples:
            text = processor.apply_chat_template(
                build_messages(example["prompt"], example["response"]),
                tokenize=False,
                add_generation_prompt=False,
            )
            texts.append(text)
            images_list.append([Image.open(example["image_path"]).convert("RGB")])

        batch = processor(
            text=texts,
            images=images_list,
            return_tensors="pt",
            padding=True,
        )

        labels = batch["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        labels[labels == IMAGE_TOKEN_ID] = -100
        batch["labels"] = labels
        return batch

    trainer = SFTTrainer(
        model=lora_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_fn,
        processing_class=processor.tokenizer,
    )

    steps_per_epoch = math.ceil(math.ceil(len(train_dataset) / BATCH_SIZE) / GRADIENT_ACCUMULATION)
    print(f"✓ Trainer ready:")
    print(f"  Total planned optimizer steps: ~{steps_per_epoch * NUM_EPOCHS} ({steps_per_epoch}/epoch)")
    print(f"  Precision: Native BF16 ({training_args.bf16})")
    return (trainer,)


@app.cell
def _(trainer):
    print("🚀 Launching Fine-Tuning...")
    train_result = trainer.train()

    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("=" * 60)
    print(f"  Total Steps:   {train_result.global_step}")
    print(f"  Training Loss: {train_result.training_loss:.4f}")
    print(f"  Runtime:       {train_result.metrics.get('train_runtime', 0) / 60:.1f} mins")
    return


@app.cell
def _(trainer):
    print("📊 Evaluating on Validation Set...")
    eval_results = trainer.evaluate()
    print(f"  Validation Loss: {eval_results.get('eval_loss', 'N/A'):.4f}")
    return


@app.cell
def _(Image, lora_model, processor, torch, val_samples):
    def test_sample_inference(image_path: str, prompt: str) -> str:
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        img = Image.open(image_path).convert("RGB")
        inputs = processor(text=[text], images=[img], return_tensors="pt").to(lora_model.device)

        with torch.no_grad():
            outputs = lora_model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
            )

        gen_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
        return processor.tokenizer.decode(gen_tokens, skip_special_tokens=True)

    print("🔎 Running sample test inference...")
    sample_img_path = val_samples[0]["image_path"]
    sample_prompt = val_samples[0]["prompt"]
    extracted_output = test_sample_inference(sample_img_path, sample_prompt)

    print("\n--- Ground Truth (first 250 chars) ---")
    print(val_samples[0]["response"][:250])
    print("\n--- Model Output (first 350 chars) ---")
    print(extracted_output[:350])
    return


@app.cell
def _(FINAL_ADAPTER_DIR, lora_model, mo, processor, shutil, workspace_dir):
    # ── Export & Package Adapter ───────────────────────────────────
    print(f"Saving adapter to {FINAL_ADAPTER_DIR}...")
    FINAL_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    lora_model.save_pretrained(str(FINAL_ADAPTER_DIR))
    processor.save_pretrained(str(FINAL_ADAPTER_DIR))

    # Create downloadable zip
    zip_dest = workspace_dir / "final_adapter"
    adapter_zip = shutil.make_archive(str(zip_dest), "zip", FINAL_ADAPTER_DIR)
    adapter_size_mb = (workspace_dir / "final_adapter.zip").stat().st_size / (1024 * 1024)

    print(f"✓ Adapter packaged into: {adapter_zip} ({adapter_size_mb:.1f} MB)")

    mo.md(
        f"""
    ### 🎉 Adapter Ready for Download!

    The fine-tuned adapter is packaged at: **`final_adapter.zip`** ({adapter_size_mb:.1f} MB)

    **How to download to your local MacBook:**
    1. Open the **Files sidebar** on the left.
    2. Right-click on **`final_adapter.zip`** ➔ Click **Download**.
    3. On your local machine, unzip it into:
       ```bash
       unzip final_adapter.zip -d models/granite-docling-receipt-adapter/
       ```
    4. Proceed to **Week 7: Local Inference & Validation Pipeline**!
    """
    )
    return


if __name__ == "__main__":
    app.run()
