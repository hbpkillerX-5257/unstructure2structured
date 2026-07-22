#!/usr/bin/env python3
"""MidMLP SFT for content-preserving markdown recovery on LFM2.5-350M-Base.

Usage (conda env basics):
  conda activate basics
  python train_midmlp_sft.py --smoke
  python train_midmlp_sft.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

from midmlp import DEFAULT_KEEP_MLP_LAYERS, apply_mid_mlp, count_trainable, save_midmlp_config

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "checkpoints" / "midmlp_sft"

PROMPT = """Convert the following unstructured text into Markdown.
Keep ALL original wording. Do not summarize, delete, paraphrase, or reorder.
Only add Markdown formatting.

### Text
{input}

### Markdown
"""


def format_example(ex: dict) -> dict:
    prompt = PROMPT.format(input=ex["input"])
    text = prompt + ex["output"].rstrip() + tokenizer.eos_token
    return {"text": text}


class SmokeStopCallback(TrainerCallback):
    def __init__(self, max_steps: int):
        self.max_steps = max_steps

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.max_steps:
            control.should_training_stop = True
        return control


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="LiquidAI/LFM2.5-350M-Base")
    p.add_argument("--train", default=str(DATA / "train.jsonl"))
    p.add_argument("--val", default=str(DATA / "val.jsonl"))
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--keep-mlp", default=",".join(map(str, DEFAULT_KEEP_MLP_LAYERS)))
    p.add_argument("--max-length", type=int, default=1536)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="Tiny run to verify MidMLP + train loop")
    return p.parse_args()


def main():
    global tokenizer
    args = parse_args()
    keep = tuple(int(x) for x in args.keep_mlp.split(",") if x.strip() != "")

    out_dir = Path(args.out)
    if args.smoke:
        out_dir = Path(str(out_dir) + "_smoke")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer/model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    stats = apply_mid_mlp(model, keep_layers=keep)
    stats["trainable_params"] = count_trainable(model)
    print(json.dumps(stats, indent=2))
    (out_dir / "midmlp_stats.json").write_text(json.dumps(stats, indent=2))
    save_midmlp_config(out_dir, keep_layers=keep, extra=stats)

    train_ds = load_dataset("json", data_files=args.train, split="train")
    val_ds = load_dataset("json", data_files=args.val, split="train")
    if args.smoke:
        train_ds = train_ds.select(range(min(32, len(train_ds))))
        val_ds = val_ds.select(range(min(8, len(val_ds))))

    train_ds = train_ds.map(format_example, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(format_example, remove_columns=val_ds.column_names)

    sft_args = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=1.0 if args.smoke else args.epochs,
        max_steps=20 if args.smoke else -1,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum if not args.smoke else 4,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        logging_steps=1 if args.smoke else args.logging_steps,
        eval_strategy="steps",
        eval_steps=5 if args.smoke else args.eval_steps,
        save_strategy="steps",
        save_steps=5 if args.smoke else args.save_steps,
        save_total_limit=2,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        gradient_checkpointing=True,
        max_length=min(1024, args.max_length) if args.smoke else args.max_length,
        packing=False,
        dataset_text_field="text",
        report_to="none",
        seed=args.seed,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )

    print(
        f"Starting {'SMOKE' if args.smoke else 'FULL'} MidMLP SFT | "
        f"train={len(train_ds)} val={len(val_ds)} dtype={dtype} keep_mlp={keep}"
    )
    trainer.train()
    trainer.save_model(str(out_dir / "final"))
    tokenizer.save_pretrained(str(out_dir / "final"))
    save_midmlp_config(out_dir / "final", keep_layers=keep, extra=stats)
    print(f"Saved to {out_dir / 'final'}")


if __name__ == "__main__":
    main()
