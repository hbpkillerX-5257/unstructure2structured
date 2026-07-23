#!/usr/bin/env python3
"""MidMLP SFT on Kaggle 2x T4 (or any multi-GPU box).

Launch with BOTH GPUs (required for correct utilization):

  # From a Kaggle notebook cell (Accelerator: GPU T4 x2):
  !pip install -q -r requirements.txt
  !accelerate launch --multi_gpu --num_processes 2 --num_machines 1 --mixed_precision fp16 --dynamo_backend no run_on_kaggle.py

  # Or torchrun:
  !torchrun --standalone --nproc_per_node=2 run_on_kaggle.py

T4 notes:
  - No bfloat16 → fp16
  - ~16GB each → longer context + larger micro-batch than a laptop GPU

This script:
  1) Builds / loads degraded-markdown JSONL pairs
  2) Loads LFM2.5-350M-Base
  3) Applies MidMLP (keep middle FFN layers only)
  4) Runs multi-GPU SFT via TRL + Accelerate DDP
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

IS_KAGGLE = Path("/kaggle/working").exists()
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
OUT_DIR = Path("/kaggle/working/midmlp_sft") if IS_KAGGLE else ROOT / "checkpoints" / "midmlp_sft_kaggle"

PROMPT = """Convert the following unstructured text into Markdown.
Keep ALL original wording. Do not summarize, delete, paraphrase, or reorder.
Only add Markdown formatting.

### Text
{input}

### Markdown
"""

RESPONSE_TEMPLATE = "### Markdown\n"  # documented separator; dataset uses prompt/completion fields


def parse_args():
    p = argparse.ArgumentParser(description="MidMLP SFT for 2x T4 / multi-GPU")
    p.add_argument("--model", default="LiquidAI/LFM2.5-350M-Base")
    p.add_argument("--train", default=str(DATA_DIR / "train.jsonl"))
    p.add_argument("--val", default=str(DATA_DIR / "val.jsonl"))
    p.add_argument("--out", default=str(OUT_DIR))
    p.add_argument("--keep-mlp", default="5,6,7,8,9,10")
    p.add_argument("--max-length", type=int, default=3072, help="Longer context OK on 2xT4")
    p.add_argument("--epochs", type=float, default=5.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=2, help="Per-GPU micro batch")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--build-data", action="store_true", help="Force rebuild JSONL")
    p.add_argument("--n-train", type=int, default=3000)
    p.add_argument("--n-val", type=int, default=300)
    p.add_argument(
        "--resume",
        default="auto",
        help="Resume path, 'auto' (latest checkpoint under --out), or 'none'",
    )
    p.add_argument(
        "--force-single-process-guard",
        action="store_true",
        help="Allow running without torchrun/accelerate (debug only)",
    )
    return p.parse_args()


def find_latest_checkpoint(out_dir: Path) -> str | None:
    ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    return str(ckpts[-1]) if ckpts else None


_WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)


def checkpoint_has_weights(path: Path) -> bool:
    return path.is_dir() and any((path / name).exists() for name in _WEIGHT_FILES)


def describe_checkpoint(path: Path) -> str:
    if not path.exists():
        return f"path does not exist: {path}"
    if not path.is_dir():
        return f"not a directory: {path}"
    entries = sorted(p.name for p in path.iterdir())
    return f"{path} contents ({len(entries)}): {entries[:40]}"


def prepare_resume_checkpoint(resume: str, out_dir: Path) -> str:
    """Validate HF Trainer checkpoint; copy out of /kaggle/input if needed."""
    import shutil

    src = Path(resume)
    if not checkpoint_has_weights(src):
        raise FileNotFoundError(
            "Not a valid Transformers checkpoint (need model.safetensors or pytorch_model.bin).\n"
            f"{describe_checkpoint(src)}\n"
            "If this was from a SIGKILL mid-save, the folder is incomplete — use an earlier "
            "checkpoint or start with --resume none.\n"
            "Inspect with: !ls -lh YOUR_CHECKPOINT_PATH"
        )

    # Kaggle input is read-only; copy into working so Trainer can read reliably
    if str(src).startswith("/kaggle/input"):
        dest = out_dir / src.name
        if state_is_main := True:  # noqa: placeholder replaced below
            pass
        out_dir.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest)
        print(f"Copying checkpoint {src} -> {dest}")
        shutil.copytree(src, dest)
        if not checkpoint_has_weights(dest):
            raise FileNotFoundError(f"Copy failed validation: {describe_checkpoint(dest)}")
        return str(dest)
    return str(src)


def ensure_data(args) -> None:
    train_path = Path(args.train)
    val_path = Path(args.val)
    if train_path.exists() and val_path.exists() and not args.build_data:
        print(f"Using existing data: {train_path} / {val_path}")
        return
    print("Building dataset (wikipedia-markdown degrade pipeline)...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT / "build_dataset.py"),
        "--n-train",
        str(args.n_train),
        "--n-val",
        str(args.n_val),
        "--wiki-articles",
        "6000",
    ]
    subprocess.check_call(cmd, cwd=str(ROOT))


def main():
    args = parse_args()
    keep = tuple(int(x) for x in args.keep_mlp.split(",") if x.strip() != "")

    from accelerate import PartialState
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    from midmlp import apply_mid_mlp, count_trainable, save_midmlp_config

    class _CudaCacheCallback(TrainerCallback):
        """Reduce peak RAM/VRAM spikes around eval/save (Kaggle SIGKILL -9)."""

        def on_evaluate(self, args, state, control, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return control

        def on_save(self, args, state, control, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return control

    state = PartialState()
    world_size = state.num_processes
    local_rank = state.local_process_index

    if world_size < 2 and not args.force_single_process_guard:
        print(
            "WARNING: only 1 process visible. For 2x T4 use:\n"
            "  accelerate launch --multi_gpu --num_processes 2 --num_machines 1 --mixed_precision fp16 --dynamo_backend no run_on_kaggle.py\n"
            "or:\n"
            "  torchrun --standalone --nproc_per_node=2 run_on_kaggle.py"
        )

    if state.is_main_process:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        ensure_data(args)
    state.wait_for_everyone()

    if state.is_main_process:
        print(f"Processes={world_size} | local_rank={local_rank}")
        print(f"CUDA device count={torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  cuda:{i} {torch.cuda.get_device_name(i)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Keep master weights in FP32. GradScaler + fp16=True will autocast the forward.
    # Loading the whole model as float16 causes: "Attempting to unscale FP16 gradients."
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float32,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    stats = apply_mid_mlp(model, keep_layers=keep)
    stats["trainable_params"] = count_trainable(model)
    if state.is_main_process:
        print(json.dumps(stats, indent=2))
        save_midmlp_config(args.out, keep_layers=keep, extra=stats)
        (Path(args.out) / "midmlp_stats.json").write_text(json.dumps(stats, indent=2))

    def format_example(ex):
        # prompt-completion format → TRL completion_only_loss
        return {
            "prompt": PROMPT.format(input=ex["input"]),
            "completion": ex["output"].rstrip() + tokenizer.eos_token,
        }

    train_ds = load_dataset("json", data_files=args.train, split="train")
    val_ds = load_dataset("json", data_files=args.val, split="train")
    train_ds = train_ds.map(format_example, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(format_example, remove_columns=val_ds.column_names)

    # Effective batch ≈ per_device_batch * num_gpus * grad_accum
    # defaults on 2xT4: 2 * 2 * 4 = 16
    # ~850 steps/epoch at defaults → warmup ~3% ≈ 128 steps over 5 epochs
    approx_steps = max(
        1,
        int(
            (len(train_ds) / max(1, args.batch_size * world_size * args.grad_accum))
            * args.epochs
        ),
    )
    warmup_steps = max(1, int(approx_steps * args.warmup_ratio))

    sft_args = SFTConfig(
        output_dir=str(args.out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=warmup_steps,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        # Kaggle often SIGKILL (-9) while dumping optimizer+model; save model only
        save_total_limit=1,
        save_only_model=True,
        bf16=False,
        fp16=True,  # mixed precision autocast (T4 has no bf16)
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        packing=False,
        completion_only_loss=True,
        report_to="none",
        seed=args.seed,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        dataloader_num_workers=0,  # lower host RAM on Kaggle
        ddp_find_unused_parameters=True,  # MidMLP ZeroMLP path
        remove_unused_columns=False,
        # Avoid keeping/reloading an extra "best" copy (RAM spike / SIGKILL)
        load_best_model_at_end=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        callbacks=[_CudaCacheCallback()],
    )

    resume_from = None
    if args.resume == "auto":
        resume_from = find_latest_checkpoint(Path(args.out))
    elif args.resume not in ("none", "", None):
        resume_from = args.resume
    if state.is_main_process and resume_from:
        print(f"Resuming from {resume_from}")

    if state.is_main_process:
        eff = args.batch_size * max(world_size, 1) * args.grad_accum
        print(
            f"Starting MidMLP SFT | train={len(train_ds)} val={len(val_ds)} "
            f"max_length={args.max_length} epochs={args.epochs} "
            f"effective_batch={eff} mixed_precision=fp16(master=fp32) keep_mlp={keep}"
        )

    trainer.train(resume_from_checkpoint=resume_from)

    state.wait_for_everyone()
    if state.is_main_process:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        final_dir = Path(args.out) / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        save_midmlp_config(final_dir, keep_layers=keep, extra=stats)
        print(f"Saved to {final_dir}")
        if IS_KAGGLE:
            print("Kaggle output: /kaggle/working/midmlp_sft/final")


if __name__ == "__main__":
    main()
