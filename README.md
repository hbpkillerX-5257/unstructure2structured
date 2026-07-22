# Unstructured → Markdown (MidMLP)

Content-preserving Markdown recovery with a surgically light **LFM2.5-350M** model: keep only middle MLP blocks (**MidMLP**), train with vanilla SFT on reverse-degraded Markdown pairs.

## Idea

1. Start from clean Markdown (Wikipedia-markdown + note-style MD)
2. **Degrade** it (strip headings/bold/lists/tables → messy plain text)
3. Train: `degraded → original markdown`
4. Architecture: LFM2.5-350M-Base with MLP only on layers **5–10** (~354M → ~213M params)

This avoids teacher distillation (small LLMs tended to summarize / drop content).

## Repo layout

| Path | Role |
|---|---|
| `build_dataset.py` | Build `data/train.jsonl` + `data/val.jsonl` |
| `midmlp.py` | MidMLP surgery + save/load helpers |
| `train_midmlp_sft.py` | Local single-GPU SFT (laptop / small GPU) |
| `run_on_kaggle.py` | **Multi-GPU SFT for Kaggle 2× T4** |
| `data/` | Prebuilt training pairs |
| `requirements.txt` | Python deps |

## Quickstart (local)

```bash
conda activate basics   # or: pip install -r requirements.txt
python build_dataset.py --n-train 3000 --n-val 300
python train_midmlp_sft.py --epochs 1 --max-length 1280
```

Reload a MidMLP checkpoint:

```python
from midmlp import load_midmlp_model
model, keep = load_midmlp_model("checkpoints/midmlp_sft/final", device_map="cuda")
```

## Train on Kaggle (2× T4) — use both GPUs

1. Create a Notebook with **Accelerator: GPU T4 x2**
2. Clone this repo into `/kaggle/working` (or add as a Kaggle dataset)
3. Run:

```python
!pip install -q -r requirements.txt

# CRITICAL: launch with 2 processes so both T4s are used (DDP)
!accelerate launch --multi_gpu --num_processes 2 --num_machines 1 --mixed_precision fp16 --dynamo_backend no run_on_kaggle.py \
  --epochs 5 \
  --max-length 3072 \
  --batch-size 2 \
  --grad-accum 4
```

Equivalent with `torchrun`:

```python
!torchrun --standalone --nproc_per_node=2 run_on_kaggle.py --epochs 5 --max-length 3072
```

### Why this launch matters

| Launch | GPUs used |
|---|---|
| `python run_on_kaggle.py` | **1** (wrong for 2×T4) |
| `accelerate launch --num_processes 2 ...` | **2** (DDP) |
| `torchrun --nproc_per_node=2 ...` | **2** (DDP) |

Defaults target an **effective batch of 16** (`2 × 2 GPUs × 4 accum`), **fp16** (T4 has no bf16), **5 epochs**, **3072** context.

Outputs land in `/kaggle/working/midmlp_sft/final` (includes `midmlp_config.json`).

### Optional HF token

If the base model download is gated/rate-limited:

```python
import os
os.environ["HF_TOKEN"] = "hf_..."  # or add a Kaggle Secret
```

## Data format

```json
{"id": "...", "input": "<degraded text>", "output": "<gold markdown>", "meta": {...}}
```

Invariant: content words in `input` ≈ `strip_markdown(output)`.

## Status

Local 1-epoch MidMLP SFT on a 6GB laptop confirmed the pipeline, but quality was not usable yet (surgery + short training). Kaggle 2×T4 is the intended serious training run (more epochs, longer context, both GPUs).

## License

Code in this repo: MIT.  
Base weights: see [LiquidAI/LFM2.5-350M-Base](https://huggingface.co/LiquidAI/LFM2.5-350M-Base).  
Data sources: Wikipedia-markdown / MDFiles — respect their licenses.
