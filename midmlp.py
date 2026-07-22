"""MidMLP surgery for LFM2: keep feed-forward only on selected layers."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn


# Layers 5–10 inclusive (6 of 16) — structure decision zone
DEFAULT_KEEP_MLP_LAYERS = (5, 6, 7, 8, 9, 10)
MIDMLP_CONFIG_NAME = "midmlp_config.json"


class ZeroMLP(nn.Module):
    """FFN stub that adds nothing to the residual stream.

    Uses ``x * 0`` (not ``zeros_like``) so autograd still touches upstream
    ``ffn_norm`` weights — required for DistributedDataParallel.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 0


def apply_mid_mlp(
    model: nn.Module,
    keep_layers: tuple[int, ...] | list[int] = DEFAULT_KEEP_MLP_LAYERS,
) -> dict:
    """Replace non-kept layer MLPs with ZeroMLP and free their parameters.

    Does not reimplement layer.forward (HF LFM2 conv/attn signatures vary by
    transformers version). ZeroMLP keeps the original forward path intact.
    """
    keep = set(int(i) for i in keep_layers)
    layers = model.model.layers
    removed = 0
    kept = 0

    before = sum(p.numel() for p in model.parameters())

    for idx, layer in enumerate(layers):
        if not hasattr(layer, "feed_forward"):
            continue
        if idx in keep:
            kept += 1
            continue
        layer.feed_forward = ZeroMLP()
        removed += 1

    after = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "num_layers": len(layers),
        "mlp_kept_layers": sorted(keep),
        "mlp_removed_layers": removed,
        "mlp_kept_count": kept,
        "params_before": before,
        "params_after": after,
        "params_removed": before - after,
        "trainable_params_after": trainable,
    }


def save_midmlp_config(
    out_dir: str | Path,
    keep_layers: tuple[int, ...] | list[int] = DEFAULT_KEEP_MLP_LAYERS,
    extra: dict | None = None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "keep_mlp_layers": list(keep_layers),
        **(extra or {}),
    }
    path = out_dir / MIDMLP_CONFIG_NAME
    path.write_text(json.dumps(payload, indent=2))
    return path


def load_midmlp_config(model_dir: str | Path) -> list[int]:
    path = Path(model_dir) / MIDMLP_CONFIG_NAME
    if not path.exists():
        return list(DEFAULT_KEEP_MLP_LAYERS)
    data = json.loads(path.read_text())
    return list(data.get("keep_mlp_layers", DEFAULT_KEEP_MLP_LAYERS))


def load_midmlp_model(
    model_dir: str,
    dtype=None,
    device_map=None,
    trust_remote_code: bool = True,
):
    """Load a MidMLP fine-tune and re-apply ZeroMLP on non-kept layers."""
    from transformers import AutoModelForCausalLM

    kwargs = {"trust_remote_code": trust_remote_code}
    if dtype is not None:
        kwargs["dtype"] = dtype
    if device_map is not None:
        kwargs["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
    keep = load_midmlp_config(model_dir)
    apply_mid_mlp(model, keep_layers=keep)
    return model, keep


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
