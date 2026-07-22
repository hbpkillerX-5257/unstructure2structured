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
    """Drop-in FFN that contributes nothing to the residual stream."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


def _layer_forward_skip_ffn(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_values=None,
    **kwargs,
) -> torch.Tensor:
    """Same as Lfm2DecoderLayer.forward but without the FFN residual."""
    residual = hidden_states
    if self.is_attention_layer:
        hidden_states, _ = self.self_attn(
            hidden_states=self.operator_norm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            **kwargs,
        )
    else:
        hidden_states = self.conv(
            hidden_states=self.operator_norm(hidden_states),
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            seq_idx=kwargs.get("seq_idx"),
        )
    return hidden_states + residual


def apply_mid_mlp(
    model: nn.Module,
    keep_layers: tuple[int, ...] | list[int] = DEFAULT_KEEP_MLP_LAYERS,
) -> dict:
    """Replace non-kept layer MLPs with a no-FFN path and free/freeze unused params.

    Important for DDP: ZeroMLP(zeros_like) disconnects autograd from ``ffn_norm``,
    which leaves unused parameters and crashes DistributedDataParallel unless those
    norms are frozen and/or the FFN path is skipped entirely.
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
        # Skip FFN+ffn_norm in forward so those params never need grads
        layer.forward = _layer_forward_skip_ffn.__get__(layer, layer.__class__)
        if hasattr(layer, "ffn_norm"):
            for p in layer.ffn_norm.parameters():
                p.requires_grad_(False)
        removed += 1

    after = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "num_layers": len(layers),
        "mlp_kept_layers": sorted(keep),
        "mlp_removed_layers": removed,
        "mlp_kept_count": kept,
        "params_before": before,
        "trainable_params_after": after,
        "params_after": sum(p.numel() for p in model.parameters()),
        "params_removed": before - sum(p.numel() for p in model.parameters()),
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
