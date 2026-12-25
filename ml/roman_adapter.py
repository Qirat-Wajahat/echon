"""A small trained add-on that teaches the text-emotion model Roman Urdu.

The base classifier learned from English and Urdu-script text and reads Roman
Urdu ("dil bohat udaas hai") poorly. This LoRA adapter (a few MB) was trained by
ml/scripts/train_roman_adapter.py. It is switched on only while Roman Urdu or
mixed text is scored, so English and Urdu-script results are exactly those of
the base model.
"""

import contextlib
import json
import os

import torch
from torch import nn

ADAPTER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "roman_urdu_adapter")
RANK = 16
ALPHA = 32


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = RANK, alpha: int = ALPHA):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.normal_(self.down.weight, std=1.0 / rank)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank
        self.enabled = False

    @property
    def weight(self):  # some transformer blocks read the weight's dtype
        return self.base.weight

    def forward(self, x):
        out = self.base(x)
        return out + self.up(self.down(x)) * self.scale if self.enabled else out


def attach(model: nn.Module) -> list[LoRALinear]:
    """Wrap every linear layer inside the transformer blocks and the head."""
    layers = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            path = f"{name}.{child_name}"
            if isinstance(child, nn.Linear) and (".layers." in path or path.startswith("head.")):
                wrapped = LoRALinear(child)
                setattr(module, child_name, wrapped)
                layers.append(wrapped)
    return layers


def adapter_state(model: nn.Module) -> dict:
    return {key: value.detach().half().contiguous() for key, value in model.state_dict().items()
            if ".down." in key or ".up." in key}


@contextlib.contextmanager
def enabled(layers: list[LoRALinear]):
    for layer in layers:
        layer.enabled = True
    try:
        yield
    finally:
        for layer in layers:
            layer.enabled = False


def load(model: nn.Module, directory: str = ADAPTER_DIR) -> list[LoRALinear]:
    """Attach the trained adapter; an empty list when it is not installed."""
    path = os.path.join(directory, "adapter.safetensors")
    if not os.path.exists(path) or os.getenv("ECHON_ROMAN_ADAPTER", "1") == "0":
        return []
    from safetensors.torch import load_file
    layers = attach(model)
    state = {key: value.float() for key, value in load_file(path).items()}
    missing = set(adapter_state(model)) ^ set(state)
    if missing:
        raise ValueError(f"Roman Urdu adapter does not match the text model: {sorted(missing)[:3]}")
    model.load_state_dict(state, strict=False)
    return layers


def describe(directory: str = ADAPTER_DIR) -> dict | None:
    path = os.path.join(directory, "training.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
