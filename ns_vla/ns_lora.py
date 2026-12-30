"""Optimizer-invariant LoRA with a fixed right spectral projector."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import NotRequired, TypedDict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .projector import SpectralFactors, _matches_layer, build_projector_factor


class InjectionSummary(TypedDict):
    injected_modules: list[str]
    trainable_params: int
    projector_memory_mb: float
    effective_ranks_used: NotRequired[dict[str, int]]


class NSLoRALinear(nn.Module):
    """Train a low-rank update to a frozen linear layer."""

    V_k: Tensor | None

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        V_k: Tensor | None = None,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank must be positive")
        if V_k is not None and (V_k.ndim != 2 or V_k.shape[0] != base_layer.in_features):
            raise ValueError("V_k must have shape (base_layer.in_features, k)")

        weight = base_layer.weight
        self.base_layer = base_layer
        self.lora_A = nn.Parameter(weight.new_empty((r, base_layer.in_features)))
        self.lora_B = nn.Parameter(weight.new_zeros((base_layer.out_features, r)))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / r
        self.lora_dropout = nn.Dropout(dropout)
        factor = None if V_k is None else V_k.detach().to(device=weight.device, copy=True)
        self.register_buffer("V_k", factor)
        self.base_layer.requires_grad_(False)
        self.train(base_layer.training)

    @property
    def weight(self) -> Tensor:
        """Expose the frozen base weight for native attention dtype checks."""
        return self.base_layer.weight

    def effective_A(self) -> Tensor:
        if self.V_k is None:
            return self.lora_A

        # Subtracting close matrices is sensitive to low-precision matmuls.
        dtype = torch.promote_types(torch.promote_types(self.lora_A.dtype, self.V_k.dtype), torch.float32)
        with torch.autocast(device_type=self.lora_A.device.type, enabled=False):
            A = self.lora_A.to(dtype=dtype)
            V_k = self.V_k.to(device=A.device, dtype=dtype)
            projected = A - (A @ V_k) @ V_k.T
        return projected.to(dtype=self.lora_A.dtype)

    def delta_weight(self) -> Tensor:
        return (self.lora_B @ self.effective_A()) * self.scaling

    def forward(self, input: Tensor) -> Tensor:
        adaptation = F.linear(self.lora_dropout(input), self.effective_A())
        return self.base_layer(input) + F.linear(adaptation, self.lora_B) * self.scaling

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        """Fold the adapter into a plain frozen Linear for inference."""
        base = self.base_layer
        merged = nn.Linear(
            base.in_features,
            base.out_features,
            bias=base.bias is not None,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        with torch.autocast(device_type=base.weight.device.type, enabled=False):
            merged.weight.copy_(base.weight + self.delta_weight())
        if base.bias is not None:
            merged.bias.copy_(base.bias)
        return merged.requires_grad_(False).train(self.training)


def inject_ns_lora(
    model: nn.Module,
    target_suffixes: Sequence[str],
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
    spectral_factors: Mapping[str, SpectralFactors] | None = None,
    lambda_map: Mapping[str, float] | None = None,
    mode: str = "soft",
    hard_rank: int | None = None,
    module_prefix: str | None = None,
    *,
    energy_threshold: float | None = None,
) -> InjectionSummary:
    """Wrap matching linear submodules and report the new adapter parameters and buffer MiB.

    With calibration, every matched layer must have spectral factors. A layer
    without a lambda override uses the configured base value of 1e-2.
    """
    targets = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and _matches_layer(name, target_suffixes, module_prefix)
    ]
    factors: dict[str, Tensor] = {}
    if spectral_factors is not None:
        lambdas = lambda_map or {}
        for name, module in targets:
            if name not in spectral_factors:
                raise KeyError(f"Missing spectral factors for {name!r}")
            entry = spectral_factors[name]
            factor = build_projector_factor(
                entry["U_k"], entry["eigenvalues"], lambdas.get(name, 1e-2), mode, hard_rank,
                energy_threshold=energy_threshold, trace=entry.get("trace"),
            )
            if factor.shape[0] != module.in_features:
                raise ValueError(f"Projector width for {name!r} must be {module.in_features}")
            factors[name] = factor

    trainable_params = 0
    buffer_bytes = 0
    ranks = {name: factor.shape[1] for name, factor in factors.items()} if energy_threshold is not None else None
    for name, module in targets:
        adapter = NSLoRALinear(module, r, alpha, dropout, factors.pop(name, None))
        model.set_submodule(name, adapter)
        trainable_params += adapter.lora_A.numel() + adapter.lora_B.numel()
        if adapter.V_k is not None:
            buffer_bytes += adapter.V_k.numel() * adapter.V_k.element_size()
    summary: InjectionSummary = {
        "injected_modules": [name for name, _ in targets],
        "trainable_params": trainable_params,
        "projector_memory_mb": buffer_bytes / (1024**2),
    }
    if ranks is not None:
        summary["effective_ranks_used"] = ranks
    return summary


def merge_ns_lora(model: nn.Module, *, dtype: torch.dtype | None = None) -> int:
    """Replace all NS-LoRA submodules in-place and return the replacement count."""
    adapters = [
        (name, module)
        for name, module in model.named_modules(remove_duplicate=False)
        if name and isinstance(module, NSLoRALinear)
    ]
    merged: dict[NSLoRALinear, nn.Linear] = {}
    for name, adapter in adapters:
        if adapter not in merged:
            if dtype is not None:
                adapter.to(dtype=dtype)
            merged[adapter] = adapter.to_merged_linear()
        model.set_submodule(name, merged[adapter])
    return len(adapters)
