"""Representation similarity, attention entropy, and VLM drift metrics."""

from __future__ import annotations

import math
from typing import overload

import torch
from torch import Tensor


@torch.no_grad()
def linear_cka(X: Tensor, Y: Tensor) -> float:
    """Compute centered linear CKA for two (samples, features) matrices."""
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0] or X.shape[0] == 0:
        raise ValueError("X and Y must be 2D with the same nonzero sample count")
    X = X.to(dtype=torch.float64)
    Y = Y.to(device=X.device, dtype=torch.float64)
    X = X - X.mean(dim=0)
    Y = Y - Y.mean(dim=0)
    if X.shape[0] < max(X.shape[1], Y.shape[1]):
        xx, yy = X @ X.T, Y @ Y.T
        similarity = (xx * yy).sum()
    else:
        xx, yy = X.T @ X, Y.T @ Y
        similarity = (X.T @ Y).square().sum()
    normalizer = torch.linalg.vector_norm(xx) * torch.linalg.vector_norm(yy)
    if normalizer.item() == 0:
        return 0.0
    return (similarity / normalizer).clamp(0.0, 1.0).item()


@torch.no_grad()
def attention_entropy(attn_probs: Tensor, eps: float = 1e-12) -> float:
    """Average entropy in nats over all rows of key probabilities."""
    if attn_probs.ndim == 0 or attn_probs.numel() == 0:
        raise ValueError("attn_probs must have a nonempty key dimension")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    probs = attn_probs.to(dtype=torch.float64)
    return -(probs * probs.clamp_min(eps).log()).sum(dim=-1).mean().item()


@overload
def measure_rms_drift(delta_W: Tensor, K0: Tensor) -> float: ...


@overload
def measure_rms_drift(delta_W: Tensor, K0: Tensor, lam: float, BA: Tensor) -> tuple[float, float]: ...


@torch.no_grad()
def measure_rms_drift(
    delta_W: Tensor, K0: Tensor, lam: float | None = None, BA: Tensor | None = None
) -> float | tuple[float, float]:
    """Measure RMS drift for column-oriented calibration tokens K0.

    Supply both ``lam`` and the unprojected update ``BA`` to return
    ``(drift, theorem_bound)``. Include the adapter scaling in BA when delta_W
    includes it. The bound applies to the full soft projector on K0; omitted
    eigendirections in a truncated factor can contribute additional drift.
    """
    if delta_W.ndim != 2 or K0.ndim != 2 or delta_W.shape[1] != K0.shape[0] or K0.shape[1] == 0:
        raise ValueError("Expected delta_W (d_out, d_in) and K0 (d_in, N) with N > 0")
    delta_W = delta_W.to(dtype=torch.float64)
    K0 = K0.to(device=delta_W.device, dtype=torch.float64)
    drift = torch.linalg.vector_norm(delta_W @ K0).item() / math.sqrt(K0.shape[1])
    if lam is None and BA is None:
        return drift
    if lam is None or BA is None or BA.shape != delta_W.shape or not math.isfinite(lam) or lam < 0:
        raise ValueError("Provide a finite nonnegative lam and BA with the same shape as delta_W")
    bound = math.sqrt(lam) * torch.linalg.vector_norm(BA.to(dtype=torch.float64)).item() / 2
    return drift, bound
