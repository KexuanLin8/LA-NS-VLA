"""Streaming VLM calibration and low-rank spectral projectors."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from os import PathLike
from pathlib import Path
from statistics import median
from typing import Any, TypedDict

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

LOG = logging.getLogger(__name__)


class LayerStats(TypedDict):
    d_in: int
    trace: float
    effective_rank: float
    explained_variance_ratio: float
    max_eig: float
    min_top_k_eig: float


class SpectralFactors(LayerStats):
    U_k: Tensor
    eigenvalues: Tensor


def _matches_layer(name: str, suffixes: Sequence[str], prefix: str | None) -> bool:
    prefix = prefix.rstrip(".") if prefix else ""
    return (
        bool(name)
        and (not prefix or name == prefix or name.startswith(prefix + "."))
        and any(name == suffix or name.endswith("." + suffix) for suffix in suffixes)
    )


class StreamingCovarianceCollector:
    """Collect uncentered input second moments in CPU float64 accumulators.

    If a wide token cache directory is supplied, inputs above the width threshold
    are staged at their original precision and replayed per layer in float32.
    The active mask applies to every hooked layer until cleared with
    ``set_attention_mask(None)``. Pass a boolean or 0/1 mask over the input's
    token axes, or a flat mask in token order.
    """

    def __init__(
        self,
        model: nn.Module,
        target_suffixes: Sequence[str],
        module_prefix: str | None = None,
        *,
        max_tokens_per_layer: int | None = None,
        wide_token_cache_dir: Path | None = None,
        wide_float32_threshold: int = 4096,
    ) -> None:
        if max_tokens_per_layer is not None and max_tokens_per_layer <= 0:
            raise ValueError("max_tokens_per_layer must be positive")
        self._max_tokens = max_tokens_per_layer
        self._wide_cache = wide_token_cache_dir
        self._wide_threshold = wide_float32_threshold
        self._wide_tokens: dict[str, tuple[Path, torch.dtype, int]] = {}
        self._sums: dict[str, Tensor] = {}
        self.token_counts: dict[str, int] = {}
        self._attention_mask: Tensor | None = None
        self._handles: list[RemovableHandle] = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and _matches_layer(name, target_suffixes, module_prefix):
                self._handles.append(module.register_forward_pre_hook(self._make_hook(name), with_kwargs=True))
                self.token_counts[name] = 0

    def _make_hook(self, name: str) -> Callable[[nn.Module, tuple[Any, ...], dict[str, Any]], None]:
        @torch.inference_mode()
        def collect(_module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            count = self.token_counts[name]
            remaining = None if self._max_tokens is None else self._max_tokens - count
            if remaining == 0:
                return

            x: Tensor = args[0] if args else kwargs["input"]
            tokens = x.detach().reshape(-1, x.shape[-1])
            if self._attention_mask is not None:
                mask = self._attention_mask
                valid_shapes = (x.shape[:-1], (tokens.shape[0],))
                if x.ndim == 2:
                    valid_shapes += ((tokens.shape[0], 1),)
                if mask.shape not in valid_shapes:
                    raise ValueError(
                        f"Attention mask shape {tuple(mask.shape)} does not match {name} input {tuple(x.shape)}"
                    )
                tokens = tokens[mask.reshape(-1).to(device=x.device, dtype=torch.bool)]
            tokens = tokens[:remaining]
            if tokens.shape[0] == 0:
                return

            width = tokens.shape[1]
            if self._wide_cache is not None and width > self._wide_threshold:
                if name not in self._wide_tokens:
                    path = self._wide_cache / f"{len(self._wide_tokens)}.tokens"
                    self._wide_tokens[name] = (path, tokens.dtype, width)
                path, dtype, _ = self._wide_tokens[name]
                with path.open("ab") as file:
                    tokens.to(device="cpu", dtype=dtype).contiguous().view(torch.uint8).numpy().tofile(file)
            else:
                tokens = tokens.to(device="cpu", dtype=torch.float64)
                if name not in self._sums:
                    self._sums[name] = tokens.new_zeros((width, width))
                self._sums[name].addmm_(tokens.T, tokens)
            self.token_counts[name] = count + tokens.shape[0]

        return collect

    def set_attention_mask(self, mask: Tensor | None) -> None:
        self._attention_mask = None if mask is None else mask.detach()

    def get_covariances(self) -> dict[str, Tensor]:
        """Return symmetrized second moments for layers with observed tokens."""
        return dict(self.iter_covariances())

    @torch.no_grad()
    def iter_covariances(
        self, *, wide_device: torch.device | str = "cpu",
    ) -> Iterator[tuple[str, Tensor]]:
        """Read one covariance at a time, replaying wide cached tokens in FP32."""
        device = torch.device(wide_device)
        for name, count in self.token_counts.items():
            if not count:
                continue
            if name in self._wide_tokens:
                path, dtype, width = self._wide_tokens[name]
                tokens = torch.from_file(str(path), size=count * width, dtype=dtype).view(count, width)
                yield name, _wide_second_moment(tokens, device)
            else:
                covariance_sum = self._sums[name]
                yield name, (covariance_sum + covariance_sum.T).div_(2 * count)

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.set_attention_mask(None)

    def __enter__(self) -> StreamingCovarianceCollector:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.remove()


def _wide_second_moment(tokens: Tensor, device: torch.device) -> Tensor:
    width = tokens.shape[1]
    covariance = torch.zeros((width, width), device=device, dtype=torch.float32)
    for chunk in tokens.split(2048):
        x = chunk.to(device=device, dtype=torch.float32)
        covariance.addmm_(x.T, x)
    # X.T @ X is symmetric. eigh reads the lower triangle.
    return covariance.div_(len(tokens)).cpu()


def _leading_eigensystem(
    covariance: Tensor, k: int, device: torch.device, dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    spectrum, vectors = torch.linalg.eigh(covariance.to(device=device, dtype=dtype))
    leading = vectors[:, -k:].flip(1).to(device="cpu", dtype=torch.float32).contiguous()
    return spectrum.cpu().clamp_min_(0), leading


@torch.no_grad()
def compute_spectral_factors(
    covariances: Mapping[str, Tensor] | Iterable[tuple[str, Tensor]],
    top_k: int = 256,
    eps: float = 1e-8,
    *,
    wide_float32_threshold: int | None = None,
    device: torch.device | str | None = None,
) -> dict[str, SpectralFactors]:
    """Return CPU spectral factors, optionally using FP32 eigh for wide inputs."""
    if top_k <= 0 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("top_k and eps must be positive")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    result: dict[str, SpectralFactors] = {}
    entries = covariances.items() if isinstance(covariances, Mapping) else covariances
    for name, covariance in entries:
        if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1] or covariance.shape[0] == 0:
            raise ValueError(f"Covariance for {name!r} must be a nonempty square matrix")
        d_in = covariance.shape[0]
        k = min(top_k, d_in)
        wide = wide_float32_threshold is not None and d_in > wide_float32_threshold
        if wide and device.type == "cuda":
            try:
                spectrum, U_k = _leading_eigensystem(covariance, k, device, torch.float32)
            except RuntimeError as error:
                if not isinstance(error, torch.cuda.OutOfMemoryError) and not any(
                    message in str(error).lower() for message in ("out of memory", "status_alloc_failed")
                ):
                    raise
                # Retry after the exception releases references to CUDA tensors.
                spectrum = None
            finally:
                torch.cuda.empty_cache()
            if spectrum is None:
                LOG.warning("CUDA ran out of memory in eigh for %s. Retrying on CPU in float32.", name)
                spectrum, U_k = _leading_eigensystem(covariance, k, torch.device("cpu"), torch.float32)
        else:
            dtype = torch.float32 if wide else torch.float64
            spectrum, U_k = _leading_eigensystem(covariance, k, device, dtype)
        eigenvalues = spectrum[-k:].flip(0)

        trace = spectrum.sum().item()
        probabilities = spectrum / (trace or eps)
        entropy = -torch.special.xlogy(probabilities, probabilities).sum().item()
        result[name] = {
            "U_k": U_k,
            "eigenvalues": eigenvalues,
            "d_in": d_in,
            "trace": trace,
            "effective_rank": math.exp(entropy) if trace else 0.0,
            "explained_variance_ratio": eigenvalues.sum().item() / trace if trace else 0.0,
            "max_eig": eigenvalues[0].item(),
            "min_top_k_eig": eigenvalues[-1].item(),
        }
        del covariance
    return result


def save_calibration(
    path: str | PathLike[str],
    spectral_dict: Mapping[str, SpectralFactors],
    metadata: Mapping[str, Any] | None = None,
) -> None:
    torch.save({"spectral_factors": dict(spectral_dict), "metadata": dict(metadata or {})}, path)


def load_calibration(path: str | PathLike[str]) -> tuple[dict[str, SpectralFactors], dict[str, Any]]:
    """Load a trusted calibration checkpoint onto CPU as (factors, metadata)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint["spectral_factors"], checkpoint["metadata"]


def build_projector_factor(
    U_k: Tensor,
    eigenvalues: Tensor,
    lam: float,
    mode: str = "soft",
    hard_rank: int | None = None,
    *,
    energy_threshold: float | None = None,
    trace: float | None = None,
    min_rank: int = 16,
) -> Tensor:
    """Construct V for I - V V^T, optionally choosing rank by retained trace.

    The energy rule takes precedence over hard_rank and uses all calibrated
    components when their cumulative energy falls short of the threshold.
    """
    if U_k.ndim != 2:
        raise ValueError("U_k must have shape (d_in, k)")
    k = U_k.shape[1]
    if energy_threshold is not None:
        if not 0 < energy_threshold <= 1 or min_rank < 0:
            raise ValueError("Require energy_threshold in (0, 1] and nonnegative min_rank")
        if eigenvalues.shape != (k,):
            raise ValueError("eigenvalues must have one entry per column of U_k")
        cumulative = eigenvalues.to(dtype=torch.float64).clamp_min(0).cumsum(dim=0)
        total = cumulative[-1].item() if k else 0.0
        denom = max(total, trace) if trace is not None and math.isfinite(trace) else total
        rank = (
            torch.searchsorted(cumulative / denom, energy_threshold).item() + 1
            if denom > 0 else k
        )
        k = min(k, max(min_rank, rank))
        hard_rank = k
        U_k, eigenvalues = U_k[:, :k], eigenvalues[:k]
    if mode == "hard":
        rank = hard_rank or k
        if not 0 <= rank <= k:
            raise ValueError("hard_rank must be within the calibrated rank")
        return U_k[:, :rank]
    if mode != "soft":
        raise ValueError(f"Unknown projector mode {mode!r}")
    if eigenvalues.shape != (k,):
        raise ValueError("eigenvalues must have one entry per column of U_k")
    if not math.isfinite(lam) or lam < 0:
        raise ValueError("lam must be finite and nonnegative")
    dtype = torch.promote_types(torch.promote_types(U_k.dtype, eigenvalues.dtype), torch.float32)
    spectrum = eigenvalues.to(device=U_k.device, dtype=dtype).clamp_min(0)
    weights = (spectrum / (spectrum + lam)).sqrt() if lam else spectrum > 0
    return U_k * weights.to(dtype=U_k.dtype)


def _layer_index(name: str, fallback: int) -> int:
    match = re.search(r"(?:^|\.)(?:layers?|blocks?|h)\.(\d+)(?:\.|$)", name)
    if match:
        return int(match[1])
    return next((int(part) for part in name.split(".") if part.isascii() and part.isdecimal()), fallback)


def compute_layerwise_lambdas(
    layer_stats: Mapping[str, Mapping[str, Any]],
    base_lambda: float = 1e-2,
    mode: str = "adaptive",
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    grad_sensitivities: Mapping[str, float] | None = None,
    *,
    scale_mode: str = "absolute",
) -> dict[str, float]:
    """Use block depth for the schedule and reduce lambda for high rank or sensitivity.

    Depth comes from ``layer_idx`` or a numeric module path, with mapping order
    as the fallback. The depth multiplier is 1 at the start, 0.5 at the middle,
    and 3.5 at the end. Available positive metrics are normalized by their medians.
    With mean_eig scaling, base_lambda is a ratio of the layer mean eigenvalue.
    """
    if not math.isfinite(base_lambda) or base_lambda < 0:
        raise ValueError("base_lambda must be finite and nonnegative")
    if scale_mode not in ("absolute", "mean_eig"):
        raise ValueError(f"Unknown lambda scale mode {scale_mode!r}")
    layer_bases = dict.fromkeys(layer_stats, base_lambda)
    if scale_mode == "mean_eig":
        for name, stats in layer_stats.items():
            trace, d_in = stats.get("trace"), stats.get("d_in")
            if trace and d_in and trace > 0 and d_in > 0:
                mean_eig = trace / d_in
                if math.isfinite(mean_eig) and mean_eig > 0:
                    layer_bases[name] *= mean_eig
    if mode == "uniform":
        return layer_bases
    if mode != "adaptive":
        raise ValueError(f"Unknown lambda schedule {mode!r}")
    if not 0 <= min_scale <= max_scale or not math.isfinite(max_scale):
        raise ValueError("Require finite scales with 0 <= min_scale <= max_scale")
    if not layer_stats:
        return {}

    depths = {
        name: int(stats.get("layer_idx", _layer_index(name, i)))
        for i, (name, stats) in enumerate(layer_stats.items())
    }
    first, last = min(depths.values()), max(depths.values())
    ranks = {name: float(stats.get("effective_rank", 0.0)) for name, stats in layer_stats.items()}
    sensitivities = grad_sensitivities or {}
    modifiers = []
    for metric in (ranks, sensitivities):
        positive = {
            name: value
            for name, value in metric.items()
            if name in layer_stats and math.isfinite(value) and value > 0
        }
        if positive:
            modifiers.append((positive, median(positive.values())))

    result = {}
    for name, index in depths.items():
        depth = (index - first) / (last - first) if last > first else 0.0
        scale = 1.0 - 0.5 * min(2.0 * depth, 1.0) + 3.0 * max(2.0 * depth - 1.0, 0.0)
        for metric, typical in modifiers:
            if name in metric:
                scale *= math.sqrt(typical / metric[name])
        result[name] = layer_bases[name] * min(max_scale, max(min_scale, scale))
    return result
