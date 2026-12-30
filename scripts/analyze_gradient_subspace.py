"""Measure action-gradient overlap and soft-projector retention for Theorem 3.

Average each target weight's native action-loss gradients across shuffled,
full demonstration batches before measuring alignment. The output records
truncated calibration coverage and uses JSON null for undefined ratios.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from itertools import islice
from pathlib import Path
from statistics import fmean
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ns_vla.projector import build_projector_factor, compute_layerwise_lambdas, load_calibration
from scripts import train_pi05_nsvla, train_smolvla_nsvla
from scripts.calibrate_smolvla import (
    POLICY_LAYER_PREFIX, TARGET_SUFFIXES, configure_logging, positive_int, write_json,
)
from scripts.pi05_common import PALIGEMMA_PROCESSOR, PI05_BASE, PI05_LAYER_PREFIX
from scripts.train_smolvla_nsvla import DEFAULT_RENAME_MAP, parse_rename_map

LOG = logging.getLogger(__name__)
SEED = 42
POLICY_DEFAULTS = {"smolvla": "lerobot/smolvla_base", "pi05": PI05_BASE}
DECODER_PREFIXES = {"smolvla": POLICY_LAYER_PREFIX, "pi05": PI05_LAYER_PREFIX}
PROJECTION_NAMES = tuple(suffix.removesuffix("_proj") for suffix in TARGET_SUFFIXES)
METRICS = ("rho_vlm", "rho_vlm_top_eff_rank", "eta_soft", "cosine", "grad_fro_norm")


@torch.no_grad()
def analyze_gradient_alignment(
    grad: Tensor,
    U_k: Tensor,
    eigenvalues: Tensor,
    lam: float,
    effective_rank: float,
    trace: float,
    energy_threshold: float = 0.95,
) -> dict[str, float | int | bool | None]:
    """Measure one mean gradient given leading orthonormal eigenvectors and full trace.

    The principal-subspace rank uses the full activation trace and is capped at
    the stored rank. The soft factor follows the training projector's rank floor.
    The effective rank is rounded to the nearest integer and clipped to [0, k].
    """
    if grad.ndim != 2 or U_k.ndim != 2 or U_k.shape[0] != grad.shape[1]:
        raise ValueError("Expected grad (d_out, d_in) and U_k (d_in, k)")
    k = U_k.shape[1]
    if k > grad.shape[1] or eigenvalues.shape != (k,):
        raise ValueError("Expected one eigenvalue per column of U_k, with k <= d_in")
    if not math.isfinite(trace) or trace < 0 or not math.isfinite(effective_rank) or effective_rank < 0:
        raise ValueError("trace and effective_rank must be finite and nonnegative")

    grad = grad.to(dtype=torch.float64)
    U_k = U_k.to(device=grad.device, dtype=grad.dtype)
    eigenvalues = eigenvalues.to(device=grad.device, dtype=grad.dtype)
    if not torch.isfinite(eigenvalues).all() or not torch.isfinite(U_k).all():
        raise ValueError("Calibration eigenvalues and eigenvectors must be finite")
    # Reuse the training code's full-trace truncation with a zero floor for rho.
    principal = build_projector_factor(
        U_k, eigenvalues, lam, mode="hard", energy_threshold=energy_threshold, trace=trace, min_rank=0,
    )
    cumulative = eigenvalues.clamp_min(0).cumsum(0)
    total = max(trace, cumulative[-1].item() if k else 0.0)
    energy_rank = principal.shape[1] if total > 0 else 0
    coverage = cumulative[energy_rank - 1].item() / total if energy_rank else 0.0
    eff_rank_used = min(k, round(effective_rank))
    V_k = build_projector_factor(
        U_k, eigenvalues, lam, energy_threshold=energy_threshold, trace=trace,
    )

    grad_norm = torch.linalg.vector_norm(grad).item()
    if not math.isfinite(grad_norm):
        raise ValueError("Gradient Frobenius norm must be finite")
    result = {
        "rho_vlm": None,
        "rho_vlm_top_eff_rank": None,
        "eta_soft": None,
        "cosine": None,
        "grad_fro_norm": grad_norm,
        "energy_rank": energy_rank,
        "effective_rank_used": eff_rank_used,
        "projector_rank": V_k.shape[1],
        "activation_energy_fraction": coverage,
        "energy_threshold_met": coverage >= energy_threshold,
    }
    if grad_norm == 0:
        return result

    coordinates = grad @ U_k[:, :max(energy_rank, eff_rank_used)]
    projected = torch.addmm(grad, grad @ V_k, V_k.T, alpha=-1.0)
    projected_norm = torch.linalg.vector_norm(projected).item()
    result.update(
        rho_vlm=(torch.linalg.vector_norm(coordinates[:, :energy_rank]).item() / grad_norm) ** 2,
        rho_vlm_top_eff_rank=(torch.linalg.vector_norm(coordinates[:, :eff_rank_used]).item() / grad_norm) ** 2,
        eta_soft=projected_norm / grad_norm,
    )
    if projected_norm > 0:
        inner_product = torch.dot(grad.flatten(), projected.flatten()).item()
        result["cosine"] = inner_product / grad_norm / projected_norm
    return result


def aggregate_layer_metrics(layers: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Average valid values with equal weight per projection matrix."""
    by_block = defaultdict(list)
    by_projection = defaultdict(list)
    for name, metrics in layers.items():
        block_match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
        projection = name.rsplit(".", 1)[-1].removesuffix("_proj")
        if block_match is None or projection not in PROJECTION_NAMES:
            raise ValueError(f"Expected an indexed decoder projection name, got {name!r}")
        by_block[int(block_match[1])].append(metrics)
        by_projection[projection].append(metrics)

    def summarize(entries: Iterable[Mapping[str, Any]]) -> dict[str, float | int | None]:
        entries = list(entries)
        summary: dict[str, float | int | None] = {"num_layers": len(entries)}
        for metric in METRICS:
            values = [entry[metric] for entry in entries if entry[metric] is not None]
            summary[metric] = fmean(values) if values else None
        summary["num_nonzero_gradients"] = sum(entry["grad_fro_norm"] > 0 for entry in entries)
        summary["num_defined_cosines"] = sum(entry["cosine"] is not None for entry in entries)
        return summary

    return {
        "per_block": {f"L{index}": summarize(by_block[index]) for index in sorted(by_block)},
        "per_projection": {
            projection: summarize(by_projection[projection])
            for projection in PROJECTION_NAMES if projection in by_projection
        },
        "overall": summarize(layers.values()),
    }


def collect_action_gradients(
    policy: nn.Module,
    weights: Mapping[str, nn.Parameter],
    batches: Iterable[Any],
    preprocess: Callable[[Any], Any],
    num_batches: int,
    device: torch.device,
    *,
    use_bf16: bool,
) -> tuple[dict[str, Tensor], dict[str, int]]:
    """Return CPU FP32 batch means and per-weight autograd connection counts."""
    policy.requires_grad_(False)
    parameters = tuple(weights.values())
    for parameter in parameters:
        parameter.requires_grad_(True)
    sums: dict[str, Tensor] = {}
    connected = dict.fromkeys(weights, 0)
    observed = 0
    for observed, raw_batch in enumerate(islice(batches, num_batches), 1):
        batch = preprocess(raw_batch)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16, cache_enabled=False):
            loss, _ = policy(batch)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise ValueError(f"Nonfinite action loss in batch {observed}")
        if loss.requires_grad:
            gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
            for name, grad in zip(weights, gradients, strict=True):
                if grad is None:
                    continue
                connected[name] += 1
                grad_cpu = grad.detach().to(device="cpu", dtype=torch.float32, copy=name not in sums)
                if name in sums:
                    sums[name].add_(grad_cpu)
                else:
                    sums[name] = grad_cpu
            del gradients, grad
        LOG.info("Action-loss batch %d/%d, loss=%.6g", observed, num_batches, loss_value)
        del batch, loss
    if observed != num_batches:
        raise ValueError(f"Expected {num_batches} full batches, received {observed}")
    for grad_sum in sums.values():
        grad_sum.div_(num_batches)
    return sums, connected


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--arch", choices=POLICY_DEFAULTS, default="smolvla")
    parser.add_argument("--pretrained-policy", help="Policy ID or path, defaults to the chosen architecture's base")
    parser.add_argument("--calibration-path", type=Path, required=True, help="Saved spectral factors (.pt)")
    parser.add_argument("--dataset-repo-id", default="lerobot/libero_spatial_image")
    parser.add_argument("--rename-map", type=parse_rename_map, default=DEFAULT_RENAME_MAP,
                        help="JSON mapping from dataset keys to policy keys")
    parser.add_argument("--num-batches", type=positive_int, default=16)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--lambda-scale-mode", choices=("absolute", "mean_eig"), default="mean_eig")
    parser.add_argument("--lambda-mode", choices=("uniform", "adaptive"), default="adaptive")
    parser.add_argument("--lambda-base", type=float, default=0.05)
    parser.add_argument("--energy-threshold", type=float, default=0.95)
    parser.add_argument("--tokenizer-name", help="Tokenizer ID or path for pi05")
    parser.add_argument("--output-json", type=Path, required=True, help="Destination for the diagnostic report")
    args = parser.parse_args(argv)
    args.pretrained_policy = args.pretrained_policy or POLICY_DEFAULTS[args.arch]
    if args.arch == "pi05" and args.tokenizer_name is None:
        args.tokenizer_name = PALIGEMMA_PROCESSOR
    if not math.isfinite(args.lambda_base) or args.lambda_base < 0:
        parser.error("--lambda-base must be finite and nonnegative")
    if not 0 < args.energy_threshold <= 1:
        parser.error("--energy-threshold must be in (0, 1]")
    return args


def load_diagnostic_components(args: argparse.Namespace, device: torch.device, *, use_bf16: bool):
    if args.arch == "pi05":
        args.gradient_checkpointing = device.type == "cuda"
        policy, dataset, preprocess, _ = train_pi05_nsvla.load_training_components(
            args, device, use_bf16=use_bf16,
        )
        return policy, dataset, preprocess

    from lerobot.processor.rename_processor import rename_batch_keys

    policy, dataset, preprocessor, _ = train_smolvla_nsvla.load_training_components(args, device)

    def preprocess(raw_batch):
        return preprocessor(rename_batch_keys(raw_batch, args.rename_map))

    return policy, dataset, preprocess


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_logging()
    factors, calibration_metadata = load_calibration(args.calibration_path)
    prefix = DECODER_PREFIXES[args.arch]
    calibration_prefix = calibration_metadata.get("key_prefix", prefix).rstrip(".")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(SEED)
    policy, dataset, preprocess = load_diagnostic_components(args, device, use_bf16=use_bf16)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    if len(loader) < args.num_batches:
        raise ValueError(f"Dataset has {len(loader)} full batches of size {args.batch_size}, "
                         f"but {args.num_batches} were requested")

    weights = {
        name: module.weight for name, module in policy.named_modules()
        if isinstance(module, nn.Linear) and name.startswith(prefix + ".")
        and name.rsplit(".", 1)[-1] in TARGET_SUFFIXES
    }
    if not weights:
        raise ValueError(f"No target Linear projections found under {prefix}")
    matched = {}
    for name, weight in weights.items():
        relative = name.removeprefix(prefix + ".")
        key = f"{calibration_prefix}.{relative}" if calibration_prefix else relative
        if key not in factors:
            raise ValueError(f"Missing calibration factors for policy projection {name!r} (expected {key!r})")
        factor = factors[key]
        if factor["d_in"] != weight.shape[1] or factor["U_k"].shape[0] != weight.shape[1]:
            raise ValueError(f"Calibration input width does not match policy weight {name!r}")
        matched[name] = factor
    del factors
    lambdas = compute_layerwise_lambdas(
        matched, base_lambda=args.lambda_base, scale_mode=args.lambda_scale_mode, mode=args.lambda_mode,
    )

    torch.manual_seed(SEED)
    gradients, connected = collect_action_gradients(
        policy.train(), weights, loader, preprocess, args.num_batches, device, use_bf16=use_bf16,
    )
    shapes = {name: weight.shape for name, weight in weights.items()}
    del policy, weights
    layers = {}
    for name, factor in matched.items():
        grad = gradients.pop(name, None)
        if grad is None:
            grad = torch.zeros(shapes[name], dtype=torch.float32)
        try:
            metrics = analyze_gradient_alignment(
                grad, factor["U_k"], factor["eigenvalues"], lambdas[name],
                factor["effective_rank"], factor["trace"], args.energy_threshold,
            )
        except ValueError as error:
            raise ValueError(f"Cannot analyze {name}: {error}") from error
        layers[name] = {
            **metrics,
            "lambda": lambdas[name],
            "trace": factor["trace"],
            "effective_rank": factor["effective_rank"],
            "calibrated_rank": factor["U_k"].shape[1],
            "gradient_batches": connected[name],
        }

    report = {
        "arch": args.arch,
        "pretrained_policy": args.pretrained_policy,
        "calibration_path": str(args.calibration_path),
        "calibration_metadata": calibration_metadata,
        "dataset_repo_id": args.dataset_repo_id,
        "rename_map": args.rename_map,
        "tokenizer_name": args.tokenizer_name,
        "num_batches": args.num_batches,
        "batch_size": args.batch_size,
        "seed": SEED,
        "device": str(device),
        "bf16_autocast": use_bf16,
        "lambda_scale_mode": args.lambda_scale_mode,
        "lambda_mode": args.lambda_mode,
        "lambda_base": args.lambda_base,
        "energy_threshold": args.energy_threshold,
        "layers": layers,
        **aggregate_layer_metrics(layers),
    }
    write_json(args.output_json, report)
    LOG.info("Wrote alignment metrics for %d projections to %s", len(layers), args.output_json)


if __name__ == "__main__":
    main()
