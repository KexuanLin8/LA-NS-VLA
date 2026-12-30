"""Train a native LeRobot π₀.₅ ablation arm on LIBERO."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ns_vla import compute_layerwise_lambdas, inject_ns_lora, load_calibration
from scripts.calibrate_smolvla import TARGET_SUFFIXES, configure_logging, positive_int, write_json
from scripts.pi05_common import PALIGEMMA_PROCESSOR, PI05_BASE, PI05_LAYER_PREFIX, load_pi05_policy, pi05_config
from scripts.train_smolvla_nsvla import (
    ARMS, DEFAULT_RENAME_MAP, ArmSummary, parse_rename_map, save_merged_checkpoint as export_merged_checkpoint,
)

LOG = logging.getLogger(__name__)


def configure_pi05_arm(
    policy: nn.Module,
    arm: str,
    *,
    calibration_path: str | Path | None = None,
    lambda_scale_mode: str = "mean_eig",
    lambda_mode: str = "adaptive",
    lambda_base: float = 0.05,
    energy_threshold: float | None = 0.95,
    projector_mode: str = "soft",
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    vlm_grad_scale: float = 0.5,
) -> ArmSummary:
    """Freeze the VLM, leaving the native expert and selected text adapters trainable."""
    if arm not in ARMS:
        raise ValueError(f"Unknown training arm {arm!r}")
    if not math.isfinite(vlm_grad_scale) or vlm_grad_scale < 0:
        raise ValueError("vlm_grad_scale must be finite and nonnegative")

    factors = lambdas = None
    if arm == "ns_lora":
        if calibration_path is None:
            raise ValueError("ns_lora requires a calibration path")
        factors, _ = load_calibration(calibration_path)
        lambdas = compute_layerwise_lambdas(
            factors, base_lambda=lambda_base, mode=lambda_mode, scale_mode=lambda_scale_mode,
        )

    backbone = policy.model.paligemma_with_expert
    policy.config.freeze_vision_encoder = backbone.freeze_vision_encoder = True
    policy.config.train_expert_only = backbone.train_expert_only = True
    backbone._set_requires_grad()
    if arm == "frozen_vlm":
        return {"injected_modules": [], "trainable_params": 0, "projector_memory_mb": 0.0}

    summary: ArmSummary = {**inject_ns_lora(
        policy, TARGET_SUFFIXES, r=lora_r, alpha=lora_alpha, spectral_factors=factors,
        lambda_map=lambdas, mode=projector_mode, module_prefix=PI05_LAYER_PREFIX,
        energy_threshold=energy_threshold if factors is not None else None,
    )}
    names = summary["injected_modules"]
    if not names:
        raise ValueError(f"No native π₀.₅ projections matched under {PI05_LAYER_PREFIX}")
    if lambdas is not None:
        summary["lambda_map"] = {name: lambdas[name] for name in names}
    if arm == "grad_decay":
        def scale_gradient(gradient: Tensor) -> Tensor:
            return gradient * vlm_grad_scale

        for name in names:
            adapter = policy.get_submodule(name)
            adapter.lora_A.register_hook(scale_gradient)
            adapter.lora_B.register_hook(scale_gradient)
    return summary


def save_merged_checkpoint(policy: nn.Module, preprocessor, postprocessor, checkpoint_dir: Path) -> Path:
    """Fold updates on CPU and export FP32 decoder merges for native LeRobot reloads."""
    return export_merged_checkpoint(
        policy, preprocessor, postprocessor, checkpoint_dir, merge_dtype=torch.float32,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--pretrained-policy", default=PI05_BASE)
    parser.add_argument("--tokenizer-name", default=PALIGEMMA_PROCESSOR)
    parser.add_argument("--dataset-repo-id", default="lerobot/libero_spatial_image")
    parser.add_argument("--rename-map", type=parse_rename_map, default=DEFAULT_RENAME_MAP)
    parser.add_argument("--calibration-path", type=Path)
    parser.add_argument("--lambda-scale-mode", choices=("absolute", "mean_eig"), default="mean_eig")
    parser.add_argument("--lambda-mode", choices=("uniform", "adaptive"), default="adaptive")
    parser.add_argument("--lambda-base", type=float, default=0.05)
    parser.add_argument("--energy-threshold", type=float, default=0.95)
    parser.add_argument("--projector-mode", choices=("soft", "hard"), default="soft")
    parser.add_argument("--lora-r", type=positive_int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--vlm-grad-scale", type=float, default=0.5)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--grad-accum-steps", type=positive_int, default=2)
    parser.add_argument("--steps", type=positive_int, default=20_000)
    parser.add_argument("--dry-run-steps", type=positive_int)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-steps", type=int, default=1_000)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-freq", type=positive_int, default=50)
    parser.add_argument("--save-freq", type=positive_int, default=5_000)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.arm == "ns_lora" and (args.calibration_path is None or not args.calibration_path.is_file()):
        parser.error("--arm ns_lora requires --calibration-path pointing to a calibration file")
    if not 0 < args.energy_threshold <= 1:
        parser.error("--energy-threshold must be in (0, 1]")
    for name in ("lr", "grad_clip"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    for name in ("num_workers", "warmup_steps", "weight_decay", "lambda_base", "lora_alpha", "vlm_grad_scale"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be nonnegative and finite")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    return args


def add_missing_quantiles(dataset, stats: dict, feature_keys: list[str]) -> None:
    """Compute PI05's quantiles from raw state/action columns when metadata lacks them."""
    missing = [key for key in feature_keys if {"q01", "q99"} - stats.get(key, {}).keys()]
    if not missing:
        return
    import numpy as np

    LOG.info("Computing LIBERO normalization quantiles for %s", ", ".join(missing))
    columns = dataset.hf_dataset.select_columns(missing).with_format("numpy")[:]
    for key in missing:
        values = np.stack(columns[key])
        q01, q99 = np.quantile(values, (0.01, 0.99), axis=0).astype(np.float32)
        stats.setdefault(key, {}).update(q01=q01, q99=q99)


def load_training_components(args: argparse.Namespace, device: torch.device, *, use_bf16: bool):
    from lerobot.configs import FeatureType, NormalizationMode
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
    from lerobot.processor.rename_processor import rename_stats
    from lerobot.utils.feature_utils import dataset_to_policy_features

    config = pi05_config(args.pretrained_policy, dtype="bfloat16" if use_bf16 else "float32")
    config.gradient_checkpointing = args.gradient_checkpointing
    config.freeze_vision_encoder = config.train_expert_only = True
    metadata = LeRobotDatasetMetadata(args.dataset_repo_id)
    dataset = LeRobotDataset(
        args.dataset_repo_id, delta_timestamps=resolve_delta_timestamps(config, metadata),
    )
    mapped_features = {args.rename_map.get(key, key): value for key, value in dataset.meta.features.items()}
    features = dataset_to_policy_features(mapped_features)
    config.output_features = {key: value for key, value in features.items() if value.type == FeatureType.ACTION}
    config.input_features = {key: value for key, value in features.items() if key not in config.output_features}
    if config.action_feature is None or config.robot_state_feature is None or not config.image_features:
        raise ValueError("π₀.₅ requires action, observation.state, and at least one mapped image feature")

    policy = load_pi05_policy(args.pretrained_policy, config).to(device)
    config.device = str(device)
    # The native PI05Policy constructor calls model.gradient_checkpointing_enable() when configured.
    raw_stats = rename_stats(dataset.meta.stats, {})
    quantile_keys = [
        key for key in dataset.meta.features
        if (feature := features.get(args.rename_map.get(key, key))) is not None
        and config.normalization_mapping.get(feature.type.value) == NormalizationMode.QUANTILES
    ]
    add_missing_quantiles(dataset, raw_stats, quantile_keys)
    stats = rename_stats(raw_stats, args.rename_map)
    preprocess, postprocess = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=args.pretrained_policy,
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "rename_observations_processor": {"rename_map": args.rename_map},
            "normalizer_processor": {
                "features": {**config.input_features, **config.output_features},
                "norm_map": config.normalization_mapping, "stats": stats,
            },
            # Import the policy-specific step above so LeRobot can deserialize the registry name.
            Pi05PrepareStateTokenizerProcessorStep._registry_name: {"max_state_dim": config.max_state_dim},
            "tokenizer_processor": {"tokenizer_name": args.tokenizer_name, "max_length": config.tokenizer_max_length},
        },
        postprocessor_overrides={
            "unnormalizer_processor": {
                "features": config.output_features, "norm_map": config.normalization_mapping, "stats": stats,
            },
        },
    )
    return policy, dataset, preprocess, postprocess


def main() -> None:
    args = parse_args()
    configure_logging()
    from lerobot.utils.random_utils import set_seed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    if args.bf16 and not use_bf16:
        LOG.warning("CUDA BF16 unavailable on %s, using FP32", device)
    steps = min(args.steps, args.dry_run_steps or args.steps)
    warmup_steps = min(args.warmup_steps, steps)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.jsonl"
    if metrics_path.exists():
        raise FileExistsError(f"Training output already exists: {metrics_path}")
    started = perf_counter()

    set_seed(args.seed)
    policy, dataset, preprocessor, postprocessor = load_training_components(args, device, use_bf16=use_bf16)
    injection = configure_pi05_arm(
        policy.train(), args.arm, calibration_path=args.calibration_path, lambda_scale_mode=args.lambda_scale_mode,
        lambda_mode=args.lambda_mode, lambda_base=args.lambda_base, energy_threshold=args.energy_threshold,
        projector_mode=args.projector_mode, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
        vlm_grad_scale=args.vlm_grad_scale,
    )
    trainable = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    if use_bf16:
        # Autocast retains the native BF16 VLM while AdamW uses FP32 trainable parameters and moments.
        for parameter in trainable:
            parameter.data = parameter.data.float()
    optimizer = torch.optim.AdamW(
        trainable, lr=args.lr, betas=policy.config.optimizer_betas, weight_decay=args.weight_decay, foreach=False,
    )

    def lr_multiplier(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    if not len(loader):
        raise ValueError(f"Need at least {args.batch_size} training samples to form a batch")
    set_seed(args.seed)
    effective_batch_size = args.batch_size * args.grad_accum_steps
    LOG.info("%s on %s: %d frames, %d optimizer steps, effective batch size %d",
             args.arm, device, len(dataset), steps, effective_batch_size)

    peak_vram = 0.0
    data_iter = iter(loader)
    with metrics_path.open("x", encoding="utf-8", buffering=1) as metrics_file:
        for step in range(1, steps + 1):
            step_started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            step_loss = torch.zeros((), device=device)
            for _ in range(args.grad_accum_steps):
                raw_batch = next(data_iter, None)
                if raw_batch is None:
                    data_iter = iter(loader)
                    raw_batch = next(data_iter)
                batch = preprocessor(raw_batch)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16, cache_enabled=False):
                    loss, _ = policy(batch)
                (loss / args.grad_accum_steps).backward()
                step_loss += loss.detach().float()
                del batch, raw_batch, loss

            grad_norm = nn.utils.clip_grad_norm_(trainable, args.grad_clip, error_if_nonfinite=True).item()
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            vram = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
            peak_vram = max(peak_vram, vram)
            metrics = {
                "step": step, "loss": step_loss.item() / args.grad_accum_steps, "lr": lr, "grad_norm": grad_norm,
                "step_time_s": perf_counter() - step_started, "vram_gb": vram,
            }
            metrics_file.write(json.dumps(metrics, allow_nan=False) + "\n")
            if step == 1 or step % args.log_freq == 0 or step == steps:
                LOG.info("step %d/%d loss=%.5f grad_norm=%.4f VRAM=%.2f GiB",
                         step, steps, metrics["loss"], grad_norm, vram)
            if step % args.save_freq == 0 or step == steps:
                name = "final" if step == steps else f"step_{step:06d}"
                merged = save_merged_checkpoint(policy, preprocessor, postprocessor, args.output_dir / name)
                LOG.info("Saved %s", merged)

    write_json(args.output_dir / "train_summary.json", {
        "arm": args.arm, "pretrained_policy": args.pretrained_policy, "tokenizer_name": args.tokenizer_name,
        "dataset_repo_id": args.dataset_repo_id, "rename_map": args.rename_map, "steps": steps,
        "batch_size": args.batch_size, "grad_accum_steps": args.grad_accum_steps,
        "effective_batch_size": effective_batch_size, "bf16": use_bf16,
        "gradient_checkpointing": args.gradient_checkpointing,
        "calibration_path": str(args.calibration_path) if args.calibration_path is not None else None,
        "lambda_scale_mode": args.lambda_scale_mode, "lambda_mode": args.lambda_mode, "lambda_base": args.lambda_base,
        "energy_threshold": args.energy_threshold, "projector_mode": args.projector_mode,
        "lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "vlm_grad_scale": args.vlm_grad_scale,
        "trainable_params": sum(parameter.numel() for parameter in trainable), "injection": injection,
        "peak_vram_gb": peak_vram, "wall_clock_seconds": perf_counter() - started, "final_metrics": metrics,
        "seed": args.seed, "merged_policy": str(merged),
    })


if __name__ == "__main__":
    main()
