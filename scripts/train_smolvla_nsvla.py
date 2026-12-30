"""Fine-tune a SmolVLA policy arm and export standalone merged LeRobot checkpoints."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import NotRequired

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ns_vla import NSLoRALinear, compute_layerwise_lambdas, inject_ns_lora, load_calibration, merge_ns_lora
from ns_vla.ns_lora import InjectionSummary
from ns_vla.projector import build_projector_factor
from scripts.calibrate_smolvla import POLICY_LAYER_PREFIX, TARGET_SUFFIXES


ARMS = ("frozen_vlm", "standard_lora", "ns_lora", "grad_decay")
SMOLVLA_ARMS = (*ARMS, "lora_null", "lora_null_svd", "grad_proj", "post_adamw", "full_ft", "random_subspace", "inflora")
CALIBRATED_ARMS = ("ns_lora", "lora_null", "lora_null_svd", "grad_proj", "post_adamw", "random_subspace", "inflora")
DEFAULT_RENAME_MAP = '{"observation.images.wrist_image": "observation.images.image2"}'
LOG = logging.getLogger(__name__)


class SmolVLAProjection(NSLoRALinear):
    @property
    def weight(self) -> Tensor:
        """Expose the base weight for SmolVLA's attention dtype checks."""
        return self.base_layer.weight


class ArmSummary(InjectionSummary):
    lambda_map: NotRequired[dict[str, float]]
    lora_null_svd_stats: NotRequired[dict[str, float]]
    inflora_stats: NotRequired[dict[str, float]]


def build_random_spectral_factors(
    spectral_factors: dict[str, dict[str, Tensor | float]],
    *,
    seed: int = 42,
) -> dict[str, dict[str, Tensor | float]]:
    """Replace calibrated eigenvectors U_k with matched-shape Haar-random orthonormal bases Q_k.

    Preserves per-layer eigenvalues and trace verbatim so build_projector_factor produces the exact
    same projector rank k_l, layer-wise lambda_l, and singular-value damping spectrum as ns_lora.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed + 10_007)
    random_factors: dict[str, dict[str, Tensor | float]] = {}
    for name in sorted(spectral_factors):
        stats = spectral_factors[name]
        u_k = stats["U_k"]
        assert isinstance(u_k, Tensor)
        d_in, k_stored = u_k.shape
        gaussian = torch.randn((d_in, k_stored), generator=gen, dtype=torch.float64)
        q_k, r_mat = torch.linalg.qr(gaussian, mode="reduced")
        # Canonicalize column signs for Haar distribution.
        signs = torch.where(torch.diagonal(r_mat) >= 0, 1.0, -1.0)
        q_k = (q_k * signs.unsqueeze(0)).to(dtype=u_k.dtype)
        random_factors[name] = {**stats, "U_k": q_k}
    return random_factors


@torch.no_grad()
def initialize_inflora_adapters(
    policy: nn.Module,
    adapter_names: list[str],
    spectral_factors: dict[str, dict[str, Tensor | float]],
    batch_forward_fn,
    *,
    num_batches: int = 32,
    hard_rank: int | None = None,
    energy_threshold: float | None = 0.95,
) -> dict[str, float]:
    """InfLoRA (Liang & Li, CVPR 2024) initialization for frozen A inside the VLM null space.

    Streams new-task (robotic) input covariance C_new on each target linear layer, projects it
    onto P_perp = I - U_k U_k^T of the calibrated VLM subspace, sets frozen lora_A rows to the
    top-r eigenvectors of P_perp C_new P_perp (maximizing new-task energy strictly in the VLM null
    space), and preserves initial per-row norm for fair AdamW learning-rate scaling.
    """
    cov_sums: dict[str, Tensor] = {}
    token_counts: dict[str, int] = dict.fromkeys(adapter_names, 0)
    handles = []

    def make_hook(layer_name: str):
        def _pre_hook(_mod: nn.Module, inputs: tuple[Tensor, ...]) -> None:
            if not inputs or not isinstance(inputs[0], Tensor):
                return
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).to(dtype=torch.float32)
            if x.shape[0] == 0:
                return
            gram = (x.T @ x).cpu().to(dtype=torch.float64)
            if layer_name not in cov_sums:
                cov_sums[layer_name] = gram
            else:
                cov_sums[layer_name].add_(gram)
            token_counts[layer_name] += int(x.shape[0])
        return _pre_hook

    was_training = policy.training
    policy.eval()
    for name in adapter_names:
        adapter = policy.get_submodule(name)
        handles.append(adapter.base_layer.register_forward_pre_hook(make_hook(name)))
    try:
        for _ in range(num_batches):
            batch_forward_fn()
    finally:
        for h in handles:
            h.remove()
        policy.train(was_training)

    max_vlm_overlap = 0.0
    initialized_from_cov = 0
    for name in adapter_names:
        adapter = policy.get_submodule(name)
        stats = spectral_factors[name]
        u_top = build_projector_factor(
            stats["U_k"],
            stats["eigenvalues"],
            0.0,
            mode="hard",
            hard_rank=hard_rank,
            energy_threshold=energy_threshold,
            trace=stats.get("trace"),
        ).to(device="cpu", dtype=torch.float64)
        r_rank, d_in = adapter.lora_A.shape
        orig_norms = adapter.lora_A.detach().to(device="cpu", dtype=torch.float64).norm(dim=1, keepdim=True).clamp_min(1e-12)

        if name in cov_sums and token_counts[name] > 0:
            c_new = cov_sums[name] / float(token_counts[name])
            # Project C_new strictly into P_perp = I - U_top U_top^T: C_proj = P_perp C_new P_perp.
            u_t_c = u_top.T @ c_new
            c_proj = c_new - u_top @ u_t_c
            c_proj = c_proj - (c_proj @ u_top) @ u_top.T
            c_proj = 0.5 * (c_proj + c_proj.T)
            eigvals, eigvecs = torch.linalg.eigh(c_proj)
            top_vecs = eigvecs[:, -r_rank:].flip(dims=[1]).T  # (r, d_in)
            # Re-orthogonalize against u_top to remove floating-point residual.
            top_vecs = top_vecs - (top_vecs @ u_top) @ u_top.T
            row_norms = top_vecs.norm(dim=1, keepdim=True)
            if (row_norms > 1e-8).all():
                a_null = top_vecs / row_norms
                initialized_from_cov += 1
            else:
                a_raw = adapter.lora_A.detach().to(device="cpu", dtype=torch.float64)
                a_null = a_raw - (a_raw @ u_top) @ u_top.T
                a_null = a_null / a_null.norm(dim=1, keepdim=True).clamp_min(1e-12)
        else:
            a_raw = adapter.lora_A.detach().to(device="cpu", dtype=torch.float64)
            a_null = a_raw - (a_raw @ u_top) @ u_top.T
            a_null = a_null / a_null.norm(dim=1, keepdim=True).clamp_min(1e-12)

        a_scaled = a_null * orig_norms
        overlap = (a_scaled @ u_top).abs().max().item()
        max_vlm_overlap = max(max_vlm_overlap, overlap)
        adapter.lora_A.data.copy_(a_scaled.to(device=adapter.lora_A.device, dtype=adapter.lora_A.dtype))
        adapter.lora_A.requires_grad = False

    return {
        "inflora_layers_from_cov": float(initialized_from_cov),
        "inflora_max_vlm_overlap": float(max_vlm_overlap),
    }


@torch.no_grad()
def project_post_adamw_adapters(policy: nn.Module, adapter_names: list[str]) -> None:
    """Apply post-step spectral projection A <- A (I - V_k V_k^T) after AdamW updates."""
    for name in adapter_names:
        adapter = policy.get_submodule(name)
        v_k = getattr(adapter, "post_proj_V_k", None)
        if v_k is None:
            continue
        v = v_k.to(device=adapter.lora_A.device, dtype=torch.float32)
        a = adapter.lora_A.data.to(dtype=torch.float32)
        adapter.lora_A.data.copy_((a - (a @ v) @ v.T).to(dtype=adapter.lora_A.dtype))


@torch.no_grad()
def initialize_lora_null_svd_adapter(
    adapter: NSLoRALinear,
    u_top: Tensor,
) -> tuple[float, float]:
    """Authentic LoRA-Null (Tang et al., 2025, arXiv:2503.02659v2 Eq. 8-11) initialization.

    Projects base weight W_0 into the hard null space P_perp = I - U_top U_top^T, computes
    the top-r SVD of W_0 P_perp = U_r S_r V_r^T, initializes trainable (B, A) so that
    scaling * B @ A = U_r S_r V_r^T, and subtracts that component from base_layer.weight so
    initial merged weights equal W_0 identically while both A and B remain trainable.
    """
    if adapter.scaling <= 0:
        raise ValueError("lora_null_svd requires positive LoRA scaling (alpha > 0)")
    r_rank = int(adapter.lora_A.shape[0])
    w0_fp64 = adapter.base_layer.weight.detach().to(device="cpu", dtype=torch.float64)
    u_fp64 = u_top.detach().to(device="cpu", dtype=torch.float64)

    # W_null = W_0 (I - U_top U_top^T)
    w_null = w0_fp64 - (w0_fp64 @ u_fp64) @ u_fp64.T
    u_mat, s_vals, vh_mat = torch.linalg.svd(w_null, full_matrices=False)
    u_r = u_mat[:, :r_rank]
    s_r = s_vals[:r_rank].clamp_min(0.0)
    vh_r = vh_mat[:r_rank, :]
    # Ensure zero-singular-value rows (if any) are also orthogonal to U_top.
    vh_r = vh_r - (vh_r @ u_fp64) @ u_fp64.T

    sqrt_s = torch.sqrt(s_r)
    inv_sqrt_scaling = 1.0 / math.sqrt(adapter.scaling)
    b_init = (u_r * sqrt_s.unsqueeze(0)) * inv_sqrt_scaling
    a_init = (sqrt_s.unsqueeze(1) * vh_r) * inv_sqrt_scaling
    delta_init = (b_init @ a_init) * adapter.scaling
    w_res = w0_fp64 - delta_init

    device = adapter.base_layer.weight.device
    dtype = adapter.base_layer.weight.dtype
    adapter.base_layer.weight.data.copy_(w_res.to(device=device, dtype=dtype))
    adapter.lora_B.data.copy_(b_init.to(device=adapter.lora_B.device, dtype=adapter.lora_B.dtype))
    adapter.lora_A.data.copy_(a_init.to(device=adapter.lora_A.device, dtype=adapter.lora_A.dtype))
    adapter.lora_A.requires_grad = True
    adapter.lora_B.requires_grad = True

    reconstructed = (
        adapter.base_layer.weight.detach().to(device="cpu", dtype=torch.float64)
        + adapter.delta_weight().detach().to(device="cpu", dtype=torch.float64)
    )
    rel_err = float((reconstructed - w0_fp64).norm().item() / max(w0_fp64.norm().item(), 1e-12))
    vlm_overlap = float((a_init @ u_fp64).abs().max().item())
    return rel_err, vlm_overlap


def configure_smolvla_arm(
    policy: nn.Module,
    arm: str,
    *,
    calibration_path: str | Path | None = None,
    lambda_mode: str = "adaptive",
    lambda_base: float = 1e-2,
    lambda_scale_mode: str = "absolute",
    projector_mode: str = "soft",
    hard_rank: int | None = None,
    energy_threshold: float | None = None,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    vlm_grad_scale: float = 0.5,
    seed: int = 42,
) -> ArmSummary:
    """Freeze the VLM and, if selected, add trainable adapters to its text decoder."""
    if arm not in SMOLVLA_ARMS:
        raise ValueError(f"Unknown training arm {arm!r}")

    spectral_factors = lambda_map = None
    if arm in CALIBRATED_ARMS:
        if calibration_path is None:
            raise ValueError(f"{arm} requires a calibration path")
        spectral_factors, _ = load_calibration(calibration_path)
        lambda_map = compute_layerwise_lambdas(
            spectral_factors, base_lambda=lambda_base, mode=lambda_mode, scale_mode=lambda_scale_mode,
        )

    expert = policy.model.vlm_with_expert
    policy.config.freeze_vision_encoder = expert.freeze_vision_encoder = True
    if arm == "full_ft":
        # Controlled Full-FT baseline: unfreeze all VLM text-decoder weights alongside the action expert.
        # SmolVLAPolicy.from_pretrained initializes with train_expert_only=True, which sets all VLM
        # requires_grad=False; re-enable them before calling set_requires_grad() so LeRobot's
        # vision-encoder freeze and unused-tail-layer freeze apply faithfully.
        policy.config.train_expert_only = expert.train_expert_only = False
        for param in expert.vlm.parameters():
            param.requires_grad = True
        expert.set_requires_grad()
        expert.vlm.train(policy.training)
        if expert.freeze_vision_encoder:
            vision_model = (
                expert.get_vlm_model().vision_model
                if hasattr(expert, "get_vlm_model")
                else expert.vlm.model.vision_model
            )
            vision_model.eval()
        vlm_params = sum(p.numel() for p in expert.vlm.parameters() if p.requires_grad)
        if vlm_params <= 0:
            raise RuntimeError("full_ft failed to unfreeze any VLM parameters")
        return {"injected_modules": [], "trainable_params": vlm_params, "projector_memory_mb": 0.0}
    policy.config.train_expert_only = expert.train_expert_only = True
    expert.set_requires_grad()

    if arm == "frozen_vlm":
        return {"injected_modules": [], "trainable_params": 0, "projector_memory_mb": 0.0}

    forward_factors = None
    if arm == "ns_lora":
        forward_factors = spectral_factors
    elif arm == "random_subspace":
        assert spectral_factors is not None
        forward_factors = build_random_spectral_factors(spectral_factors, seed=seed)
    injection = inject_ns_lora(
        policy,
        target_suffixes=TARGET_SUFFIXES,
        r=lora_r,
        alpha=lora_alpha,
        dropout=lora_dropout,
        spectral_factors=forward_factors,
        lambda_map=lambda_map if arm in ("ns_lora", "random_subspace") else None,
        mode=projector_mode,
        hard_rank=hard_rank,
        module_prefix=POLICY_LAYER_PREFIX,
        energy_threshold=energy_threshold if forward_factors is not None else None,
    )
    summary: ArmSummary = {**injection}
    if not summary["injected_modules"]:
        raise ValueError(f"No decoder projections matched under {POLICY_LAYER_PREFIX!r}")
    if lambda_map is not None:
        summary["lambda_map"] = {name: lambda_map[name] for name in summary["injected_modules"]}

    def scale_gradient(gradient: Tensor) -> Tensor:
        return gradient * vlm_grad_scale

    for name in summary["injected_modules"]:
        adapter = policy.get_submodule(name)
        # The subclass adds only an accessor, preserving the injected parameters and buffers.
        adapter.__class__ = SmolVLAProjection
        # LeRobot leaves the frozen VLM in eval mode even when the policy is training.
        adapter.lora_dropout.train(policy.training)
        if arm == "grad_decay":
            adapter.lora_A.register_hook(scale_gradient)
            adapter.lora_B.register_hook(scale_gradient)
        elif arm == "lora_null":
            # Frozen-Null LoRA: initialize A strictly in the orthogonal null space of
            # calibrated VLM activations and freeze A so only B adapts.
            assert spectral_factors is not None
            stats = spectral_factors[name]
            factor = build_projector_factor(
                stats["U_k"],
                stats["eigenvalues"],
                0.0,
                mode="hard",
                hard_rank=hard_rank,
                energy_threshold=energy_threshold,
                trace=stats.get("trace"),
            ).to(device=adapter.lora_A.device, dtype=torch.float32)
            with torch.no_grad():
                a_fp32 = adapter.lora_A.data.to(dtype=torch.float32)
                orig_norm = a_fp32.norm(dim=1, keepdim=True).clamp_min(1e-12)
                a_null = a_fp32 - (a_fp32 @ factor) @ factor.T
                new_norm = a_null.norm(dim=1, keepdim=True).clamp_min(1e-12)
                adapter.lora_A.data.copy_((a_null * (orig_norm / new_norm)).to(dtype=adapter.lora_A.dtype))
            adapter.lora_A.requires_grad = False
        elif arm == "lora_null_svd":
            # Authentic LoRA-Null (Tang et al., 2025, arXiv:2503.02659v2): SVD init of W_0 P_perp
            # with residual base-weight compensation; both A and B remain trainable.
            assert spectral_factors is not None
            stats = spectral_factors[name]
            u_top = build_projector_factor(
                stats["U_k"],
                stats["eigenvalues"],
                0.0,
                mode="hard",
                hard_rank=hard_rank,
                energy_threshold=energy_threshold,
                trace=stats.get("trace"),
            )
            rel_err, vlm_overlap = initialize_lora_null_svd_adapter(adapter, u_top)
            svd_stats = summary.setdefault("lora_null_svd_stats", {"max_init_rel_err": 0.0, "max_init_vlm_overlap": 0.0})
            svd_stats["max_init_rel_err"] = max(svd_stats["max_init_rel_err"], rel_err)
            svd_stats["max_init_vlm_overlap"] = max(svd_stats["max_init_vlm_overlap"], vlm_overlap)
        elif arm == "post_adamw":
            # Post-step parameter projection: unconstrained AdamW step followed by A <- A P.
            assert spectral_factors is not None and lambda_map is not None
            stats = spectral_factors[name]
            factor = build_projector_factor(
                stats["U_k"],
                stats["eigenvalues"],
                lambda_map[name],
                mode=projector_mode,
                hard_rank=hard_rank,
                energy_threshold=energy_threshold,
                trace=stats.get("trace"),
            ).to(dtype=torch.float32)
            adapter.register_buffer("post_proj_V_k", factor, persistent=False)
            with torch.no_grad():
                v = factor.to(device=adapter.lora_A.device, dtype=torch.float32)
                a = adapter.lora_A.data.to(dtype=torch.float32)
                adapter.lora_A.data.copy_((a - (a @ v) @ v.T).to(dtype=adapter.lora_A.dtype))
        elif arm == "grad_proj":
            # Heuristic Gradient Projection under AdamW (direct empirical test of Theorem 2):
            # applies the identical soft spectral projector to grad(lora_A) instead of forward reparam.
            assert spectral_factors is not None and lambda_map is not None
            stats = spectral_factors[name]
            factor = build_projector_factor(
                stats["U_k"],
                stats["eigenvalues"],
                lambda_map[name],
                mode=projector_mode,
                hard_rank=hard_rank,
                energy_threshold=energy_threshold,
                trace=stats.get("trace"),
            ).to(dtype=torch.float32)
            adapter.register_buffer("grad_proj_V_k", factor, persistent=False)

            def make_grad_proj_hook(mod: nn.Module):
                def _hook(gradient: Tensor) -> Tensor:
                    v = mod.grad_proj_V_k.to(device=gradient.device, dtype=torch.float32)
                    g = gradient.to(dtype=torch.float32)
                    return (g - (g @ v) @ v.T).to(dtype=gradient.dtype)
                return _hook

            adapter.lora_A.register_hook(make_grad_proj_hook(adapter))
        elif arm == "inflora":
            # InfLoRA (Liang & Li, CVPR 2024): lora_A will be initialized from top-r eigenvectors
            # of P_perp C_new P_perp once the training dataloader is ready, then kept frozen.
            adapter.lora_A.requires_grad = False
    if arm in ("lora_null", "inflora"):
        summary["trainable_params"] = sum(
            p.numel() for name in summary["injected_modules"]
            for p in policy.get_submodule(name).parameters() if p.requires_grad
        )
    return summary


@torch.no_grad()
def save_merged_checkpoint(
    policy: nn.Module, preprocessor, postprocessor, checkpoint_dir: Path, *, merge_dtype: torch.dtype | None = None,
) -> Path:
    """Export an inference checkpoint by cloning and merging the policy on CPU."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    merged_path = checkpoint_dir / "merged_policy"
    if merged_path.exists():
        raise FileExistsError(f"Checkpoint already exists: {merged_path}")

    # Seed deepcopy with CPU copies so it never duplicates model parameters on the GPU.
    memo = {
        id(param): nn.Parameter(param.detach().to("cpu", copy=True), requires_grad=param.requires_grad)
        for param in policy.parameters()
    }
    memo.update({id(buf): buf.detach().to("cpu", copy=True) for buf in policy.buffers()})
    merged_policy = copy.deepcopy(policy, memo).eval()
    if merge_dtype is not None:
        merged_policy.config.dtype = (
            merge_dtype
            if isinstance(getattr(merged_policy.config, "dtype", None), torch.dtype)
            else str(merge_dtype).removeprefix("torch.")
        )
    # Constructing replacement linears initializes them before copying in the merged weights.
    with torch.random.fork_rng(devices=[]):
        merge_ns_lora(merged_policy, dtype=merge_dtype)
    # The export contains the full VLM. Reload it into FP32 modules to preserve merged updates.
    if getattr(merged_policy.config, "load_vlm_weights", False):
        merged_policy.config.load_vlm_weights = False

    with TemporaryDirectory(prefix=".merged-policy-", dir=checkpoint_dir) as staging:
        staged_policy = Path(staging) / "merged_policy"
        staged_policy.mkdir()
        merged_policy.save_pretrained(staged_policy)
        preprocessor.save_pretrained(staged_policy, config_filename="policy_preprocessor.json")
        postprocessor.save_pretrained(staged_policy, config_filename="policy_postprocessor.json")
        staged_policy.rename(merged_path)
    return merged_path


def parse_rename_map(raw: str) -> dict[str, str]:
    try:
        mapping = json.loads(raw)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"Invalid rename-map JSON: {error.msg}") from error
    if not isinstance(mapping, dict) or not all(
        key and isinstance(value, str) and value for key, value in mapping.items()
    ):
        raise argparse.ArgumentTypeError("Expected a JSON object mapping nonempty strings to nonempty strings")
    return mapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--arm", required=True, choices=SMOLVLA_ARMS)
    parser.add_argument("--pretrained-policy", default="lerobot/smolvla_base")
    parser.add_argument("--dataset-repo-id", default="lerobot/libero_spatial_image")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Optional local LeRobotDataset root directory")
    parser.add_argument("--video-backend", default=None, help="Optional LeRobotDataset video backend (e.g. pyav)")
    parser.add_argument("--cache-jpeg-ram", action="store_true", help="Preload dataset video frames as compressed JPEG bytes in RAM for fast training")
    parser.add_argument("--rename-map", type=parse_rename_map, default=DEFAULT_RENAME_MAP,
                        help="JSON mapping from dataset keys to policy keys")
    parser.add_argument("--calibration-path", type=Path, help="Saved spectral calibration, required for ns_lora")
    parser.add_argument("--lambda-mode", choices=("uniform", "adaptive"), default="adaptive")
    parser.add_argument("--lambda-base", type=float, default=1e-2)
    parser.add_argument("--lambda-scale-mode", choices=("absolute", "mean_eig"), default="absolute")
    parser.add_argument("--projector-mode", choices=("soft", "hard"), default="soft")
    parser.add_argument("--hard-rank", type=int)
    parser.add_argument("--energy-threshold", type=float, help="Retained trace fraction in (0, 1], overriding hard rank")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--vlm-grad-scale", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-freq", type=int, default=50)
    parser.add_argument("--save-freq", type=int, default=5_000)
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for a new training run")
    parser.add_argument("--dry-run-steps", type=int, help="Cap the optimizer steps for a smoke test")
    args = parser.parse_args()

    if args.arm in CALIBRATED_ARMS and (args.calibration_path is None or not args.calibration_path.is_file()):
        parser.error(f"--arm {args.arm} requires --calibration-path pointing to a calibration file")
    for name in ("steps", "batch_size", "log_freq", "save_freq", "lora_r", "hard_rank", "dry_run_steps", "lr", "grad_clip"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    for name in ("num_workers", "warmup_steps", "weight_decay", "lambda_base", "lora_alpha", "vlm_grad_scale"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be nonnegative and finite")
    if not 0 <= args.lora_dropout <= 1:
        parser.error("--lora-dropout must be in [0, 1]")
    if args.energy_threshold is not None and not 0 < args.energy_threshold <= 1:
        parser.error("--energy-threshold must be in (0, 1]")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    return args


def _rename_dict_keys(d: dict, rename_map: dict[str, str]) -> dict:
    if not rename_map:
        return dict(d)
    return {rename_map.get(k, k): v for k, v in d.items()}


class FastRAMVideoDataset(torch.utils.data.Dataset):
    """Preloads LeRobotDataset MP4s into compressed JPEG bytes in RAM for zero-seek training."""

    def __init__(self, base_dataset, chunk_size: int):
        import av
        import cv2
        import numpy as np

        self.meta = base_dataset.meta
        self.chunk_size = int(chunk_size)
        self.video_keys = list(base_dataset.meta.video_keys)

        # Pull tabular columns into memory once (zero Arrow overhead per step).
        reader = base_dataset._ensure_reader() if hasattr(base_dataset, "_ensure_reader") else base_dataset
        hf = reader.hf_dataset
        self.states = np.asarray(hf["observation.state"], dtype=np.float32)
        self.actions = np.asarray(hf["action"], dtype=np.float32)
        self.ep_indices = np.asarray(hf["episode_index"], dtype=np.int64)
        self.task_indices = np.asarray(hf["task_index"], dtype=np.int64)
        self.tasks_map = {int(idx): str(task) for idx, task in enumerate(base_dataset.meta.tasks.index)} \
            if hasattr(base_dataset.meta.tasks, "index") and not isinstance(base_dataset.meta.tasks, dict) \
            else {int(k): str(v) for k, v in base_dataset.meta.tasks.items()}

        # Compute exact [start, end) global index bounds per episode.
        self.ep_bounds: dict[int, tuple[int, int]] = {}
        n_total = len(self.states)
        start = 0
        for i in range(1, n_total + 1):
            if i == n_total or self.ep_indices[i] != self.ep_indices[start]:
                self.ep_bounds[int(self.ep_indices[start])] = (start, i)
                start = i

        # Decode each video file sequentially ONCE with exact PTS timestamps, then map each global
        # frame via LeRobot's exact `from_timestamp + frame_index / fps` (immune to B-frame concat offsets).
        # Cache the encoded JPEG list to disk next to the dataset so subsequent arms load in ~2 seconds!
        fps = float(base_dataset.meta.fps)
        episodes_df = base_dataset.meta.episodes
        root = Path(base_dataset.root)
        cache_file = root / ".jpeg_ram_cache.pt"
        t0 = perf_counter()
        if cache_file.is_file():
            self.jpeg_cache = torch.load(cache_file, map_location="cpu", weights_only=False)
            total_mb = sum(sum(len(b) for b in v) for v in self.jpeg_cache.values()) / (1024 * 1024)
            LOG.info("Loaded cached %d frames x %d cameras from %s (%.1f MB) in %.1fs", n_total, len(self.video_keys), cache_file, total_mb, perf_counter() - t0)
        else:
            self.jpeg_cache: dict[str, list[bytes]] = {}
            for vkey in self.video_keys:
                file_cache: dict[tuple[int, int], tuple[np.ndarray, list[bytes]]] = {}
                mapped: list[bytes] = []
                for ep_row in episodes_df:
                    ep_idx = int(ep_row["episode_index"])
                    ep_start, ep_end = self.ep_bounds[ep_idx]
                    c_idx = int(ep_row[f"videos/{vkey}/chunk_index"])
                    f_idx = int(ep_row[f"videos/{vkey}/file_index"])
                    from_ts = float(ep_row[f"videos/{vkey}/from_timestamp"])
                    if (c_idx, f_idx) not in file_cache:
                        mp4 = root / "videos" / vkey / f"chunk-{c_idx:03d}" / f"file-{f_idx:03d}.mp4"
                        pts_list: list[float] = []
                        bufs: list[bytes] = []
                        with av.open(str(mp4)) as container:
                            stream = container.streams.video[0]
                            tb = float(stream.time_base)
                            for frame in container.decode(video=0):
                                pts_s = float(frame.pts) * tb if frame.pts is not None else len(pts_list) / fps
                                rgb = frame.to_ndarray(format="rgb24")
                                ok, enc = cv2.imencode(".jpg", rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                                if not ok:
                                    raise RuntimeError(f"JPEG encode failed for {mp4}")
                                pts_list.append(pts_s)
                                bufs.append(enc.tobytes())
                        file_cache[(c_idx, f_idx)] = (np.asarray(pts_list, dtype=np.float64), bufs)
                    pts_arr, bufs = file_cache[(c_idx, f_idx)]
                    n_ep = ep_end - ep_start
                    q_ts = from_ts + np.arange(n_ep, dtype=np.float64) / fps
                    pos = np.searchsorted(pts_arr, q_ts)
                    pos = np.clip(pos, 0, len(pts_arr) - 1)
                    prev = np.clip(pos - 1, 0, len(pts_arr) - 1)
                    use_prev = np.abs(pts_arr[prev] - q_ts) < np.abs(pts_arr[pos] - q_ts)
                    best = np.where(use_prev, prev, pos)
                    for b_idx in best:
                        mapped.append(bufs[int(b_idx)])
                assert len(mapped) == n_total, f"Mapped frame count mismatch for {vkey}: {len(mapped)} vs {n_total}"
                self.jpeg_cache[vkey] = mapped
            total_mb = sum(sum(len(b) for b in v) for v in self.jpeg_cache.values()) / (1024 * 1024)
            LOG.info("Cached %d frames x %d cameras in RAM (%.1f MB JPEG) in %.1fs", n_total, len(self.video_keys), total_mb, perf_counter() - t0)
            try:
                tmp_cache = cache_file.with_suffix(".pt.tmp")
                torch.save(self.jpeg_cache, tmp_cache)
                tmp_cache.replace(cache_file)
                LOG.info("Saved disk JPEG cache -> %s", cache_file)
            except Exception as exc:
                LOG.warning("Could not persist JPEG cache to disk: %s", exc)

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> dict:
        import cv2
        import numpy as np

        ep = int(self.ep_indices[idx])
        _, ep_end = self.ep_bounds[ep]
        # Build exact future action chunk [chunk_size, D] + boolean action_is_pad mask
        end_idx = min(idx + self.chunk_size, ep_end)
        valid_len = end_idx - idx
        if valid_len == self.chunk_size:
            act_chunk = self.actions[idx:end_idx]
            pad_mask = np.zeros(self.chunk_size, dtype=bool)
        else:
            pad_n = self.chunk_size - valid_len
            act_chunk = np.concatenate([self.actions[idx:end_idx], np.repeat(self.actions[ep_end - 1:ep_end], pad_n, axis=0)], axis=0)
            pad_mask = np.zeros(self.chunk_size, dtype=bool)
            pad_mask[valid_len:] = True

        item = {
            "observation.state": torch.from_numpy(self.states[idx].copy()),
            "action": torch.from_numpy(act_chunk.copy()),
            "action_is_pad": torch.from_numpy(pad_mask),
            "task": self.tasks_map[int(self.task_indices[idx])],
        }
        for vkey in self.video_keys:
            buf = np.frombuffer(self.jpeg_cache[vkey][idx], dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            rgb = bgr[:, :, ::-1].copy()
            item[vkey] = torch.from_numpy(rgb).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
        return item


def load_training_components(args: argparse.Namespace, device: torch.device):
    # Keep LeRobot optional for --help and arm/checkpoint unit tests.
    import inspect
    from lerobot.configs import FeatureType
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor.rename_processor import rename_stats
    from lerobot.utils.feature_utils import dataset_to_policy_features

    config = SmolVLAConfig.from_pretrained(args.pretrained_policy)
    config.device = str(device)
    metadata = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    if len(inspect.signature(resolve_delta_timestamps).parameters) >= 3:
        delta_ts = resolve_delta_timestamps(config, metadata, args.rename_map)
    else:
        delta_ts = resolve_delta_timestamps(config, metadata)
    ds_kwargs = {"root": args.dataset_root}
    if getattr(args, "video_backend", None) is not None:
        ds_kwargs["video_backend"] = args.video_backend
    dataset = LeRobotDataset(
        args.dataset_repo_id,
        delta_timestamps=delta_ts,
        **ds_kwargs,
    )

    # Derive the dimensions as LeRobot's make_policy does. Replace the base policy's
    # camera layout and state dimensions because they describe a different dataset.
    features = dataset_to_policy_features(_rename_dict_keys(dataset.meta.features, args.rename_map))
    config.output_features = {key: feature for key, feature in features.items() if feature.type == FeatureType.ACTION}
    config.input_features = {key: feature for key, feature in features.items() if key not in config.output_features}
    if config.action_feature is None or config.robot_state_feature is None or not config.image_features:
        raise ValueError("The mapped dataset must supply action, observation.state, and at least one image for SmolVLA")

    policy = SmolVLAPolicy.from_pretrained(args.pretrained_policy, config=config)
    # Keep FP32 optimizer weights and apply BF16 at the forward pass.
    policy.to(device=device, dtype=torch.float32)
    stats = rename_stats(dataset.meta.stats, args.rename_map)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=args.pretrained_policy,
        dataset_stats=stats,
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            # Raw batches are renamed before conversion to policy transitions.
            "rename_observations_processor": {"rename_map": {}},
            "normalizer_processor": {
                "features": {**config.input_features, **config.output_features},
                "norm_map": config.normalization_mapping,
                "stats": stats,
            },
        },
        postprocessor_overrides={
            "unnormalizer_processor": {
                "features": policy.config.output_features,
                "norm_map": config.normalization_mapping,
                "stats": stats,
            },
        },
    )
    if getattr(args, "cache_jpeg_ram", False):
        dataset = FastRAMVideoDataset(dataset, chunk_size=config.chunk_size)
    return policy, dataset, preprocessor, postprocessor


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)

    from lerobot.utils.random_utils import set_seed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    has_hw_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    use_bf16 = args.bf16 and has_hw_bf16
    use_fp16 = args.bf16 and device.type == "cuda" and not use_bf16
    amp_enabled = use_bf16 or use_fp16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_fp16)
    if use_fp16:
        LOG.info("CUDA BF16 unavailable on %s -> using FP16 autocast + GradScaler", torch.cuda.get_device_name(device))
    steps = min(args.steps, args.dry_run_steps or args.steps)
    warmup_steps = min(args.warmup_steps, steps)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.jsonl"
    if metrics_path.exists():
        raise FileExistsError(f"Training output already exists: {metrics_path}")
    started = perf_counter()

    set_seed(args.seed)
    policy, dataset, preprocessor, postprocessor = load_training_components(args, device)
    policy.train()
    injection = configure_smolvla_arm(
        policy,
        args.arm,
        calibration_path=args.calibration_path,
        lambda_mode=args.lambda_mode,
        lambda_base=args.lambda_base,
        lambda_scale_mode=args.lambda_scale_mode,
        projector_mode=args.projector_mode,
        hard_rank=args.hard_rank,
        energy_threshold=args.energy_threshold,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        vlm_grad_scale=args.vlm_grad_scale,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    if args.arm == "inflora":
        assert args.calibration_path is not None
        spectral_factors, _ = load_calibration(args.calibration_path)
        inflora_iter = iter(loader)

        def _inflora_step() -> None:
            nonlocal inflora_iter
            b = next(inflora_iter, None)
            if b is None:
                inflora_iter = iter(loader)
                b = next(inflora_iter)
            b = preprocessor(_rename_dict_keys(b, args.rename_map))
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                policy(b)

        inflora_stats = initialize_inflora_adapters(
            policy,
            injection["injected_modules"],
            spectral_factors,
            _inflora_step,
            num_batches=min(32, max(1, len(loader))),
            hard_rank=args.hard_rank,
            energy_threshold=args.energy_threshold,
        )
        injection["inflora_stats"] = inflora_stats
        LOG.info("InfLoRA initialized: %s", inflora_stats)

    trainable = [p for p in policy.parameters() if p.requires_grad]
    trainable_count = sum(param.numel() for param in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    def lr_multiplier(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    # Match data ordering and the flow-matching RNG across arms.
    set_seed(args.seed)
    LOG.info(
        "%s on %s: %d frames, %d steps, %s trainable parameters (%d adapters)",
        args.arm, device, len(dataset), steps, f"{trainable_count:,}", len(injection["injected_modules"]),
    )

    peak_vram_gb = 0.0
    with metrics_path.open("x", encoding="utf-8", buffering=1) as metrics_file:
        batches = iter(loader)
        for step in range(1, steps + 1):
            step_started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            batch = next(batches, None)
            if batch is None:
                batches = iter(loader)
                batch = next(batches)
            batch = preprocessor(_rename_dict_keys(batch, args.rename_map))

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                loss, _ = policy(batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(trainable, args.grad_clip, error_if_nonfinite=not use_fp16)
            lr = optimizer.param_groups[0]["lr"]
            scaler.step(optimizer)
            scaler.update()
            if args.arm == "post_adamw":
                project_post_adamw_adapters(policy, injection["injected_modules"])
            scheduler.step()

            loss_value = loss.detach().item()
            raw_gn = float(grad_norm.item())
            grad_norm_value = raw_gn if math.isfinite(raw_gn) else -1.0
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss_value}")
            vram_gb = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
            peak_vram_gb = max(peak_vram_gb, vram_gb)
            metrics = {
                "step": step,
                "loss": loss_value,
                "lr": lr,
                "grad_norm": grad_norm_value,
                "step_time_s": perf_counter() - step_started,
                "vram_gb": vram_gb,
            }
            metrics_file.write(json.dumps(metrics, allow_nan=False) + "\n")
            if step == 1 or step % args.log_freq == 0 or step == steps:
                LOG.info(
                    "step %d/%d loss=%.5f lr=%.3g grad_norm=%.4f time=%.2fs VRAM=%.2f GiB",
                    step, steps, loss_value, lr, grad_norm_value, metrics["step_time_s"], vram_gb,
                )

            if step % args.save_freq == 0 or step == steps:
                name = "final" if step == steps else f"step_{step:06d}"
                path = save_merged_checkpoint(policy, preprocessor, postprocessor, args.output_dir / name)
                LOG.info("Saved %s", path)

    summary = {
        "arm": args.arm,
        "steps": steps,
        "device": str(device),
        "bf16": use_bf16,
        "trainable_params": trainable_count,
        "lambda_scale_mode": args.lambda_scale_mode,
        "energy_threshold": args.energy_threshold,
        "lambda_map": injection.pop("lambda_map", {}),
        "injection": injection,
        "final_metrics": metrics,
        "peak_vram_gb": peak_vram_gb,
        "wall_clock_seconds": perf_counter() - started,
        "merged_policy": str(path.resolve()),
        "arguments": vars(args),
    }
    (args.output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
