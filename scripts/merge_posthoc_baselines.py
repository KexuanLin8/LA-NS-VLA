"""Export post-hoc merges of SmolVLA or native π₀.₅ VLM decoder blocks.

Run the default methods and explicit SVD ranks.

    python scripts/merge_posthoc_baselines.py --ft-policy standard_lora/final/merged_policy \
        --output-dir posthoc --methods linear,slerp,svd --methods svd_topk
"""

from __future__ import annotations

import argparse
import logging
import math
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import Tensor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.calibrate_smolvla import POLICY_LAYER_PREFIX, configure_logging, remap_layer_key, write_json
from scripts.eval_vlm_graft import load_checkpoint, policy_weight_files
from scripts.pi05_common import PI05_BASE, PI05_LAYER_PREFIX, PI05_NUM_LAYERS

NUM_VLM_LAYERS = 16
ARCHITECTURES = {"smolvla": (POLICY_LAYER_PREFIX, NUM_VLM_LAYERS), "pi05": (PI05_LAYER_PREFIX, PI05_NUM_LAYERS)}
METHODS = ("linear", "slerp", "svd", "svd_soft", "svd_topk")
PROCESSOR_CONFIGS = ("policy_preprocessor.json", "policy_postprocessor.json")
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Variant:
    method: str
    value: float | int

    @property
    def parameter(self) -> str:
        return {"svd": "energy_ratio", "svd_topk": "rank"}.get(self.method, "alpha")

    @property
    def name(self) -> str:
        if self.method == "svd_topk":
            return f"svd_topk_r{self.value}"
        whole, _, fraction = format(Decimal(str(self.value)), "f").partition(".")
        prefix = "svd_e" if self.method == "svd" else f"{self.method}_a"
        return f"{prefix}{whole}.{fraction.ljust(2, '0')}"


def linear_merge(base: Tensor, tuned: Tensor, alpha: float) -> Tensor:
    if alpha == 0:
        return base
    if alpha == 1:
        return tuned
    return torch.lerp(base, tuned, alpha)


def slerp_merge(base: Tensor, tuned: Tensor, alpha: float) -> Tensor:
    """Interpolate across the angle between flattened weight tensors."""
    if alpha in (0, 1):
        return linear_merge(base, tuned, alpha)
    norm = torch.linalg.vector_norm(base) * torch.linalg.vector_norm(tuned)
    if norm.item() == 0:
        return linear_merge(base, tuned, alpha)
    cosine = (torch.dot(base.reshape(-1), tuned.reshape(-1)) / norm).clamp(-1, 1).item()
    if abs(cosine) >= 1 - 1e-6:
        return linear_merge(base, tuned, alpha)
    angle = math.acos(cosine)
    return (
        math.sin((1 - alpha) * angle) * base + math.sin(alpha * angle) * tuned
    ) / math.sin(angle)


def svd_merge(
    base: Tensor, decomposition: tuple[Tensor, Tensor, Tensor], variant: Variant,
) -> Tensor:
    """Add the truncated or soft-thresholded task vector to the base weight."""
    u, singular_values, vh = decomposition
    if variant.method == "svd_soft":
        # Alpha is the shrinkage threshold as a fraction of the largest singular value.
        weights = (singular_values - variant.value * singular_values[0]).clamp_min(0)
        return base + (u * weights) @ vh
    if variant.method == "svd_topk":
        rank = min(int(variant.value), singular_values.numel())
    else:
        energy = singular_values.square().cumsum(dim=0)
        rank = torch.searchsorted(energy, energy[-1] * variant.value).item() + 1
    return base + (u[:, :rank] * singular_values[:rank]) @ vh[:rank]


def decoder_key_map(keys: Sequence[str], arch: str) -> dict[str, str]:
    """Map canonical decoder keys to original checkpoint keys."""
    prefix, num_layers = ARCHITECTURES[arch]
    selected = {}
    for key in keys:
        canonical = f"model.{key}" if arch == "pi05" and not key.startswith("model.") else key
        if remap_layer_key(canonical, prefix, "", num_layers) is not None:
            if canonical in selected:
                raise ValueError(f"Duplicate decoder tensor {canonical!r}")
            selected[canonical] = key
    return selected


def decoder_keys(state: Mapping[str, Tensor]) -> set[str]:
    return set(decoder_key_map(list(state), "smolvla"))


@torch.no_grad()
def merge_policy_states(
    base_state: Mapping[str, Tensor],
    ft_state: Mapping[str, Tensor],
    variants: Sequence[Variant],
    device: torch.device | str = "cpu",
    *,
    arch: str = "smolvla",
) -> tuple[dict[str, dict[str, Tensor]], dict[str, float]]:
    """Reuse fine-tuned tensors outside the decoder and decompose each task vector once."""
    prefix, num_layers = ARCHITECTURES[arch]
    base_keys = decoder_key_map(list(base_state), arch)
    tuned_keys = decoder_key_map(list(ft_state), arch)
    if base_keys.keys() != tuned_keys.keys():
        raise ValueError("Pristine and fine-tuned policies have different decoder tensor names")
    layer_indices = {int(key[len(prefix) + 1:].split(".", 1)[0]) for key in base_keys}
    if layer_indices != set(range(num_layers)):
        raise ValueError(f"Expected {num_layers} VLM decoder blocks under {prefix}")

    merged = {variant.name: dict(ft_state) for variant in variants}
    squared_deltas = dict.fromkeys(merged, 0.0)
    has_svd = any(variant.method.startswith("svd") for variant in variants)
    for canonical in sorted(base_keys):
        key = tuned_keys[canonical]
        base_weight, tuned_weight = base_state[base_keys[canonical]], ft_state[key]
        if base_weight.shape != tuned_weight.shape:
            raise ValueError(f"Shape mismatch for {key}: {base_weight.shape} vs {tuned_weight.shape}")
        if torch.equal(base_weight, tuned_weight):
            continue
        base = base_weight.to(device=device, dtype=torch.float64)
        tuned = tuned_weight.to(device=device, dtype=torch.float64)
        decomposition = None
        if has_svd and tuned.ndim == 2 and tuned_weight.is_floating_point() and tuned.numel():
            # cuSOLVER's QR driver performs an exact (non-randomized) SVD.
            decomposition = torch.linalg.svd(
                tuned - base, full_matrices=False, driver="gesvd" if tuned.is_cuda else None,
            )
        for variant in variants:
            weight = tuned
            if tuned_weight.is_floating_point():
                if variant.method == "linear":
                    weight = linear_merge(base, tuned, float(variant.value))
                elif variant.method == "slerp":
                    weight = slerp_merge(base, tuned, float(variant.value))
                elif decomposition is not None:
                    weight = svd_merge(base, decomposition, variant)
            exported = weight.to(dtype=tuned_weight.dtype)
            if weight is not tuned:
                merged[variant.name][key] = exported.to(device=tuned_weight.device)
            actual_delta = exported.to(dtype=torch.float64) - base
            squared_deltas[variant.name] += actual_delta.square().sum().item()
    return merged, {name: math.sqrt(total) for name, total in squared_deltas.items()}


def resolve_policy(source: str, *, revision: str | None, local_files_only: bool, weights_only: bool) -> Path:
    path = Path(source)
    if path.is_dir():
        return path.resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=source, revision=revision, local_files_only=local_files_only,
        allow_patterns=["model*.safetensors", "model.safetensors.index.json"] if weights_only else None,
    ))


def load_base_decoder(path: Path, *, arch: str = "smolvla") -> dict[str, Tensor]:
    from safetensors import safe_open

    state = {}
    for file in policy_weight_files(path):
        with safe_open(file, framework="pt", device="cpu") as weights:
            for canonical, key in decoder_key_map(weights.keys(), arch).items():
                if canonical in state:
                    raise ValueError(f"Duplicate decoder tensor {key!r} in {file}")
                state[canonical] = weights.get_tensor(key)
    return state


def export_variants(
    base_policy: Path,
    ft_policy: Path,
    output_dir: Path,
    variants: Sequence[Variant],
    device: torch.device | str = "cpu",
    *,
    arch: str = "smolvla",
) -> Path:
    from safetensors.torch import save_file

    output_dir = output_dir.resolve()
    ft_policy = ft_policy.resolve()
    manifest_path = output_dir / "merge_manifest.json"
    for path in [manifest_path, *(output_dir / variant.name for variant in variants)]:
        if path.exists():
            raise FileExistsError(f"Merge output already exists: {path}")
    for filename in ("config.json", *PROCESSOR_CONFIGS):
        if not (ft_policy / filename).is_file():
            raise FileNotFoundError(f"Missing fine-tuned policy file: {ft_policy / filename}")

    excluded = {
        ft_policy / "config.json", ft_policy / "model.safetensors.index.json",
        *policy_weight_files(ft_policy), ft_policy / "model.safetensors",
    }
    nested_output = output_dir != ft_policy and output_dir.is_relative_to(ft_policy)
    sidecars = [
        path.relative_to(ft_policy) for path in ft_policy.rglob("*")
        if path.is_file() and path not in excluded
        and not (nested_output and path.is_relative_to(output_dir))
    ]
    LOG.info("Loading decoder from %s and fine-tuned policy from %s", base_policy, ft_policy)
    base_state = load_base_decoder(base_policy, arch=arch)
    ft_state, config = load_checkpoint(str(ft_policy), local_files_only=True, revision=None)
    if arch == "smolvla":
        config["load_vlm_weights"] = False
    # Materialize one π₀.₅ variant at a time to bound host memory.
    groups = ([variant] for variant in variants) if arch == "pi05" else [variants]
    records = []
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".posthoc-", dir=output_dir) as staging:
        for group in groups:
            merged, norms = merge_policy_states(base_state, ft_state, group, device, arch=arch)
            for variant in group:
                destination = Path(staging) / variant.name
                destination.mkdir()
                save_file(merged.pop(variant.name), destination / "model.safetensors", metadata={"format": "pt"})
                for relative in sidecars:
                    target = destination / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ft_policy / relative, target)
                write_json(destination / "config.json", config)
                records.append({
                    "name": variant.name,
                    "method": variant.method,
                    variant.parameter: variant.value,
                    "path": str(output_dir / variant.name),
                    "vlm_weight_delta_l2": norms[variant.name],
                })
        write_json(Path(staging) / manifest_path.name, {
            "base_policy": str(base_policy.resolve()),
            "ft_policy": str(ft_policy),
            "num_vlm_layers": ARCHITECTURES[arch][1],
            **({"arch": arch} if arch == "pi05" else {}),
            "variants": records,
        })
        for variant in variants:
            (Path(staging) / variant.name).rename(output_dir / variant.name)
        (Path(staging) / manifest_path.name).rename(manifest_path)
    return manifest_path


def parse_args() -> tuple[argparse.Namespace, list[Variant]]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", choices=("smolvla", "pi05"), default="smolvla")
    parser.add_argument("--base-policy", help="Pristine policy path or Hub ID (defaults by architecture)")
    parser.add_argument("--ft-policy", required=True, help="Fine-tuned policy path or Hub ID")
    parser.add_argument("--base-revision", help="Optional Hub revision for the pristine policy")
    parser.add_argument("--ft-revision", help="Optional Hub revision for the fine-tuned policy")
    parser.add_argument("--local-files-only", action="store_true", help="Use local or cached policy files")
    parser.add_argument("--output-dir", required=True, type=Path, help="Parent directory for variants and manifest")
    parser.add_argument("--device", default="auto", help="Merge device, or auto for CUDA when available")
    parser.add_argument(
        "--methods", action="append", help=f"Comma-separated or repeatable ({', '.join(METHODS)}). Defaults to linear,slerp,svd.",
    )
    parser.add_argument("--alphas", default="0.25,0.5,0.75", help="Linear and SLERP fractions or soft SVD thresholds")
    parser.add_argument("--svd-ratios", default="0.25,0.5,0.75", help="Cumulative squared singular-value fractions")
    parser.add_argument("--svd-ranks", default="2,4,8,12", help="Explicit ranks for svd_topk")
    args = parser.parse_args()
    if args.base_policy is None:
        args.base_policy = PI05_BASE if args.arch == "pi05" else "lerobot/smolvla_base"
    methods = list(dict.fromkeys(
        method.strip() for value in args.methods or ["linear,slerp,svd"] for method in value.split(",")
    ))
    if invalid := set(methods) - set(METHODS):
        parser.error(f"Unknown --methods value(s): {sorted(invalid)}")
    try:
        alphas = [float(value) for value in args.alphas.split(",")]
        ratios = [float(value) for value in args.svd_ratios.split(",")]
        ranks = [int(value) for value in args.svd_ranks.split(",")]
    except ValueError as error:
        parser.error(str(error))
    if any(not 0 <= alpha <= 1 for alpha in alphas):
        parser.error("--alphas must be in [0, 1]")
    if any(not 0 < ratio <= 1 for ratio in ratios):
        parser.error("--svd-ratios must be in (0, 1]")
    if any(rank < 1 for rank in ranks):
        parser.error("--svd-ranks must be positive")

    values = {"svd": ratios, "svd_topk": ranks}
    variants = list(dict.fromkeys(
        Variant(method, value) for method in methods for value in values.get(method, alphas)
    ))
    return args, variants


def main() -> None:
    args, variants = parse_args()
    configure_logging()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    base = resolve_policy(
        args.base_policy, revision=args.base_revision, local_files_only=args.local_files_only, weights_only=True,
    )
    tuned = resolve_policy(
        args.ft_policy, revision=args.ft_revision, local_files_only=args.local_files_only, weights_only=False,
    )
    manifest = export_variants(base, tuned, args.output_dir, variants, device, arch=args.arch)
    LOG.info("Saved %d policies and %s", len(variants), manifest)


if __name__ == "__main__":
    main()
