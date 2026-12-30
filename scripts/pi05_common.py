"""Shared native LeRobot π₀.₅ paths, loading, and PaliGemma input preparation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from scripts.calibrate_smolvla import Sample

PI05_BASE = "lerobot/pi05_base"
PALIGEMMA_PROCESSOR = "mlx-community/paligemma-3b-mix-224-8bit"
PI05_VLM_PREFIX = "model.paligemma_with_expert.paligemma"
PI05_LAYER_PREFIX = f"{PI05_VLM_PREFIX}.model.language_model.layers"
PI05_NUM_LAYERS = 18
_PI05_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


def pi05_config(source: str, *, dtype: str | torch.dtype, local_files_only: bool = False):
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    config = PI05Config.from_pretrained(source, local_files_only=local_files_only)
    # Load from safetensors on the host, then move only the modules needed by the job.
    config.device = "cpu"
    if isinstance(getattr(config, "dtype", None), torch.dtype):
        config.dtype = dtype if isinstance(dtype, torch.dtype) else _PI05_DTYPES[dtype]
    else:
        config.dtype = str(dtype).removeprefix("torch.")
    config.compile_model = False
    return config


def load_pi05_policy(source: str, config: Any, *, local_files_only: bool = False) -> nn.Module:
    from huggingface_hub import hf_hub_download
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from safetensors import safe_open

    path = Path(source)
    weights = path / "model.safetensors" if path.is_dir() else Path(
        hf_hub_download(source, "model.safetensors", local_files_only=local_files_only)
    )
    if not weights.is_file():
        raise FileNotFoundError(weights)
    policy = PI05Policy.from_pretrained(weights.parent, config=config)
    # Some LeRobot releases catch load failures and return an initialized model.
    # Verify the two ends of the decoder and the generative head against the checkpoint.
    check_keys = [
        f"{PI05_LAYER_PREFIX}.{index}.self_attn.q_proj.weight" for index in (0, PI05_NUM_LAYERS - 1)
    ] + [f"{PI05_VLM_PREFIX}.lm_head.weight"]
    with safe_open(weights, framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        for name in check_keys:
            key = name if name in keys else name.removeprefix("model.")
            if key not in keys:
                raise ValueError(f"{source} is missing the native π₀.₅ tensor {name}")
            parameter = policy.get_parameter(name).detach()[0, :16].cpu()
            expected = checkpoint.get_slice(key)[0, :16].to(parameter.dtype)
            if not torch.equal(parameter, expected):
                raise RuntimeError(f"LeRobot failed to load {name} from {source}")
    return policy


def load_pi05_vlm(
    source: str, device: torch.device, *, dtype: str, local_files_only: bool = False,
) -> nn.Module:
    config = pi05_config(source, dtype=dtype, local_files_only=local_files_only)
    config.gradient_checkpointing = False
    policy = load_pi05_policy(source, config, local_files_only=local_files_only)
    vlm = policy.get_submodule(PI05_VLM_PREFIX)
    del policy
    return vlm.eval().to(device)


def load_paligemma_processor(name: str, *, local_files_only: bool = False):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(name, local_files_only=local_files_only)


def encode_pi05_batch(
    processor: Any, vlm: nn.Module, samples: list[Sample], device: torch.device,
) -> dict[str, Tensor]:
    # PaliGemma requires a trailing newline '\n' to separate the prefix prompt from answer generation.
    prompts = [
        processor.image_token * len(sample.images)
        + (sample.question if sample.question.endswith("\n") else sample.question + "\n")
        for sample in samples
    ]
    batch = processor(
        images=[sample.images for sample in samples],
        text=prompts,
        padding=True, return_attention_mask=True, return_tensors="pt",
    )
    inputs = {key: batch[key].to(device) for key in ("input_ids", "attention_mask", "pixel_values")}
    if "token_type_ids" in batch:
        inputs["token_type_ids"] = batch["token_type_ids"].to(device)

    image_id = vlm.config.image_token_index
    if image_id != processor.image_token_id:
        inputs["input_ids"].masked_fill_(inputs["input_ids"] == processor.image_token_id, image_id)
    vision_dtype = next(vlm.model.vision_tower.parameters()).dtype
    inputs["pixel_values"] = inputs["pixel_values"].to(dtype=vision_dtype)
    return inputs
