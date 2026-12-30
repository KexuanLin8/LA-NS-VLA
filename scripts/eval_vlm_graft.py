r"""Measure SmolVLM2 retention after grafting the lower decoder blocks from SmolVLA.

Use --checkpoint with a saved policy directory, Hub policy ID, or .pt state dict.
The graft requires the complete requested blocks. For unmerged NS-LoRA, provide
--lora-alpha or save lora_alpha alongside state_dict or in its metadata.

JSONL input uses one record per line with image (or images), question, and answer.
Image paths are relative to the JSONL file. HF input also supports Cauldron rows
and image/question/multiple_choice_answer rows.

    python scripts/eval_vlm_graft.py --identity-smoke --local-files-only \
        --output-json /tmp/smolvlm_identity.json
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import sys
from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ns_vla.diagnostics import linear_cka
from ns_vla.ns_lora import NSLoRALinear, merge_ns_lora
from scripts.calibrate_smolvla import (
    CAULDRON,
    POLICY_LAYER_PREFIX,
    STANDALONE_LAYER_PREFIXES,
    Sample,
    add_model_arguments,
    batches,
    configure_logging,
    encode_batch,
    find_decoder_layers,
    hf_samples,
    load_vlm,
    move_batch,
    positive_int,
    remap_layer_key,
    sample_from_row,
    synthetic_samples,
    write_json,
)

EVAL_DATASET = "lmms-lab-encoder/VQAv2"
EVAL_DATASET_REVISION = "32665d35052eb4a6d4414851c3c829a72754915a"
MAX_CKA_TOKENS = 4096
VSR_CALIBRATION_SAMPLES = 512
VSR_LABELS = ("Yes.", "No.")
LOG = logging.getLogger(__name__)


def select_decoder_state(
    state: Mapping[str, Tensor], standalone_prefix: str, policy_prefix: str, num_layers: int,
) -> dict[str, Tensor]:
    """Extract relative indexed keys from exactly one recognized decoder namespace."""
    prefix_groups: dict[str, dict[str, Tensor]] = {}
    prefixes = (
        policy_prefix.rstrip("."), standalone_prefix, *STANDALONE_LAYER_PREFIXES,
        "text_model.layers", "language_model.layers", "layers", "",
    )
    for prefix in dict.fromkeys(prefixes):
        selected = {}
        for key, value in state.items():
            relative = remap_layer_key(key.removeprefix("module."), prefix, "", num_layers)
            if relative is not None:
                if relative in selected:
                    raise ValueError(f"Duplicate checkpoint tensor for {relative!r}")
                selected[relative] = value
        if selected:
            prefix_groups[prefix] = selected
    if len(prefix_groups) != 1:
        raise ValueError(f"Expected one decoder namespace in checkpoint, found {list(prefix_groups)}")
    return next(iter(prefix_groups.values()))


def policy_weight_files(path: Path) -> list[Path]:
    """Resolve the model weight files, excluding processor state."""
    index = path / "model.safetensors.index.json"
    if not index.is_file():
        return [path / "model.safetensors"]
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    if not shards or any(Path(name).name != name for name in shards):
        raise ValueError(f"Invalid weight map in {index}")
    return [path / name for name in sorted(shards)]


def load_checkpoint(
    checkpoint: str, *, local_files_only: bool, revision: str | None,
) -> tuple[Mapping[str, Tensor], dict[str, Any]]:
    """Read serialized weights without constructing a SmolVLA action expert."""
    path = Path(checkpoint)
    if path.suffix == ".pt":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, Mapping):
            raise ValueError(".pt checkpoint must contain a state dict")
        key = next((key for key in ("state_dict", "model_state_dict", "model") if key in payload), None)
        if key is not None:
            state = payload[key]
            metadata = dict(payload.get("metadata") or {})
            if "lora_alpha" in payload:
                metadata["lora_alpha"] = payload["lora_alpha"]
        else:
            state, metadata = payload, {}
        if not isinstance(state, Mapping) or not all(
            isinstance(key, str) and isinstance(value, Tensor) for key, value in state.items()
        ):
            raise ValueError(".pt state dict must map tensor names to tensors")
        return state, metadata

    if not path.is_dir():
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(
            repo_id=checkpoint, revision=revision, local_files_only=local_files_only,
            allow_patterns=["config.json", "model.safetensors", "model.safetensors.index.json", "model-*.safetensors"],
        ))
    from safetensors.torch import load_file

    state = {}
    for file in policy_weight_files(path):
        shard = load_file(file, device="cpu")
        if state.keys() & shard.keys():
            raise ValueError(f"Duplicate tensors in policy weight shard {file}")
        state.update(shard)
    config = path / "config.json"
    metadata = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
    return state, metadata


def merge_candidate_adapters(
    decoder: nn.ModuleList, state: dict[str, Tensor], lora_alpha: float | None,
) -> tuple[dict[str, Tensor], int]:
    """Recreate serialized NSLoRALinear modules with their original scaling and merge them."""
    adapter_suffixes = {".lora_A", ".lora_B", ".V_k", ".base_layer.weight", ".base_layer.bias"}
    adapter_paths = {
        key.removesuffix(suffix)
        for key in state
        for suffix in adapter_suffixes
        if key.endswith(suffix)
    }
    if not adapter_paths:
        return state, 0
    if lora_alpha is None:
        raise ValueError("Unmerged NS-LoRA needs --lora-alpha or checkpoint lora_alpha metadata")
    if not math.isfinite(lora_alpha):
        raise ValueError("lora_alpha must be finite")

    wrapped = copy.deepcopy(decoder)
    for path in sorted(adapter_paths):
        module = wrapped.get_submodule(path)
        a, b, weight = (state.get(f"{path}.{key}") for key in ("lora_A", "lora_B", "base_layer.weight"))
        if not isinstance(module, nn.Linear) or a is None or b is None or weight is None:
            raise ValueError(f"Incomplete or invalid NS-LoRA state at {path!r}")
        wrapped.set_submodule(path, NSLoRALinear(
            module, r=a.shape[0] if a.ndim == 2 else 0, alpha=lora_alpha, V_k=state.get(f"{path}.V_k"),
        ))
    wrapped.load_state_dict(state, strict=True, assign=True)
    merged = merge_ns_lora(wrapped)
    return wrapped.state_dict(), merged


@torch.no_grad()
def graft_decoder_weights(
    decoder: nn.ModuleList, weights: Mapping[str, Tensor], num_layers: int,
) -> dict[str, int | float]:
    """Validate and copy complete lower blocks, returning the Frobenius norm of the applied update."""
    if not 1 <= num_layers <= len(decoder):
        raise ValueError(f"Requested {num_layers} layers for a decoder with {len(decoder)}")
    targets = decoder[:num_layers].state_dict()
    missing, extra = targets.keys() - weights.keys(), weights.keys() - targets.keys()
    if missing or extra:
        raise ValueError(
            f"Decoder keys differ (missing {len(missing)}: {sorted(missing)[:6]}, "
            f"unexpected {len(extra)}: {sorted(extra)[:6]})"
        )
    for key, target in targets.items():
        if weights[key].shape != target.shape:
            raise ValueError(
                f"Shape mismatch for {key}: expected {tuple(target.shape)}, got {tuple(weights[key].shape)}"
            )

    squared_delta = 0.0
    for key, target in targets.items():
        source = weights[key].to(device=target.device, dtype=target.dtype)
        if torch.equal(source, target):
            continue
        delta = source.to(torch.float64) - target.to(torch.float64)
        squared_delta += delta.square().sum().item()
        target.copy_(source)
    return {"tensors_grafted": len(targets), "weight_delta_l2": math.sqrt(squared_delta)}


def jsonl_samples(path: Path) -> Generator[Sample, None, None]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("Each line must be a JSON object")
                    yield sample_from_row(row, path.parent)
                except (OSError, ValueError) as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error


@dataclass
class BatchScores:
    nll: float
    pooled: Tensor
    prompt_tokens: Tensor | None
    answer_logits: Tensor


def measure_batch(
    model: nn.Module,
    decoder: nn.ModuleList,
    inputs: dict[str, Tensor],
    answer_mask: Tensor,
    *,
    max_prompt_tokens: int = 0,
) -> BatchScores:
    """Score teacher-forced answers and capture aligned prompt representations."""
    prompt_mask = inputs["attention_mask"].bool() & ~answer_mask
    prompt_lengths = prompt_mask.sum(dim=1, keepdim=True)
    if max_prompt_tokens:
        token_rows, token_positions = prompt_mask.nonzero()[:max_prompt_tokens].unbind(dim=1)
    target_rows, target_positions = answer_mask[:, 1:].nonzero(as_tuple=True)
    logit_positions, logit_indices = target_positions.unique(sorted=True, return_inverse=True)
    pooled: dict[int, Tensor] = {}
    tokens: dict[int, Tensor] = {}

    def capture(index: int):
        def hook(_module: nn.Module, _args: tuple[Any, ...], output: Tensor | tuple[Tensor, ...]) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            pooled[index] = hidden.masked_fill(~prompt_mask.unsqueeze(-1), 0).sum(
                dim=1, dtype=torch.float32,
            ) / prompt_lengths
            if max_prompt_tokens:
                tokens[index] = hidden[token_rows, token_positions].cpu()
        return hook

    with ExitStack() as hooks:
        for index, layer in enumerate(decoder):
            handle = layer.register_forward_hook(capture(index))
            hooks.callback(handle.remove)
        outputs = model(**inputs, use_cache=False, logits_to_keep=logit_positions, return_dict=True)
    logits = outputs.logits[target_rows, logit_indices].float()
    targets = inputs["input_ids"][target_rows, target_positions + 1]
    loss = F.cross_entropy(logits, targets, reduction="none").sum(dtype=torch.float64).item()
    return BatchScores(
        loss,
        torch.stack([pooled[index] for index in range(len(decoder))]).cpu(),
        torch.stack([tokens[index] for index in range(len(decoder))]) if tokens else None,
        logits,
    )


def score_batch(
    model: nn.Module, decoder: nn.ModuleList, inputs: dict[str, Tensor], answer_mask: Tensor,
) -> tuple[float, Tensor]:
    """Return the answer NLL sum and one mean-pooled prompt vector per block and example."""
    scores = measure_batch(model, decoder, inputs, answer_mask)
    return scores.nll, scores.pooled


def token_level_cka(pristine: Sequence[Tensor], grafted: Sequence[Tensor]) -> list[dict[str, int | float]]:
    """Compute float64 linear CKA over aligned batches of (layers, tokens, features)."""
    scores = []
    for index in range(pristine[0].shape[0]):
        x = torch.cat([chunk[index] for chunk in pristine])
        y = torch.cat([chunk[index] for chunk in grafted])
        similarity = 1.0 if x.shape[0] and torch.equal(x, y) else linear_cka(x, y)
        scores.append({"layer": index, "linear_cka": similarity})
    return scores


def vsr_answer_tokens(tokenizer: Any) -> tuple[list[int], list[int]]:
    """Find the first tokens of the exact VSR labels in the SmolVLM assistant context."""
    prefix = "Assistant:"
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    candidates = []
    for label in VSR_LABELS:
        ids = tokenizer.encode(f"{prefix} {label}", add_special_tokens=False)
        first_answer = ids[len(prefix_ids):len(prefix_ids) + 1]
        if (
            ids[:len(prefix_ids)] != prefix_ids or not first_answer
            or tokenizer.decode(first_answer).strip().rstrip(".") != label.rstrip(".")
        ):
            raise ValueError(f"Cannot score VSR label {label!r} as a single next-token decision")
        candidates.extend(first_answer)
    return prefix_ids, candidates


@torch.no_grad()
def evaluate_vsr(
    models: Mapping[str, nn.Module], processor: Any, device: torch.device, dtype: torch.dtype,
    *, count: int, offset: int, batch_size: int,
) -> dict[str, float | int]:
    """Measure zero-shot VSR accuracy from the first generated token."""
    prefix_ids, candidates = vsr_answer_tokens(processor.tokenizer)
    correct = dict.fromkeys(models, 0)
    observed = 0
    with closing(hf_samples(CAULDRON, "vsr", "train", None, offset=offset)) as samples:
        for batch_samples in batches(samples, count, batch_size):
            try:
                labels = [VSR_LABELS.index(sample.answer) for sample in batch_samples]
            except ValueError as error:
                raise ValueError(f"Expected a VSR answer in {VSR_LABELS} at or after row {offset + observed}") from error
            batch, _ = encode_batch(processor, batch_samples)
            inputs = move_batch(batch, device, dtype)
            positions = torch.arange(inputs["attention_mask"].shape[1], device=device)
            last = (positions * inputs["attention_mask"]).amax(dim=1)
            rows = torch.arange(len(batch_samples), device=device)
            tail = last[:, None] + torch.arange(1 - len(prefix_ids), 1, device=device)
            if not torch.equal(inputs["input_ids"][rows[:, None], tail], tail.new_tensor(prefix_ids).expand_as(tail)):
                raise ValueError("VSR generation prompts must end with the SmolVLM assistant prefix")
            logit_positions, indices = last.unique(sorted=True, return_inverse=True)
            targets = torch.tensor(labels, device=device)
            for name, model in models.items():
                output = model(**inputs, use_cache=False, logits_to_keep=logit_positions, return_dict=True)
                # Both log-probabilities subtract the same log-normalizer.
                logits = output.logits[rows, indices][:, candidates]
                correct[name] += (logits.argmax(dim=-1) == targets).sum().item()
            observed += len(batch_samples)
            LOG.info("Scored %d/%d held-out VSR examples", observed, count)
    if observed != count:
        raise ValueError(f"Requested {count} VSR samples at offset {offset}, found {observed}")
    accuracies = {name: (100 * hits) / observed for name, hits in correct.items()}
    return {**accuracies, "delta": accuracies["grafted"] - accuracies["pristine"], "num_samples": observed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    candidate = parser.add_mutually_exclusive_group(required=True)
    candidate.add_argument(
        "--checkpoint",
        help="SmolVLA policy directory, .pt state dict, or Hub policy ID such as lerobot/smolvla_base.",
    )
    candidate.add_argument("--identity-smoke", action="store_true", help="Graft pristine weights into the copy.")
    parser.add_argument("--checkpoint-revision", help="Optional Hub revision for the candidate policy.")
    parser.add_argument("--key-prefix", default=POLICY_LAYER_PREFIX, help="Decoder prefix in the policy checkpoint.")
    parser.add_argument("--lora-alpha", type=float, help="Original NS-LoRA alpha for an unmerged checkpoint.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--synthetic-smoke", action="store_true", help="Use seeded RGB images with spatial QA.")
    source.add_argument("--dataset", help=f"HF dataset ID. Defaults to {EVAL_DATASET}.")
    source.add_argument("--eval-jsonl", type=Path, help="Local evaluation set.")
    parser.add_argument("--dataset-config")
    parser.add_argument("--dataset-revision", help="Optional dataset Hub revision for reproducibility.")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--num-samples", type=positive_int, help="Defaults to 64, or 4 for smoke.")
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--eval-vsr-samples", type=int, default=0, help="Held-out Cauldron VSR examples to score")
    parser.add_argument("--vsr-offset", type=int, default=VSR_CALIBRATION_SAMPLES, help="First row of the VSR train split")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    if args.num_samples == 1:
        parser.error("--num-samples must be at least 2 for centered CKA")
    if args.eval_vsr_samples < 0:
        parser.error("--eval-vsr-samples must be nonnegative")
    if args.eval_vsr_samples and args.vsr_offset < VSR_CALIBRATION_SAMPLES:
        parser.error(f"--vsr-offset must be at least {VSR_CALIBRATION_SAMPLES} to exclude calibration rows")
    if args.eval_jsonl and args.output_json.resolve() == args.eval_jsonl.resolve():
        parser.error("--eval-jsonl and --output-json must be different files")
    if args.checkpoint and args.output_json.resolve() == Path(args.checkpoint).resolve():
        parser.error("--checkpoint and --output-json must be different paths")
    configure_logging()
    started = perf_counter()

    synthetic = args.synthetic_smoke or (args.identity_smoke and not (args.eval_jsonl or args.dataset))
    count = args.num_samples or (4 if synthetic else 64)
    dataset = args.dataset or EVAL_DATASET
    dataset_revision = args.dataset_revision or (EVAL_DATASET_REVISION if dataset == EVAL_DATASET else None)
    config = args.dataset_config or ("vsr" if dataset == CAULDRON else None)
    if synthetic:
        samples = synthetic_samples(count)
        data_source = {"type": "synthetic", "seed": 42}
    elif args.eval_jsonl:
        samples = jsonl_samples(args.eval_jsonl)
        data_source = {"type": "jsonl", "path": str(args.eval_jsonl)}
    else:
        samples = hf_samples(dataset, config, args.split, dataset_revision)
        data_source = {
            "type": "hf", "dataset": dataset, "config": config, "split": args.split,
            "revision": dataset_revision,
        }

    reference, processor, device, dtype = load_vlm(args)
    standalone_prefix, reference_layers = find_decoder_layers(reference, args.num_vlm_layers)
    grafted = copy.deepcopy(reference)
    _, grafted_layers = find_decoder_layers(grafted, args.num_vlm_layers)
    reference_layers = reference_layers[:args.num_vlm_layers]
    alpha = args.lora_alpha
    merged = 0
    if args.identity_smoke:
        weights = reference_layers.state_dict()
    else:
        state, metadata = load_checkpoint(
            args.checkpoint, local_files_only=args.local_files_only, revision=args.checkpoint_revision,
        )
        weights = select_decoder_state(state, standalone_prefix, args.key_prefix, args.num_vlm_layers)
        del state
        if alpha is None and metadata.get("lora_alpha") is not None:
            alpha = float(metadata["lora_alpha"])
        weights, merged = merge_candidate_adapters(reference_layers, weights, alpha)
    graft_stats = graft_decoder_weights(grafted_layers, weights, args.num_vlm_layers)
    del weights
    grafted_layers = grafted_layers[:args.num_vlm_layers]
    LOG.info(
        "Grafted %d tensors (L2 delta %.8g), merged %d adapters",
        graft_stats["tensors_grafted"], graft_stats["weight_delta_l2"], merged,
    )

    reference.to(device)
    grafted.to(device)
    totals = {"pristine": 0.0, "grafted": 0.0}
    representations: dict[str, list[Tensor]] = {"pristine": [], "grafted": []}
    token_chunks: dict[str, list[Tensor]] = {"pristine": [], "grafted": []}
    remaining_tokens = MAX_CKA_TOKENS
    cosine_sum = 0.0
    answer_tokens, observed = 0, 0
    with closing(samples), torch.no_grad():
        for batch_samples in batches(samples, count, args.batch_size):
            batch, answer_mask = encode_batch(processor, batch_samples, teacher_forced=True, smoke=synthetic)
            assert answer_mask is not None
            inputs = move_batch(batch, device, dtype)
            answer_tokens += answer_mask.sum().item()
            answer_mask = answer_mask.to(device)
            scored = {}
            for name, model, layers in (
                ("pristine", reference, reference_layers), ("grafted", grafted, grafted_layers),
            ):
                scores = measure_batch(model, layers, inputs, answer_mask, max_prompt_tokens=remaining_tokens)
                scored[name] = scores
                totals[name] += scores.nll
                representations[name].append(scores.pooled)
                if scores.prompt_tokens is not None:
                    token_chunks[name].append(scores.prompt_tokens)
            if scores.prompt_tokens is not None:
                remaining_tokens -= scores.prompt_tokens.shape[1]
            cosine_sum += F.cosine_similarity(
                scored["pristine"].answer_logits.to(torch.float64),
                scored["grafted"].answer_logits.to(torch.float64),
                dim=-1,
            ).sum().item()
            observed += len(batch_samples)
            LOG.info("Scored %d/%d examples", observed, count)
    if observed < 2 or not answer_tokens:
        raise ValueError("Evaluation needs at least two examples with answer tokens")

    metrics = {
        name: {"nll": value / answer_tokens, "perplexity": math.exp(value / answer_tokens)}
        for name, value in totals.items()
    }
    delta_nll = metrics["grafted"]["nll"] - metrics["pristine"]["nll"]
    delta_ppl = metrics["grafted"]["perplexity"] - metrics["pristine"]["perplexity"]
    pristine = torch.cat(representations["pristine"], dim=1)
    updated = torch.cat(representations["grafted"], dim=1)
    cka = [
        {"layer": index, "linear_cka": linear_cka(pristine[index], updated[index])}
        for index in range(args.num_vlm_layers)
    ]
    result = {
        "vlm_model_id": args.vlm_model_id,
        "vlm_revision": getattr(reference.config, "_commit_hash", None) or args.vlm_revision,
        "checkpoint": args.checkpoint,
        "checkpoint_revision": args.checkpoint_revision,
        "identity_smoke": args.identity_smoke,
        "dtype": args.dtype,
        "num_vlm_layers": args.num_vlm_layers,
        "graft": {**graft_stats, "merged_adapters": merged, "lora_alpha": alpha if merged else None},
        "eval_data": data_source,
        "num_samples": observed,
        "num_answer_tokens": answer_tokens,
        **metrics,
        "delta_nll": delta_nll,
        "delta_perplexity": delta_ppl,
        "cka_representation": "post-block hidden states mean-pooled over non-padding prompt tokens",
        "layer_cka": cka,
        "layer_token_cka": token_level_cka(token_chunks["pristine"], token_chunks["grafted"]),
        "num_cka_prompt_tokens": MAX_CKA_TOKENS - remaining_tokens,
        "answer_logit_cosine": max(-1.0, min(1.0, cosine_sum / answer_tokens)),
    }
    if args.eval_vsr_samples:
        result["vsr_accuracy"] = evaluate_vsr(
            {"pristine": reference, "grafted": grafted}, processor, device, dtype,
            count=args.eval_vsr_samples, offset=args.vsr_offset, batch_size=args.batch_size,
        )
        result["vsr_offset"] = args.vsr_offset
    result["wall_clock_seconds"] = perf_counter() - started
    write_json(args.output_json, result)
    LOG.info("Saved %s (delta perplexity %+.8g)", args.output_json, delta_ppl)


if __name__ == "__main__":
    main()
