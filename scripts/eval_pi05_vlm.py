"""Evaluate the embedded PaliGemma in a native π₀.₅ checkpoint against pristine π₀.₅.

RefCOCO JSONL rows accept image, expression, and bbox. The default bbox format
is normalized yxyx. Set bbox_format and normalized for other coordinate systems.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, closing
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.request import urlopen

import torch
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.calibrate_smolvla import (
    CAULDRON, Sample, batches, configure_logging, hf_samples, positive_int, sample_from_row, synthetic_samples,
    write_json,
)
from scripts.eval_vlm_graft import MAX_CKA_TOKENS, VSR_CALIBRATION_SAMPLES, VSR_LABELS, token_level_cka
from scripts.pi05_common import (
    PALIGEMMA_PROCESSOR, PI05_BASE, PI05_NUM_LAYERS, encode_pi05_batch, load_paligemma_processor, load_pi05_vlm,
)

LOG = logging.getLogger(__name__)
REFCOCO = "lmms-lab/RefCOCO"
REFCOCO_ANNOTATIONS = "jxu124/refcoco"
COCO_TRAIN_IMAGES = "https://s3.amazonaws.com/images.cocodataset.org/train2014"
MMSTAR = "Lin-Chen/MMStar"
OPTIONS = ("A", "B", "C", "D")
Box = tuple[float, float, float, float]
LOC_BOX = re.compile(r"\s*".join([r"<loc([0-9]{4})>"] * 4))


def parse_paligemma_bbox(text: str) -> Box | None:
    """Return the first PaliGemma box in normalized yxyx order."""
    match = LOC_BOX.search(text)
    if match is None:
        return None
    y1, x1, y2, x2 = (int(value) / 1024 for value in match.groups())
    if not (0 <= y1 < y2 <= 1 and 0 <= x1 < x2 <= 1):
        return None
    return y1, x1, y2, x2


def bbox_iou(box_a: Box, box_b: Box) -> float:
    ay1, ax1, ay2, ax2 = box_a
    by1, bx1, by2, bx2 = box_b
    area_a = max(0.0, ay2 - ay1) * max(0.0, ax2 - ax1)
    area_b = max(0.0, by2 - by1) * max(0.0, bx2 - bx1)
    overlap = max(0.0, min(ay2, by2) - max(ay1, by1)) * max(0.0, min(ax2, bx2) - max(ax1, bx1))
    union = area_a + area_b - overlap
    return overlap / union if union else 0.0


def refcoco_metrics(predictions: Sequence[str], targets: Sequence[Box]) -> dict[str, float | int]:
    if not targets or len(predictions) != len(targets):
        raise ValueError("RefCOCO requires one prediction per target")
    overlaps = []
    for text, target in zip(predictions, targets, strict=True):
        box = parse_paligemma_bbox(text)
        overlaps.append(bbox_iou(box, target) if box is not None else 0.0)
    return {
        "acc_at_05": sum(iou >= 0.5 for iou in overlaps) / len(targets),
        "mean_iou": math.fsum(overlaps) / len(targets),
        "num_samples": len(targets),
    }


def refcoco_example(
    row: Mapping[str, Any], *, dataset: str | None = None, image_root: Path | None = None,
) -> tuple[Sample, Box]:
    captions = row.get("captions") or row.get("answer")
    expression = row.get("expression") or row.get("referring_expression") or row.get("caption")
    if not expression:
        expression = (captions[0] if isinstance(captions, list) and captions else captions) or row.get("question")
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("RefCOCO row needs an expression or caption")

    image = row.get("image")
    if image is None and dataset == REFCOCO_ANNOTATIONS:
        relative = Path(row["image_path"])
        if image_root is not None:
            image = (image_root / relative).resolve()
            if not image.exists():
                image = (image_root / relative.name).resolve()
        else:
            from PIL import Image

            with urlopen(f"{COCO_TRAIN_IMAGES}/{relative.name}", timeout=30) as response:
                with Image.open(io.BytesIO(response.read())) as original:
                    image = original.convert("RGB")

    sample = sample_from_row({"image": image, "question": f"detect {expression.strip()}"}, image_root)
    box_format = row.get("bbox_format", {
        REFCOCO_ANNOTATIONS: "xyxy", REFCOCO: "xywh", "lmms-lab-encoder/RefCOCO": "xywh",
    }.get(dataset, "yxyx"))
    normalized = row.get("normalized", box_format == "yxyx")
    if isinstance(row["bbox"], str):
        box = parse_paligemma_bbox(row["bbox"])
        if box is None:
            raise ValueError(f"Invalid RefCOCO bbox {row['bbox']!r}")
        return sample, box
    a, b, c, d = (float(value) for value in row["bbox"])
    if not all(math.isfinite(value) for value in (a, b, c, d)):
        raise ValueError("RefCOCO bbox coordinates must be finite")
    if box_format == "yxyx":
        y1, x1, y2, x2 = a, b, c, d
    elif box_format == "xyxy":
        y1, x1, y2, x2 = b, a, d, c
    elif box_format == "xywh":
        y1, x1, y2, x2 = b, a, b + d, a + c
    else:
        raise ValueError(f"Unknown RefCOCO bbox_format {box_format!r}")
    if not normalized:
        width, height = sample.images[0].size
        y1, x1, y2, x2 = y1 / height, x1 / width, y2 / height, x2 / width
        # COCO pixel boxes can cross the image boundary by a few rounding units.
        y1, x1, y2, x2 = max(0.0, y1), max(0.0, x1), min(1.0, y2), min(1.0, x2)
    if not (0 <= y1 < y2 <= 1 and 0 <= x1 < x2 <= 1):
        raise ValueError(f"RefCOCO bbox must lie inside the image: {(y1, x1, y2, x2)}")
    return sample, (y1, x1, y2, x2)


def jsonl_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as rows:
        for line in rows:
            if line.strip():
                yield json.loads(line)


def load_refcoco(args: argparse.Namespace, count: int) -> list[tuple[Sample, Box]]:
    if args.synthetic_smoke:
        from PIL import ImageChops

        records = []
        for sample in synthetic_samples(count):
            # Find the red square in the generated image in pixel coordinates.
            rgb = sample.images[0]
            x1, y1, x2, y2 = ImageChops.subtract(rgb.getchannel("R"), rgb.getchannel("G")).point(
                lambda value: 255 if value == 255 else 0,
            ).getbbox()
            w, h = rgb.size
            records.append((Sample(sample.images, "detect red square"), (y1 / h, x1 / w, y2 / h, x2 / w)))
        return records
    if args.refcoco_jsonl is not None:
        with closing(jsonl_rows(args.refcoco_jsonl)) as rows:
            return [
                refcoco_example(row, image_root=args.refcoco_image_root or args.refcoco_jsonl.parent)
                for row in islice(rows, count)
            ]

    from datasets import load_dataset

    rows = load_dataset(
        args.refcoco_dataset, name=args.refcoco_config, split=args.refcoco_split, streaming=True,
    )
    return [
        refcoco_example(row, dataset=args.refcoco_dataset, image_root=args.refcoco_image_root)
        for row in islice(rows, count)
    ]


def load_mmstar(count: int, synthetic: bool, seed: int = 42) -> list[Sample]:
    if synthetic:
        return [
            Sample(sample.images, sample.question + "\nA. Yes\nB. No\nC. Both\nD. Neither\nAnswer with the option letter.",
                   "A" if sample.answer == "Yes" else "B")
            for sample in synthetic_samples(count)
        ]
    from datasets import load_dataset

    # MMStar rows are grouped by category; shuffle deterministically across the full val split (1,500 rows)
    # so any subset count is category-balanced instead of drawing from a single category.
    dataset = load_dataset(MMSTAR, split="val")
    if count < len(dataset):
        dataset = dataset.shuffle(seed=seed).select(range(count))
    return [
        Sample([sample.images[0]], sample.question + "\nAnswer with the option letter.", sample.answer)
        for sample in map(sample_from_row, dataset)
    ]


def load_vsr(count: int, offset: int, synthetic: bool) -> list[Sample]:
    if synthetic:
        return [Sample(sample.images, sample.question, f"{sample.answer}.") for sample in synthetic_samples(count)]
    with closing(hf_samples(CAULDRON, "vsr", "train", None, offset=offset)) as rows:
        return list(islice(rows, count))


def next_label_ids(tokenizer: Any, labels: Sequence[str]) -> list[int]:
    """Resolve the first token of each answer after PaliGemma's prompt newline."""
    prefix = tokenizer.encode("\n", add_special_tokens=False)
    candidates = []
    for label in labels:
        encoded = tokenizer.encode(f"\n{label}", add_special_tokens=False)
        first = encoded[len(prefix):len(prefix) + 1]
        if encoded[:len(prefix)] != prefix or not first or tokenizer.decode(first).strip().rstrip(".") != label.rstrip("."):
            raise ValueError(f"Cannot score {label!r} as a next-token decision")
        candidates.extend(first)
    if len(set(candidates)) != len(candidates):
        raise ValueError("Answer labels must have distinct first-token IDs")
    return candidates


@torch.no_grad()
def evaluate_choices(
    vlm: nn.Module, processor: Any, device: torch.device, examples: list[Sample],
    labels: Sequence[str], batch_size: int,
) -> dict[str, float | int]:
    candidates = next_label_ids(processor.tokenizer, labels)
    correct = 0
    for batch in batches(examples, len(examples), batch_size):
        inputs = encode_pi05_batch(processor, vlm, batch, device)
        attention = inputs["attention_mask"].bool()
        positions = torch.arange(attention.shape[1], device=device)
        last = positions.masked_fill(~attention, -1).amax(dim=1)
        logit_positions, inverse = last.unique(sorted=True, return_inverse=True)
        rows = torch.arange(len(batch), device=device)
        output = vlm(**inputs, use_cache=False, logits_to_keep=logit_positions)
        scores = output.logits[rows, inverse].float().log_softmax(dim=-1)[:, candidates]
        expected = torch.tensor([labels.index(sample.answer) for sample in batch], device=device)
        correct += (scores.argmax(dim=-1) == expected).sum().item()
    return {"accuracy": correct / len(examples), "num_samples": len(examples)}


@torch.no_grad()
def evaluate_refcoco(
    vlm: nn.Module, processor: Any, device: torch.device, records: list[tuple[Sample, Box]], batch_size: int,
) -> dict[str, float | int]:
    samples, targets = zip(*records, strict=True)
    predictions = []
    previous_padding_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "left"
    try:
        for batch in batches(samples, len(samples), batch_size):
            inputs = encode_pi05_batch(processor, vlm, batch, device)
            generated = vlm.generate(**inputs, do_sample=False, max_new_tokens=12)
            continuations = generated[:, inputs["input_ids"].shape[1]:]
            predictions.extend(processor.batch_decode(continuations, skip_special_tokens=False))
    finally:
        processor.tokenizer.padding_side = previous_padding_side
    return refcoco_metrics(predictions, targets)


@torch.no_grad()
def capture_cka_tokens(
    vlm: nn.Module, processor: Any, device: torch.device, examples: list[Sample], batch_size: int,
) -> list[Tensor]:
    layers = vlm.model.language_model.layers
    if len(layers) != PI05_NUM_LAYERS:
        raise ValueError(f"Expected {PI05_NUM_LAYERS} decoder layers, found {len(layers)}")
    samples = examples[:MAX_CKA_TOKENS]
    per_sample = MAX_CKA_TOKENS // len(samples)
    representations = []
    for batch in batches(samples, len(samples), batch_size):
        inputs = encode_pi05_batch(processor, vlm, batch, device)
        rows, positions = [], []
        for row, mask in enumerate(inputs["attention_mask"]):
            valid = mask.nonzero().flatten()
            if len(valid) > per_sample:
                # Sample across the whole prompt, including image and text tokens.
                valid = valid[torch.linspace(0, len(valid) - 1, per_sample, device=device).long()]
            rows.append(torch.full_like(valid, row))
            positions.append(valid)
        selection = torch.cat(rows), torch.cat(positions)
        captured = {}

        def capture(index: int):
            def hook(_module, _args, output):
                hidden = output[0] if isinstance(output, tuple) else output
                captured[index] = hidden[selection].cpu()
            return hook

        with ExitStack() as hooks:
            for index, layer in enumerate(layers):
                hooks.callback(layer.register_forward_hook(capture(index)).remove)
            vlm(**inputs, use_cache=False, logits_to_keep=1)
        representations.append(torch.stack([captured[index] for index in range(len(layers))]))
    return representations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Local merged_policy directory or Hub policy ID")
    parser.add_argument("--pristine-policy", default=PI05_BASE)
    parser.add_argument("--processor-name", default=PALIGEMMA_PROCESSOR)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Use up to four generated examples per metric")
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--eval-refcoco-samples", type=int, default=128)
    parser.add_argument("--refcoco-jsonl", type=Path)
    parser.add_argument("--refcoco-dataset", default=REFCOCO)
    parser.add_argument("--refcoco-config")
    parser.add_argument("--refcoco-split", help="Defaults to val, or validation for jxu124/refcoco")
    parser.add_argument("--refcoco-image-root", type=Path, help="Local root for relative paths or original COCO photos")
    parser.add_argument("--eval-mmstar-samples", type=int, default=128)
    parser.add_argument("--eval-vsr-samples", type=int, default=128)
    parser.add_argument("--vsr-offset", type=int, default=VSR_CALIBRATION_SAMPLES)
    parser.add_argument("--eval-cka-samples", type=int, default=32)
    parser.add_argument("--eval-cka-folds", type=positive_int, default=1,
                        help="Number of non-overlapping CKA folds for mean +/- std sampling error bars")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    if args.refcoco_split is None:
        args.refcoco_split = "validation" if args.refcoco_dataset == REFCOCO_ANNOTATIONS else "val"
    names = ("eval_refcoco_samples", "eval_mmstar_samples", "eval_vsr_samples", "eval_cka_samples")
    if any(getattr(args, name) < 0 for name in names) or args.vsr_offset < 0:
        parser.error("Sample counts and --vsr-offset must be nonnegative")
    if (args.eval_vsr_samples or args.eval_cka_samples) and not args.synthetic_smoke:
        if args.vsr_offset < VSR_CALIBRATION_SAMPLES:
            parser.error(f"--vsr-offset must be at least {VSR_CALIBRATION_SAMPLES} to exclude calibration rows")
    if not any(getattr(args, name) for name in names):
        parser.error("Enable at least one evaluation with a positive sample count")
    return args


def main() -> None:
    args = parse_args()
    configure_logging()
    started = perf_counter()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    processor = load_paligemma_processor(args.processor_name, local_files_only=args.local_files_only)
    counts = {name: getattr(args, f"eval_{name}_samples") for name in ("refcoco", "mmstar", "vsr", "cka")}
    cka_folds = 1 if args.synthetic_smoke else args.eval_cka_folds
    if args.synthetic_smoke:
        counts = {name: min(value, 4) for name, value in counts.items()}
    refcoco = load_refcoco(args, counts["refcoco"]) if counts["refcoco"] else []
    mmstar = load_mmstar(counts["mmstar"], args.synthetic_smoke) if counts["mmstar"] else []
    cka_total = counts["cka"] * cka_folds
    vsr_count = max(counts["vsr"], cka_total)
    vsr = load_vsr(vsr_count, args.vsr_offset, args.synthetic_smoke) if vsr_count else []
    for name, observed, requested in (
        ("RefCOCO", len(refcoco), counts["refcoco"]), ("MMStar", len(mmstar), counts["mmstar"]),
        ("held-out VSR", len(vsr), vsr_count),
    ):
        if observed != requested:
            raise ValueError(f"Requested {requested} {name} examples but found {observed}")

    result = {
        "checkpoint": args.checkpoint, "pristine_policy": args.pristine_policy, "processor_name": args.processor_name,
        "dtype": args.dtype, "num_vlm_layers": PI05_NUM_LAYERS, "synthetic_smoke": args.synthetic_smoke,
    }
    cka_by_fold: dict[str, list[list[Tensor]]] = {}
    for name, source in (("pristine", args.pristine_policy), ("candidate", args.checkpoint)):
        LOG.info("Evaluating %s policy %s on %s", name, source, device)
        vlm = load_pi05_vlm(source, device, dtype=args.dtype, local_files_only=args.local_files_only)
        if refcoco:
            result.setdefault("refcoco", {})[name] = evaluate_refcoco(vlm, processor, device, refcoco, args.batch_size)
        if mmstar:
            result.setdefault("mmstar", {})[name] = evaluate_choices(
                vlm, processor, device, mmstar, OPTIONS, args.batch_size,
            )
        if counts["vsr"]:
            metrics = evaluate_choices(vlm, processor, device, vsr[:counts["vsr"]], VSR_LABELS, args.batch_size)
            result.setdefault("vsr_accuracy", {})[name] = 100 * metrics["accuracy"]
        if counts["cka"]:
            cka_by_fold[name] = [
                capture_cka_tokens(
                    vlm, processor, device,
                    vsr[fold * counts["cka"]:(fold + 1) * counts["cka"]],
                    args.batch_size,
                )
                for fold in range(cka_folds)
            ]
        del vlm
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if refcoco:
        result["refcoco"]["source"] = (
            "synthetic" if args.synthetic_smoke else str(args.refcoco_jsonl or args.refcoco_dataset)
        )
        if not args.synthetic_smoke and args.refcoco_jsonl is None:
            result["refcoco"]["split"] = args.refcoco_split
            result["refcoco"]["config"] = args.refcoco_config
    if mmstar:
        result["mmstar"]["source"] = "synthetic" if args.synthetic_smoke else f"{MMSTAR}/val"
    if counts["vsr"]:
        accuracy = result["vsr_accuracy"]
        accuracy["delta"] = accuracy["candidate"] - accuracy["pristine"]
        accuracy["num_samples"] = counts["vsr"]
    if vsr:
        result["vsr_offset"] = None if args.synthetic_smoke else args.vsr_offset
    if cka_by_fold:
        per_fold = [
            token_level_cka(cka_by_fold["pristine"][f], cka_by_fold["candidate"][f])
            for f in range(cka_folds)
        ]
        if cka_folds == 1:
            result["layer_token_cka"] = per_fold[0]
        else:
            fold_stats = []
            mean_rows = []
            for layer_idx in range(PI05_NUM_LAYERS):
                vals = [per_fold[f][layer_idx]["linear_cka"] for f in range(cka_folds)]
                mean_v = math.fsum(vals) / cka_folds
                var_v = math.fsum((v - mean_v) ** 2 for v in vals) / max(1, cka_folds - 1)
                std_v = math.sqrt(var_v)
                mean_rows.append({"layer": layer_idx, "linear_cka": mean_v})
                fold_stats.append({
                    "layer": layer_idx,
                    "mean": mean_v,
                    "std": std_v,
                    "drift_mean": 1.0 - mean_v,
                    "drift_std": std_v,
                    "folds": vals,
                })
            result["layer_token_cka"] = mean_rows
            result["layer_token_cka_folds"] = fold_stats
            result["num_cka_folds"] = cka_folds
        result["num_cka_samples"] = min(counts["cka"], MAX_CKA_TOKENS)
        result["num_cka_prompt_tokens"] = sum(chunk.shape[1] for chunk in cka_by_fold["pristine"][0])
    result["wall_clock_seconds"] = perf_counter() - started
    write_json(args.output_json, result)
    LOG.info("Saved %s", args.output_json)


if __name__ == "__main__":
    main()
