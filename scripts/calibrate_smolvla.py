r"""Calibrate the input second moments of SmolVLA's retained VLM projections.

Example with a cached model and generated images:
    python scripts/calibrate_smolvla.py --synthetic-smoke --local-files-only \
        --output /tmp/smolvlm_smoke.pt
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import random
import sys
from collections.abc import Generator, Iterable, Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ns_vla.projector import StreamingCovarianceCollector, compute_spectral_factors, save_calibration

VLM_MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
POLICY_LAYER_PREFIX = "model.vlm_with_expert.vlm.model.text_model.layers"
STANDALONE_LAYER_PREFIXES = ("model.text_model.layers", "model.language_model.layers")
CAULDRON = "HuggingFaceM4/the_cauldron"
TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
LOG = logging.getLogger(__name__)


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--vlm-model-id", default=VLM_MODEL_ID)
    parser.add_argument("--vlm-revision", help="Optional model and processor Hub revision.")
    parser.add_argument("--num-vlm-layers", type=positive_int, default=16)
    parser.add_argument("--dtype", choices=DTYPES, default="bfloat16")
    parser.add_argument("--device", default="auto", help="Model device, or auto for CUDA when available.")
    parser.add_argument("--local-files-only", action="store_true", help="Load model assets from disk or cache.")


def load_vlm(args: argparse.Namespace) -> tuple[nn.Module, Any, torch.device, torch.dtype]:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    dtype = DTYPES[args.dtype]
    options = {"revision": args.vlm_revision, "local_files_only": args.local_files_only}
    processor = AutoProcessor.from_pretrained(args.vlm_model_id, **options)
    model = AutoModelForImageTextToText.from_pretrained(args.vlm_model_id, dtype=dtype, **options)
    return model.eval(), processor, device, dtype


def find_decoder_layers(model: nn.Module, num_layers: int) -> tuple[str, nn.ModuleList]:
    """Locate the text decoder by path, then by its projection signature."""
    for prefix in (*STANDALONE_LAYER_PREFIXES, POLICY_LAYER_PREFIX):
        try:
            layers = model.get_submodule(prefix)
        except AttributeError:
            continue
        if isinstance(layers, nn.ModuleList):
            break
    else:
        matches = [
            (name, module)
            for name, module in model.named_modules()
            if name and isinstance(module, nn.ModuleList) and len(module)
            and set(TARGET_SUFFIXES) <= {child.rsplit(".", 1)[-1] for child, _ in module[0].named_modules()}
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one text decoder ModuleList, found {[name for name, _ in matches]}")
        prefix, layers = matches[0]
    if not 1 <= num_layers <= len(layers):
        raise ValueError(f"Requested {num_layers} decoder layers, but {prefix} has {len(layers)}")
    return prefix, layers


def remap_layer_key(key: str, source_prefix: str, target_prefix: str, num_layers: int) -> str | None:
    """Translate an indexed decoder key and filter to the retained lower layers."""
    source = source_prefix.rstrip(".")
    if source and not key.startswith(source + "."):
        return None
    relative = key[len(source) + 1:] if source else key
    index, separator, subpath = relative.partition(".")
    if not separator or not subpath or not index.isascii() or not index.isdecimal():
        return None
    if int(index) >= num_layers:
        return None
    target = target_prefix.rstrip(".")
    return f"{target}.{relative}" if target else relative


@dataclass(frozen=True)
class Sample:
    images: list[Any]
    question: str
    answer: str | None = None


def synthetic_samples(count: int) -> Generator[Sample, None, None]:
    from PIL import Image, ImageDraw

    rng = random.Random(42)
    questions = (
        "Is the red square to the left of the blue circle?",
        "Is the blue circle to the right of the red square?",
        "Is the red square to the right of the blue circle? Answer yes or no.",
    )
    for index in range(count):
        pixels = bytes(channel % 64 for channel in rng.randbytes(96 * 96 * 3))
        image = Image.frombytes("RGB", (96, 96), pixels)
        red_on_left = not (index % 2)
        red_x, blue_x = (16, 58) if red_on_left else (58, 16)
        y = rng.randrange(14, 62)
        draw = ImageDraw.Draw(image)
        draw.rectangle((red_x, y, red_x + 20, y + 20), fill="red")
        draw.ellipse((blue_x, y, blue_x + 20, y + 20), fill="blue")
        question_index = index % len(questions)
        answer = "Yes" if red_on_left == (question_index != 2) else "No"
        yield Sample([image], questions[question_index], answer)


def sample_from_row(row: Mapping[str, Any], base_dir: Path | None = None) -> Sample:
    """Read a Cauldron turn or an image/question/answer record."""
    from PIL import Image

    turn = next(iter(row.get("texts") or ()), {})
    question = row.get("question") or row.get("prompt") or turn.get("user")
    answer = row.get("answer") or row.get("multiple_choice_answer") or turn.get("assistant")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Sample needs a question, prompt, or texts[0].user string")
    if answer is not None and not isinstance(answer, str):
        raise ValueError("Sample answer must be a string")
    images = row.get("images") or [row.get("image")]
    if not isinstance(images, list):
        raise ValueError("Sample images must be a list")

    def as_rgb(value: Any) -> Any:
        if isinstance(value, Image.Image):
            return value.convert("RGB")
        if isinstance(value, Mapping):
            image_bytes = value.get("bytes")
            value = io.BytesIO(image_bytes) if image_bytes is not None else value.get("path")
        if isinstance(value, str) and base_dir is not None:
            value = base_dir / value
        if not isinstance(value, (str, Path, io.BytesIO)):
            raise ValueError("Sample needs an image or a list of images")
        with Image.open(value) as image:
            return image.convert("RGB")

    return Sample([as_rgb(image) for image in images], question.strip(), answer.strip() if answer else None)


def hf_samples(
    dataset: str, config: str | None, split: str, revision: str | None, *, offset: int = 0,
) -> Generator[Sample, None, None]:
    from datasets import load_dataset

    rows = load_dataset(dataset, name=config, split=split, streaming=True, revision=revision)
    if offset:
        rows = rows.skip(offset)
    for index, row in enumerate(rows, start=offset + 1):
        try:
            yield sample_from_row(row)
        except (OSError, ValueError) as error:
            raise ValueError(f"{dataset}/{split} row {index}: {error}") from error


def batches(samples: Iterable[Sample], count: int, batch_size: int) -> Iterator[list[Sample]]:
    limited = islice(samples, count)
    while batch := list(islice(limited, batch_size)):
        yield batch


def encode_batch(
    processor: Any, samples: list[Sample], *, teacher_forced: bool = False, smoke: bool = False,
) -> tuple[dict[str, Tensor], Tensor | None]:
    """Render image chats and, for evaluation, mark the answer span after image expansion."""
    conversations = []
    for sample in samples:
        messages = [{
            "role": "user",
            "content": [
                *({"type": "image"} for _ in sample.images),
                {"type": "text", "text": sample.question},
            ],
        }]
        if teacher_forced:
            if not sample.answer:
                raise ValueError(f"Missing answer for question {sample.question!r}")
            messages.append({"role": "assistant", "content": [{"type": "text", "text": sample.answer}]})
        conversations.append(messages)
    texts = processor.apply_chat_template(
        conversations,
        tokenize=False,
        add_generation_prompt=not teacher_forced,
        continue_final_message=teacher_forced,
        processor_kwargs={"return_attention_mask": True},
    )
    if teacher_forced and not all(text.endswith(sample.answer) for text, sample in zip(texts, samples, strict=True)):
        raise ValueError("Expected each rendered chat to end at its answer")

    # One tile per generated image keeps smoke runs short. Real data uses the model's image settings.
    image_options = {"do_image_splitting": False} if smoke else {}
    batch = dict(processor(
        text=texts, images=[sample.images for sample in samples],
        padding=True, add_special_tokens=False, return_tensors="pt",
        return_attention_mask=True, return_offsets_mapping=teacher_forced, **image_options,
    ))
    if not teacher_forced:
        return batch, None

    # Image placeholders expand before tokenization. Anchor offsets at the end of the
    # answer so the mask is independent of each image's number of visual tokens.
    ends = batch.pop("offset_mapping")[..., 1]
    lengths = ends.new_tensor([len(sample.answer) for sample in samples])
    answer_mask = (ends > (ends.amax(dim=1) - lengths)[:, None]) & batch["attention_mask"].bool()
    preceding = batch["attention_mask"][:, :-1].bool()
    if not answer_mask.any(dim=1).all() or answer_mask[:, 0].any() or (answer_mask[:, 1:] & ~preceding).any():
        raise ValueError("Could not identify answer tokens with a preceding context token")
    return batch, answer_mask


def move_batch(batch: Mapping[str, Tensor], device: torch.device, dtype: torch.dtype) -> dict[str, Tensor]:
    return {
        key: value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype)
        for key, value in batch.items()
    }


def write_json(path: Path, results: Mapping[str, Any]) -> None:
    payload = json.dumps(results, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument("--key-prefix", default=POLICY_LAYER_PREFIX)
    parser.add_argument("--dataset", default=CAULDRON)
    parser.add_argument("--dataset-config", help="Defaults to vsr for The Cauldron.")
    parser.add_argument("--dataset-revision", help="Optional dataset Hub revision for reproducibility.")
    parser.add_argument("--split", default="train")
    parser.add_argument("--offset", type=nonnegative_int, default=0, help="Rows to skip before streaming samples.")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Use seeded RGB images and spatial prompts.")
    parser.add_argument("--num-samples", type=positive_int, help="Defaults to 512, or 4 for smoke.")
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--max-tokens-per-layer", type=positive_int, default=65536)
    parser.add_argument("--top-k", type=positive_int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stats-json", type=Path, help="Defaults to <output>.stats.json.")
    args = parser.parse_args()
    stats_path = args.stats_json or Path(f"{args.output}.stats.json")
    if stats_path.resolve() == args.output.resolve():
        parser.error("--output and --stats-json must be different files")
    if not args.key_prefix.rstrip("."):
        parser.error("--key-prefix must be a nonempty module path")
    configure_logging()
    started = perf_counter()
    count = args.num_samples or (4 if args.synthetic_smoke else 512)
    config = args.dataset_config or ("vsr" if args.dataset == CAULDRON else None)
    samples = synthetic_samples(count) if args.synthetic_smoke else hf_samples(
        args.dataset, config, args.split, args.dataset_revision, offset=args.offset,
    )

    model, processor, device, dtype = load_vlm(args)
    revision = getattr(model.config, "_commit_hash", None) or args.vlm_revision
    source_prefix, decoder = find_decoder_layers(model, args.num_vlm_layers)
    model.to(device)
    selected = decoder[:args.num_vlm_layers]
    observed = 0
    with (
        closing(samples),
        torch.no_grad(),
        StreamingCovarianceCollector(
            selected, TARGET_SUFFIXES, max_tokens_per_layer=args.max_tokens_per_layer,
        ) as collector,
    ):
        expected = [(index, suffix) for index in range(len(selected)) for suffix in TARGET_SUFFIXES]
        actual = [(int(name.split(".", 1)[0]), name.rsplit(".", 1)[-1]) for name in collector.token_counts]
        if sorted(actual) != sorted(expected):
            raise ValueError(f"Expected one of each target projection in each block under {source_prefix}")
        LOG.info("Calibrating %d projections under %s on %s", len(actual), source_prefix, device)
        for batch_samples in batches(samples, count, args.batch_size):
            batch, _ = encode_batch(processor, batch_samples, smoke=args.synthetic_smoke)
            inputs = move_batch(batch, device, dtype)
            collector.set_attention_mask(inputs["attention_mask"])
            model(**inputs, use_cache=False, logits_to_keep=1)
            observed += len(batch_samples)
            if min(collector.token_counts.values()) == args.max_tokens_per_layer:
                break
            if observed % (16 * args.batch_size) == 0:
                LOG.info("Processed %d samples", observed)
        covariances = collector.get_covariances()
        missing = collector.token_counts.keys() - covariances.keys()
        if missing:
            raise ValueError(f"No calibration tokens collected for {sorted(missing)}")
        counts = collector.token_counts.copy()
    del collector, selected, decoder, model

    LOG.info("Computing spectra for %d projections from %d samples", len(covariances), observed)
    factors = compute_spectral_factors(covariances, top_k=args.top_k)
    del covariances
    spectral_dict = {}
    layer_stats = {}
    for key, factor in factors.items():
        name = remap_layer_key(key, "", args.key_prefix, args.num_vlm_layers)
        if name is None:
            raise ValueError(f"Unexpected calibration key {key!r}")
        spectral_dict[name] = factor
        layer_stats[name] = {field: value for field, value in factor.items() if not isinstance(value, Tensor)}
        layer_stats[name]["num_tokens"] = counts[key]
    metadata = {
        "vlm_model_id": args.vlm_model_id,
        "vlm_revision": revision,
        "source_prefix": source_prefix,
        "key_prefix": args.key_prefix.rstrip("."),
        "dataset": "synthetic" if args.synthetic_smoke else args.dataset,
        "dataset_config": None if args.synthetic_smoke else config,
        "dataset_revision": None if args.synthetic_smoke else args.dataset_revision,
        "split": None if args.synthetic_smoke else args.split,
        "offset": 0 if args.synthetic_smoke else args.offset,
        "num_samples": observed,
        "num_vlm_layers": args.num_vlm_layers,
        "num_projections": len(spectral_dict),
        "max_tokens_per_layer": args.max_tokens_per_layer,
        "top_k": args.top_k,
        "dtype": args.dtype,
        "synthetic_seed": 42 if args.synthetic_smoke else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(args.output, spectral_dict, metadata)
    write_json(stats_path, {**metadata, "wall_clock_seconds": perf_counter() - started, "layers": layer_stats})
    LOG.info("Saved calibration to %s and statistics to %s", args.output, stats_path)


if __name__ == "__main__":
    main()
