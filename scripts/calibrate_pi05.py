"""Calibrate the 126 text projections of the native LeRobot π₀.₅ policy.

Use --synthetic-smoke --local-files-only with a cached or local policy and processor.
Wide activation tokens are staged under --scratch-dir, up to 36 GiB at the BF16 token cap.
"""

from __future__ import annotations

import argparse
import logging
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch import Tensor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ns_vla.projector import StreamingCovarianceCollector, compute_spectral_factors, save_calibration
from scripts.calibrate_smolvla import (
    CAULDRON, TARGET_SUFFIXES, batches, configure_logging, hf_samples, positive_int, synthetic_samples, write_json,
)
from scripts.pi05_common import (
    PALIGEMMA_PROCESSOR, PI05_BASE, PI05_LAYER_PREFIX, PI05_NUM_LAYERS, PI05_VLM_PREFIX,
    encode_pi05_batch, load_paligemma_processor, load_pi05_vlm,
)

LOG = logging.getLogger(__name__)
WIDE_FLOAT32_THRESHOLD = 4096
DECODER_PREFIX = PI05_LAYER_PREFIX.removeprefix(f"{PI05_VLM_PREFIX}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--pretrained-policy", default=PI05_BASE)
    parser.add_argument("--processor-name", default=PALIGEMMA_PROCESSOR)
    parser.add_argument("--dataset", default=CAULDRON)
    parser.add_argument("--dataset-config", default="vsr")
    parser.add_argument("--dataset-revision")
    parser.add_argument("--split", default="train")
    parser.add_argument("--num-samples", type=positive_int, default=512)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--max-tokens-per-layer", type=positive_int, default=65536)
    parser.add_argument("--top-k", type=positive_int, default=256)
    parser.add_argument("--synthetic-smoke", action="store_true", help="Use up to four seeded RGB examples")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scratch-dir", type=Path, help="Parent directory for temporary wide activation files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stats-json", type=Path, help="Defaults to <output>.stats.json")
    args = parser.parse_args()
    args.stats_json = args.stats_json or Path(f"{args.output}.stats.json")
    if args.stats_json.resolve() == args.output.resolve():
        parser.error("--output and --stats-json must be different files")
    return args


def main() -> None:
    args = parse_args()
    configure_logging()
    started = perf_counter()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    dtype = "bfloat16" if device.type != "cuda" or torch.cuda.is_bf16_supported() else "float32"
    count = min(args.num_samples, 4) if args.synthetic_smoke else args.num_samples
    processor = load_paligemma_processor(args.processor_name, local_files_only=args.local_files_only)
    vlm = load_pi05_vlm(args.pretrained_policy, device, dtype=dtype, local_files_only=args.local_files_only)
    samples = synthetic_samples(count) if args.synthetic_smoke else hf_samples(
        args.dataset, args.dataset_config, args.split, args.dataset_revision,
    )
    if args.scratch_dir is not None:
        args.scratch_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="pi05-calibration-", dir=args.scratch_dir) as scratch:
        with (
            closing(samples), torch.no_grad(),
            StreamingCovarianceCollector(
                vlm, TARGET_SUFFIXES, DECODER_PREFIX, max_tokens_per_layer=args.max_tokens_per_layer,
                wide_token_cache_dir=Path(scratch), wide_float32_threshold=WIDE_FLOAT32_THRESHOLD,
            ) as collector,
        ):
            expected = [(index, suffix) for index in range(PI05_NUM_LAYERS) for suffix in TARGET_SUFFIXES]
            actual = [
                (int(name.removeprefix(f"{DECODER_PREFIX}.").split(".", 1)[0]), name.rsplit(".", 1)[-1])
                for name in collector.token_counts
            ]
            if sorted(actual) != sorted(expected):
                raise ValueError(f"Expected the seven target projections in all {PI05_NUM_LAYERS} π₀.₅ decoder blocks")
            observed = 0
            for batch in batches(samples, count, args.batch_size):
                inputs = encode_pi05_batch(processor, vlm, batch, device)
                collector.set_attention_mask(inputs["attention_mask"])
                vlm(**inputs, use_cache=False, logits_to_keep=1)
                observed += len(batch)
                if min(collector.token_counts.values()) == args.max_tokens_per_layer:
                    break
                if observed % (16 * args.batch_size) == 0:
                    LOG.info("Processed %d/%d calibration samples", observed, count)
        if missing := [name for name, tokens in collector.token_counts.items() if not tokens]:
            raise ValueError(f"No calibration tokens collected for {missing}")

        del vlm, inputs
        if device.type == "cuda":
            torch.cuda.empty_cache()
        LOG.info("Computing %d covariance spectra from %d images and prompts", len(actual), observed)
        spectra = compute_spectral_factors(
            collector.iter_covariances(wide_device=device), top_k=args.top_k,
            wide_float32_threshold=WIDE_FLOAT32_THRESHOLD, device=device,
        )

    factors = {f"{PI05_VLM_PREFIX}.{name}": factor for name, factor in spectra.items()}
    layer_stats = {
        f"{PI05_VLM_PREFIX}.{name}": {
            **{field: value for field, value in factor.items() if not isinstance(value, Tensor)},
            "num_tokens": collector.token_counts[name],
        }
        for name, factor in spectra.items()
    }
    metadata = {
        "pretrained_policy": args.pretrained_policy,
        "processor_name": args.processor_name,
        "key_prefix": PI05_LAYER_PREFIX,
        "num_vlm_layers": PI05_NUM_LAYERS,
        "num_projections": len(factors),
        "dataset": "synthetic" if args.synthetic_smoke else args.dataset,
        "dataset_config": None if args.synthetic_smoke else args.dataset_config,
        "dataset_revision": None if args.synthetic_smoke else args.dataset_revision,
        "split": None if args.synthetic_smoke else args.split,
        "num_samples": observed,
        "max_tokens_per_layer": args.max_tokens_per_layer,
        "top_k": args.top_k,
        "wide_float32_threshold": WIDE_FLOAT32_THRESHOLD,
        "dtype": dtype,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(args.output, factors, metadata)
    write_json(args.stats_json, {**metadata, "wall_clock_seconds": perf_counter() - started, "layers": layer_stats})
    LOG.info("Saved calibration to %s and statistics to %s", args.output, args.stats_json)


if __name__ == "__main__":
    main()
