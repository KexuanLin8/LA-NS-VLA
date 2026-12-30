"""Evaluate native PaliGemma-3B high-headroom VQA & MCQ benchmarks on pi0.5 checkpoints.

Addresses the near-chance ceiling of zero-shot VSR/MMStar on pi0.5's PaliGemma-3B backbone by
evaluating checkpoints with PaliGemma's official native task prefixes:
  1. VQAv2 (lmms-lab-encoder/VQAv2, validation): prompt ``answer en <question>`` with greedy
     generation, standard VQA answer normalization (exact match & multi-annotator soft score),
     exact prediction agreement vs. pi05_base, paired McNemar tests, and first-answer-token
     logit KL divergence & cosine similarity vs. pi05_base.
  2. Optional PaliGemma-native Cauldron MCQ (AI2D / ScienceQA): prompt ``answer en <question>``
     with next-token A/B/C/D scoring, agreement, and 4-way KL divergence vs. pi05_base.
"""

from __future__ import annotations

import argparse
import gc
import logging
import re
import string
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.calibrate_smolvla import Sample, batches, configure_logging, positive_int, write_json
from scripts.diagnose_vlm_metrics import exact_mcnemar, parse_named_ckpt
from scripts.eval_cauldron_mcq import MCQ_LETTERS, load_cauldron_mcq_samples
from scripts.eval_pi05_vlm import next_label_ids
from scripts.eval_vlm_graft import EVAL_DATASET, EVAL_DATASET_REVISION
from scripts.pi05_common import (
    PALIGEMMA_PROCESSOR,
    PI05_BASE,
    encode_pi05_batch,
    load_paligemma_processor,
    load_pi05_vlm,
)

LOG = logging.getLogger(__name__)

_ARTICLES = {"a", "an", "the"}
_NUMBER_MAP = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}]")


def normalize_vqa_answer(text: str) -> str:
    """Standard VQAv2 normalization: lowercase, strip punctuation/articles, map small number words."""
    cleaned = text.strip().lower().replace("\n", " ")
    # Keep first line / short answer clause before any trailing punctuation
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    tokens = []
    for tok in cleaned.split():
        if tok in _ARTICLES:
            continue
        tokens.append(_NUMBER_MAP.get(tok, tok))
    return " ".join(tokens)


def score_vqa_prediction(pred: str, reference_answers: list[str]) -> tuple[float, int]:
    """Return (vqa_soft_score in [0, 1], exact_match_01) for one prediction."""
    norm_pred = normalize_vqa_answer(pred)
    norm_refs = [normalize_vqa_answer(a) for a in reference_answers if a]
    if not norm_refs:
        return 0.0, 0
    if len(norm_refs) == 1:
        hit = 1 if norm_pred == norm_refs[0] else 0
        return float(hit), hit
    matches = sum(1 for ref in norm_refs if ref == norm_pred)
    soft = min(1.0, matches / 3.0)
    # Majority-answer exact match
    counts: dict[str, int] = {}
    for ref in norm_refs:
        counts[ref] = counts.get(ref, 0) + 1
    majority = max(counts.items(), key=lambda kv: kv[1])[0]
    return soft, (1 if norm_pred == majority else 0)


def load_vqav2_native_samples(
    num_samples: int,
    *,
    dataset_name: str = EVAL_DATASET,
    split: str = "validation",
    revision: str | None = EVAL_DATASET_REVISION,
    offset: int = 0,
) -> list[tuple[Sample, list[str]]]:
    """Load VQAv2 items formatted with PaliGemma's native ``answer en <q>`` prefix."""
    from datasets import load_dataset
    from PIL import Image

    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if revision:
        kwargs["revision"] = revision
    ds = load_dataset(dataset_name, **kwargs)
    if offset > 0:
        ds = ds.skip(offset)

    items: list[tuple[Sample, list[str]]] = []
    for row in ds:
        image = row.get("image")
        question = row.get("question")
        if image is None or not isinstance(question, str) or not question.strip():
            continue
        if isinstance(image, Image.Image):
            rgb = image.convert("RGB")
        else:
            continue
        refs: list[str] = []
        raw_answers = row.get("answers")
        if isinstance(raw_answers, list):
            for entry in raw_answers:
                if isinstance(entry, dict) and isinstance(entry.get("answer"), str):
                    refs.append(entry["answer"])
                elif isinstance(entry, str):
                    refs.append(entry)
        elif isinstance(row.get("multiple_choice_answer"), str):
            refs.append(row["multiple_choice_answer"])
        elif isinstance(row.get("answer"), str):
            refs.append(row["answer"])
        if not refs:
            continue

        prompt = f"answer en {question.strip()}"
        items.append((Sample([rgb], prompt, refs[0]), refs))
        if len(items) >= num_samples:
            break
    LOG.info("Loaded %d native VQAv2 samples from %s (%s, offset=%d)", len(items), dataset_name, split, offset)
    return items


@torch.no_grad()
def evaluate_native_vqav2(
    vlm: nn.Module,
    processor: Any,
    items: list[tuple[Sample, list[str]]],
    device: torch.device,
    batch_size: int,
    max_new_tokens: int = 12,
) -> dict[str, Any]:
    """Run greedy generation + first-token logit extraction on native PaliGemma VQAv2."""
    samples = [s for s, _ in items]
    ref_lists = [refs for _, refs in items]
    preds_raw: list[str] = []
    first_logits: list[Tensor] = []

    prev_padding = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "left"
    try:
        for batch in batches(samples, len(samples), batch_size):
            inputs = encode_pi05_batch(processor, vlm, batch, device)
            gen_out = vlm.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                return_dict_in_generate=True,
                output_scores=True,
            )
            continuations = gen_out.sequences[:, inputs["input_ids"].shape[1]:]
            preds_raw.extend(processor.batch_decode(continuations, skip_special_tokens=True))
            if gen_out.scores:
                # Top-k compression isn't needed for <=1024 samples? Vocab is 257k -> 1024*257k*4B = 1 GiB!
                # Keep float16 on CPU to stay ~512 MB for 1024 samples (256 MB for 512 samples).
                first_logits.append(gen_out.scores[0].detach().to(device="cpu", dtype=torch.float16))
    finally:
        processor.tokenizer.padding_side = prev_padding

    soft_scores: list[float] = []
    exact_01: list[int] = []
    norm_preds: list[str] = []
    for pred, refs in zip(preds_raw, ref_lists, strict=True):
        norm_preds.append(normalize_vqa_answer(pred))
        soft, em = score_vqa_prediction(pred, refs)
        soft_scores.append(soft)
        exact_01.append(em)

    stacked_logits = torch.cat(first_logits, dim=0) if first_logits else torch.empty((0, 0), dtype=torch.float16)
    return {
        "vqa_soft_acc": 100.0 * sum(soft_scores) / max(1, len(soft_scores)),
        "exact_match_acc": 100.0 * sum(exact_01) / max(1, len(exact_01)),
        "num_samples": len(items),
        "exact_01": exact_01,
        "norm_preds": norm_preds,
        "first_logits": stacked_logits,
        "sample_predictions": [
            {"question": s.question, "pred": p, "refs": refs[:3]}
            for s, p, refs in zip(samples[:10], preds_raw[:10], ref_lists[:10], strict=True)
        ],
    }


@torch.no_grad()
def evaluate_native_mcq(
    vlm: nn.Module,
    processor: Any,
    items: list[tuple[Sample, int]],
    device: torch.device,
    batch_size: int,
) -> tuple[float, list[int], list[int], Tensor]:
    """Score A/B/C/D next-token probabilities on Cauldron MCQ using PaliGemma's native prefix."""
    candidates = next_label_ids(processor.tokenizer, MCQ_LETTERS)
    native_samples = [
        Sample(sample.images, f"answer en {sample.question.strip()}", MCQ_LETTERS[label])
        for sample, label in items
    ]
    labels = [label for _, label in items]
    correct_01: list[int] = []
    pred_indices: list[int] = []
    all_logits: list[Tensor] = []

    for start in range(0, len(native_samples), batch_size):
        chunk = native_samples[start:start + batch_size]
        chunk_labels = labels[start:start + batch_size]
        inputs = encode_pi05_batch(processor, vlm, chunk, device)
        attention = inputs["attention_mask"].bool()
        positions = torch.arange(attention.shape[1], device=device)
        last = positions.masked_fill(~attention, -1).amax(dim=1)
        logit_positions, inverse = last.unique(sorted=True, return_inverse=True)
        rows = torch.arange(len(chunk), device=device)
        out = vlm(**inputs, use_cache=False, logits_to_keep=logit_positions)
        choice_logits = out.logits[rows, inverse][:, candidates].float()
        preds = choice_logits.argmax(dim=-1).tolist()
        for pred, gold in zip(preds, chunk_labels, strict=True):
            pred_indices.append(int(pred))
            correct_01.append(1 if int(pred) == gold else 0)
        all_logits.append(choice_logits.cpu())

    stacked = torch.cat(all_logits, dim=0) if all_logits else torch.empty((0, 4))
    acc = 100.0 * sum(correct_01) / max(1, len(correct_01))
    return acc, correct_01, pred_indices, stacked


def first_token_drift(ref_logits_fp16: Tensor, cur_logits_fp16: Tensor, chunk_size: int = 64) -> dict[str, float]:
    """Compute exact first-token logit cosine similarity and KL(p_ref || p_cur) in chunks."""
    if ref_logits_fp16.numel() == 0 or cur_logits_fp16.numel() == 0:
        return {"first_tok_logit_cos": 1.0, "first_tok_kl": 0.0}
    n = ref_logits_fp16.shape[0]
    cos_sum = 0.0
    kl_sum = 0.0
    for start in range(0, n, chunk_size):
        r = ref_logits_fp16[start:start + chunk_size].float()
        c = cur_logits_fp16[start:start + chunk_size].float()
        cos_sum += float(F.cosine_similarity(r, c, dim=-1).sum().item())
        log_pr = F.log_softmax(r, dim=-1)
        log_pc = F.log_softmax(c, dim=-1)
        pr = log_pr.exp()
        kl_sum += float((pr * (log_pr - log_pc)).sum(dim=-1).sum().item())
    return {
        "first_tok_logit_cos": cos_sum / n,
        "first_tok_kl": kl_sum / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pristine-policy", default=PI05_BASE)
    parser.add_argument("--processor-name", default=PALIGEMMA_PROCESSOR)
    parser.add_argument("--checkpoint", action="append", type=parse_named_ckpt, default=[],
                        help="Named pi0.5 checkpoint as NAME=PATH (repeatable; pristine base is evaluated first).")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--vqav2-samples", type=int, default=512)
    parser.add_argument("--vqav2-offset", type=int, default=0)
    parser.add_argument("--ai2d-samples", type=int, default=256)
    parser.add_argument("--scienceqa-samples", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=positive_int, default=12)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    configure_logging()

    started = perf_counter()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    processor = load_paligemma_processor(args.processor_name, local_files_only=args.local_files_only)

    vqa_items = load_vqav2_native_samples(args.vqav2_samples, offset=args.vqav2_offset) if args.vqav2_samples > 0 else []
    ai2d_items = load_cauldron_mcq_samples("ai2d", args.ai2d_samples) if args.ai2d_samples > 0 else []
    sciqa_items = load_cauldron_mcq_samples("scienceqa", args.scienceqa_samples) if args.scienceqa_samples > 0 else []

    candidates: list[tuple[str, str]] = [("pi05_base", args.pristine_policy), *args.checkpoint]
    results: dict[str, Any] = {
        "pristine_policy": args.pristine_policy,
        "dtype": args.dtype,
        "counts": {"vqav2": len(vqa_items), "ai2d": len(ai2d_items), "scienceqa": len(sciqa_items)},
        "models": {},
        "mcnemar": {"vqav2_exact": {}, "ai2d": {}, "scienceqa": {}},
    }

    ref_vqa_preds: list[str] | None = None
    ref_vqa_logits: Tensor | None = None
    ref_mcq: dict[str, tuple[list[int], Tensor]] = {}
    correct_vectors: dict[str, dict[str, list[int]]] = {"vqav2_exact": {}, "ai2d": {}, "scienceqa": {}}

    for name, source in candidates:
        LOG.info("Loading pi0.5 VLM %s from %s...", name, source)
        vlm = load_pi05_vlm(source, device, dtype=args.dtype, local_files_only=args.local_files_only)
        entry: dict[str, Any] = {"source": source}

        if vqa_items:
            vqa_out = evaluate_native_vqav2(vlm, processor, vqa_items, device, args.batch_size, args.max_new_tokens)
            correct_vectors["vqav2_exact"][name] = vqa_out["exact_01"]
            if ref_vqa_preds is None:
                ref_vqa_preds = vqa_out["norm_preds"]
                ref_vqa_logits = vqa_out["first_logits"]
                agree_pct = 100.0
                drift = {"first_tok_logit_cos": 1.0, "first_tok_kl": 0.0}
            else:
                assert ref_vqa_logits is not None
                agree = sum(1 for a, b in zip(vqa_out["norm_preds"], ref_vqa_preds, strict=True) if a == b)
                agree_pct = 100.0 * agree / max(1, len(ref_vqa_preds))
                drift = first_token_drift(ref_vqa_logits, vqa_out["first_logits"])
            entry["vqav2"] = {
                "vqa_soft_acc": vqa_out["vqa_soft_acc"],
                "exact_match_acc": vqa_out["exact_match_acc"],
                "num_samples": vqa_out["num_samples"],
                "agreement_with_base_pct": agree_pct,
                **drift,
                "sample_predictions": vqa_out["sample_predictions"],
            }
            LOG.info(
                "  [%s] VQAv2 soft=%.2f%% EM=%.2f%% | agree_base=%.2f%% | 1st-tok cos=%.5f KL=%.5f",
                name, vqa_out["vqa_soft_acc"], vqa_out["exact_match_acc"], agree_pct,
                drift["first_tok_logit_cos"], drift["first_tok_kl"],
            )

        for bench_name, bench_items in (("ai2d", ai2d_items), ("scienceqa", sciqa_items)):
            if not bench_items:
                continue
            acc, c01, preds, logits = evaluate_native_mcq(vlm, processor, bench_items, device, args.batch_size)
            correct_vectors[bench_name][name] = c01
            if bench_name not in ref_mcq:
                ref_mcq[bench_name] = (preds, logits)
                agree_pct = 100.0
                kl = 0.0
            else:
                r_preds, r_logits = ref_mcq[bench_name]
                agree = sum(1 for a, b in zip(preds, r_preds, strict=True) if a == b)
                agree_pct = 100.0 * agree / max(1, len(r_preds))
                p_ref = F.softmax(r_logits, dim=-1)
                kl = float((p_ref * (F.log_softmax(r_logits, dim=-1) - F.log_softmax(logits, dim=-1))).sum(dim=-1).mean().item())
            entry[bench_name] = {
                "acc": acc,
                "num_correct": sum(c01),
                "num_samples": len(c01),
                "agreement_with_base_pct": agree_pct,
                "kl_vs_base": kl,
            }
            LOG.info("  [%s] %s acc=%.2f%% | agree_base=%.2f%% | KL=%.5f", name, bench_name, acc, agree_pct, kl)

        results["models"][name] = entry
        del vlm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    names = [name for name, _ in candidates]
    for metric_key, vec_map in correct_vectors.items():
        if not vec_map:
            continue
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if a in vec_map and b in vec_map:
                    results["mcnemar"][metric_key][f"{a}__vs__{b}"] = exact_mcnemar(vec_map[a], vec_map[b])

    results["wall_clock_seconds"] = perf_counter() - started
    write_json(args.output_json, results)
    LOG.info("Wrote pi0.5 native VQA results to %s (%.1fs)", args.output_json, results["wall_clock_seconds"])


if __name__ == "__main__":
    main()
