"""Diagnose Full-FT VQAv2 NLL behavior and compute exact paired McNemar tests on 1,024-sample VSR.

Evaluates pristine SmolVLM2 plus any list of named SmolVLA merged checkpoints (`name=path`) on:
  1. VQAv2 (default 256 samples): teacher-forced NLL, first-answer-token greedy accuracy,
     all-answer-token accuracy, mean softmax entropy, mean logit L2 norm, and mean confidence
     on correct vs. incorrect answer tokens.
  2. Held-out Cauldron VSR (default 1,024 samples, offset=512): exact per-item 0/1 predictions
     and exact two-sided paired McNemar's test (binomial p-value, discordant counts b & c) across
     all model pairs.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.calibrate_smolvla import (
    CAULDRON,
    POLICY_LAYER_PREFIX,
    add_model_arguments,
    batches,
    configure_logging,
    encode_batch,
    find_decoder_layers,
    hf_samples,
    load_vlm,
    move_batch,
    positive_int,
    write_json,
)
from scripts.eval_vlm_graft import (
    EVAL_DATASET,
    EVAL_DATASET_REVISION,
    VSR_CALIBRATION_SAMPLES,
    VSR_LABELS,
    graft_decoder_weights,
    load_checkpoint,
    merge_candidate_adapters,
    select_decoder_state,
    vsr_answer_tokens,
)

LOG = logging.getLogger(__name__)


def exact_mcnemar(a_correct: list[int], b_correct: list[int]) -> dict[str, float | int]:
    """Exact two-sided paired McNemar test between two binary correctness arrays."""
    if len(a_correct) != len(b_correct):
        raise ValueError("Mismatched array lengths for paired McNemar test")
    n = len(a_correct)
    b = sum(1 for a, c in zip(a_correct, b_correct) if a == 1 and c == 0)  # A right, B wrong
    c = sum(1 for a, c in zip(a_correct, b_correct) if a == 0 and c == 1)  # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        p_exact = 1.0
        chi2 = 0.0
    else:
        k = min(b, c)
        # Exact two-sided binomial p-value for Bin(n_disc, 0.5)
        tail = sum(math.comb(n_disc, i) for i in range(0, k + 1)) * (0.5 ** n_disc)
        p_exact = min(1.0, 2.0 * tail)
        chi2 = (max(0.0, abs(b - c) - 1.0) ** 2) / float(n_disc)
    acc_a = 100.0 * sum(a_correct) / max(1, n)
    acc_b = 100.0 * sum(b_correct) / max(1, n)
    return {
        "n": n,
        "acc_a": acc_a,
        "acc_b": acc_b,
        "diff_pct": acc_a - acc_b,
        "b_a_only": b,
        "c_b_only": c,
        "chi2_cc": chi2,
        "p_exact": p_exact,
    }


@torch.no_grad()
def evaluate_vqav2_diagnostics(
    model: nn.Module,
    processor: Any,
    vqa_samples: list[Any],
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
) -> dict[str, Any]:
    """Measure NLL, greedy token accuracy, logit norm, entropy, and confidence calibration on VQAv2."""
    total_nll = 0.0
    total_tokens = 0
    total_tok_correct = 0
    first_tok_correct = 0
    first_tok_total = 0
    entropy_sum = 0.0
    logit_norm_sum = 0.0
    conf_correct_sum = 0.0
    conf_wrong_sum = 0.0
    wrong_count = 0
    top_pred_counts: dict[str, int] = {}

    for start in range(0, len(vqa_samples), batch_size):
        chunk = vqa_samples[start:start + batch_size]
        batch, answer_mask = encode_batch(processor, chunk, teacher_forced=True)
        assert answer_mask is not None
        inputs = move_batch(batch, device, dtype)
        ans_mask = answer_mask.to(device=device)
        target_rows, target_positions = ans_mask[:, 1:].nonzero(as_tuple=True)
        logit_positions, logit_indices = target_positions.unique(sorted=True, return_inverse=True)
        outputs = model(**inputs, use_cache=False, logits_to_keep=logit_positions, return_dict=True)
        logits = outputs.logits[target_rows, logit_indices].float()
        targets = inputs["input_ids"][target_rows, target_positions + 1]

        losses = F.cross_entropy(logits, targets, reduction="none")
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        entropies = -(probs * log_probs).sum(dim=-1)
        preds = logits.argmax(dim=-1)
        max_probs = probs.max(dim=-1).values
        norms = logits.norm(dim=-1)
        correct_mask = preds == targets

        total_nll += losses.sum(dtype=torch.float64).item()
        total_tokens += int(targets.numel())
        total_tok_correct += int(correct_mask.sum().item())
        entropy_sum += entropies.sum(dtype=torch.float64).item()
        logit_norm_sum += norms.sum(dtype=torch.float64).item()
        conf_correct_sum += max_probs[correct_mask].sum(dtype=torch.float64).item()
        conf_wrong_sum += max_probs[~correct_mask].sum(dtype=torch.float64).item()
        wrong_count += int((~correct_mask).sum().item())

        # First answer token per example in this batch
        for row_idx in range(len(chunk)):
            row_sel = (target_rows == row_idx).nonzero(as_tuple=True)[0]
            if row_sel.numel() == 0:
                continue
            first_idx = int(row_sel[0].item())
            first_tok_total += 1
            if bool(correct_mask[first_idx].item()):
                first_tok_correct += 1
            pred_tok = processor.tokenizer.decode([int(preds[first_idx].item())]).strip().lower()
            top_pred_counts[pred_tok] = top_pred_counts.get(pred_tok, 0) + 1

    sorted_preds = sorted(top_pred_counts.items(), key=lambda kv: kv[1], reverse=True)[:10]
    top5_share = sum(v for _, v in sorted_preds[:5]) / max(1, first_tok_total)
    return {
        "num_samples": len(vqa_samples),
        "num_answer_tokens": total_tokens,
        "nll": total_nll / max(1, total_tokens),
        "all_token_acc": 100.0 * total_tok_correct / max(1, total_tokens),
        "first_token_acc": 100.0 * first_tok_correct / max(1, first_tok_total),
        "mean_entropy": entropy_sum / max(1, total_tokens),
        "mean_logit_l2_norm": logit_norm_sum / max(1, total_tokens),
        "mean_conf_when_correct": conf_correct_sum / max(1, total_tok_correct),
        "mean_conf_when_wrong": conf_wrong_sum / max(1, wrong_count),
        "top5_first_token_share": top5_share,
        "top10_first_tokens": sorted_preds,
    }


@torch.no_grad()
def evaluate_vsr_per_item(
    model: nn.Module,
    processor: Any,
    vsr_samples: list[Any],
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
) -> tuple[float, list[int]]:
    """Return (accuracy_pct, per_item_correct_01) over a cached list of VSR samples."""
    prefix_ids, candidates = vsr_answer_tokens(processor.tokenizer)
    preds_01: list[int] = []
    for start in range(0, len(vsr_samples), batch_size):
        chunk = vsr_samples[start:start + batch_size]
        labels = [VSR_LABELS.index(sample.answer) for sample in chunk]
        batch, _ = encode_batch(processor, chunk)
        inputs = move_batch(batch, device, dtype)
        positions = torch.arange(inputs["attention_mask"].shape[1], device=device)
        last = (positions * inputs["attention_mask"]).amax(dim=1)
        rows = torch.arange(len(chunk), device=device)
        logit_positions, indices = last.unique(sorted=True, return_inverse=True)
        targets = torch.tensor(labels, device=device)
        output = model(**inputs, use_cache=False, logits_to_keep=logit_positions, return_dict=True)
        logits = output.logits[rows, indices][:, candidates]
        correct = (logits.argmax(dim=-1) == targets).tolist()
        preds_01.extend(int(c) for c in correct)
    acc = 100.0 * sum(preds_01) / max(1, len(preds_01))
    return acc, preds_01


def parse_named_ckpt(spec: str) -> tuple[str, str]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"Expected NAME=PATH, got {spec!r}")
    name, path = spec.split("=", 1)
    return name.strip(), path.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument(
        "--checkpoint",
        action="append",
        type=parse_named_ckpt,
        required=True,
        help="Named SmolVLA checkpoint as NAME=PATH (repeatable).",
    )
    parser.add_argument("--vqa-samples", type=positive_int, default=256)
    parser.add_argument("--vsr-samples", type=positive_int, default=1024)
    parser.add_argument("--vsr-offset", type=int, default=VSR_CALIBRATION_SAMPLES)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    configure_logging()

    started = perf_counter()
    model, processor, device, dtype = load_vlm(args)
    standalone_prefix, decoder = find_decoder_layers(model, args.num_vlm_layers)
    model.to(device)
    pristine_lower = copy.deepcopy(decoder[:args.num_vlm_layers].state_dict())

    LOG.info("Loading %d VQAv2 samples...", args.vqa_samples)
    vqa_samples: list[Any] = []
    with closing(hf_samples(EVAL_DATASET, None, "validation", EVAL_DATASET_REVISION)) as stream:
        for chunk in batches(stream, args.vqa_samples, args.batch_size):
            vqa_samples.extend(chunk)

    LOG.info("Loading %d held-out VSR samples (offset=%d)...", args.vsr_samples, args.vsr_offset)
    vsr_samples: list[Any] = []
    with closing(hf_samples(CAULDRON, "vsr", "train", None, offset=args.vsr_offset)) as stream:
        for chunk in batches(stream, args.vsr_samples, args.batch_size):
            vsr_samples.extend(chunk)

    results: dict[str, Any] = {"models": {}, "mcnemar_vsr": {}}
    vsr_vectors: dict[str, list[int]] = {}

    def eval_current(name: str, graft_info: dict[str, Any] | None = None) -> None:
        LOG.info("Evaluating %s on VQAv2 (%d) + VSR (%d)...", name, len(vqa_samples), len(vsr_samples))
        vqa_diag = evaluate_vqav2_diagnostics(model, processor, vqa_samples, device, dtype, args.batch_size)
        vsr_acc, vsr_01 = evaluate_vsr_per_item(model, processor, vsr_samples, device, dtype, args.batch_size)
        vsr_vectors[name] = vsr_01
        results["models"][name] = {
            "graft": graft_info or {"tensors_grafted": 0, "weight_delta_l2": 0.0},
            "vqav2": vqa_diag,
            "vsr_acc": vsr_acc,
            "vsr_num_samples": len(vsr_01),
        }
        LOG.info(
            "  [%s] VQAv2 NLL=%.4f first_tok_acc=%.2f%% all_tok_acc=%.2f%% ent=%.3f norm=%.2f | VSR=%.2f%%",
            name, vqa_diag["nll"], vqa_diag["first_token_acc"], vqa_diag["all_token_acc"],
            vqa_diag["mean_entropy"], vqa_diag["mean_logit_l2_norm"], vsr_acc,
        )

    eval_current("pristine")

    for name, ckpt_path in args.checkpoint:
        # Reset lower blocks to pristine before grafting next candidate.
        decoder[:args.num_vlm_layers].load_state_dict(pristine_lower, strict=True)
        raw_state, meta = load_checkpoint(ckpt_path, local_files_only=args.local_files_only, revision=None)
        selected = select_decoder_state(raw_state, standalone_prefix, POLICY_LAYER_PREFIX, args.num_vlm_layers)
        merged_state, _ = merge_candidate_adapters(decoder[:args.num_vlm_layers], selected, meta.get("lora_alpha"))
        graft_info = graft_decoder_weights(decoder, merged_state, args.num_vlm_layers)
        eval_current(name, graft_info)

    # Compute exact paired McNemar tests across all pairs
    names = list(vsr_vectors.keys())
    for i, na in enumerate(names):
        for nb in names[i + 1:]:
            results["mcnemar_vsr"][f"{na}__vs__{nb}"] = exact_mcnemar(vsr_vectors[na], vsr_vectors[nb])

    results["wall_clock_seconds"] = perf_counter() - started
    write_json(args.output_json, results)
    LOG.info("Saved diagnostic + McNemar report to %s (%.1fs)", args.output_json, results["wall_clock_seconds"])


if __name__ == "__main__":
    main()
