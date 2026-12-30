"""Evaluate SmolVLA grafted checkpoints on disjoint 4-way Cauldron MCQ benchmarks (e.g., AI2D, ScienceQA).

Measures high-headroom multimodal diagram/science reasoning completely disjoint from VSR and VQAv2:
  - 4-way MCQ accuracy (A/B/C/D via 'Answer:' prefix next-token scoring)
  - Exact prediction agreement with pristine SmolVLM2 (Knowledge Retention)
  - Discordant flips vs. pristine (b lost / c gained) and exact paired McNemar tests across all pairs
  - 4-way answer distribution KL divergence and probability L1 shift vs. pristine
"""

from __future__ import annotations

import argparse
import copy
import logging
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.calibrate_smolvla import (
    CAULDRON,
    POLICY_LAYER_PREFIX,
    Sample,
    add_model_arguments,
    configure_logging,
    find_decoder_layers,
    load_vlm,
    move_batch,
    positive_int,
    sample_from_row,
    write_json,
)
from scripts.diagnose_vlm_metrics import exact_mcnemar, parse_named_ckpt
from scripts.eval_vlm_graft import (
    graft_decoder_weights,
    load_checkpoint,
    merge_candidate_adapters,
    select_decoder_state,
)

LOG = logging.getLogger(__name__)
MCQ_LETTERS = ("A", "B", "C", "D")


def extract_mcq_letter(answer: str | None) -> str | None:
    if not answer:
        return None
    cleaned = answer.strip()
    if cleaned.lower().startswith("answer:"):
        cleaned = cleaned[len("answer:"):].strip()
    if cleaned.startswith("(") and len(cleaned) >= 2 and cleaned[1] in MCQ_LETTERS:
        return cleaned[1]
    if cleaned and cleaned[0] in MCQ_LETTERS and (len(cleaned) == 1 or cleaned[1] in (".", ")", " ", ":")):
        return cleaned[0]
    return None


def load_cauldron_mcq_samples(
    config: str,
    num_samples: int,
    *,
    split: str = "train",
    offset: int = 0,
) -> list[tuple[Sample, int]]:
    from datasets import load_dataset

    ds = load_dataset(CAULDRON, name=config, split=split, streaming=True)
    if offset > 0:
        ds = ds.skip(offset)
    collected: list[tuple[Sample, int]] = []
    seen = 0
    for row in ds:
        seen += 1
        try:
            sample = sample_from_row(row)
        except (OSError, ValueError):
            continue
        letter = extract_mcq_letter(sample.answer)
        if letter is None:
            continue
        collected.append((sample, MCQ_LETTERS.index(letter)))
        if len(collected) >= num_samples:
            break
    LOG.info("Collected %d valid 4-way MCQ samples from %s/%s (scanned %d rows, offset=%d)", len(collected), CAULDRON, config, seen, offset)
    return collected


def encode_mcq_batch(processor: Any, samples: list[Sample]) -> dict[str, Tensor]:
    conversations = []
    for sample in samples:
        conversations.append([
            {
                "role": "user",
                "content": [
                    *({"type": "image"} for _ in sample.images),
                    {"type": "text", "text": sample.question},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Answer:"}],
            },
        ])
    texts = processor.apply_chat_template(
        conversations,
        tokenize=False,
        add_generation_prompt=False,
        continue_final_message=True,
    )
    return dict(processor(
        text=texts,
        images=[sample.images for sample in samples],
        padding=True,
        add_special_tokens=False,
        return_tensors="pt",
        return_attention_mask=True,
    ))


@torch.no_grad()
def evaluate_mcq(
    model: nn.Module,
    processor: Any,
    items: list[tuple[Sample, int]],
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
) -> tuple[float, list[int], list[int], Tensor]:
    """Return (acc_pct, correct_01, pred_indices, choice_logits[N, 4])."""
    tok = processor.tokenizer
    candidates = [tok.encode(" " + letter, add_special_tokens=False)[-1] for letter in MCQ_LETTERS]

    correct_01: list[int] = []
    pred_indices: list[int] = []
    all_logits: list[Tensor] = []

    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        chunk_samples = [s for s, _ in chunk]
        labels = [y for _, y in chunk]
        batch = encode_mcq_batch(processor, chunk_samples)
        inputs = move_batch(batch, device, dtype)
        positions = torch.arange(inputs["attention_mask"].shape[1], device=device)
        last = (positions * inputs["attention_mask"]).amax(dim=1)
        rows = torch.arange(len(chunk), device=device)
        logit_positions, indices = last.unique(sorted=True, return_inverse=True)
        out = model(**inputs, use_cache=False, logits_to_keep=logit_positions, return_dict=True)
        choice_logits = out.logits[rows, indices][:, candidates].float()  # (B, 4)
        preds = choice_logits.argmax(dim=-1).tolist()
        for pred, gold in zip(preds, labels, strict=True):
            pred_indices.append(int(pred))
            correct_01.append(1 if int(pred) == gold else 0)
        all_logits.append(choice_logits.cpu())

    stacked = torch.cat(all_logits, dim=0) if all_logits else torch.empty((0, 4))
    acc = 100.0 * sum(correct_01) / max(1, len(correct_01))
    return acc, correct_01, pred_indices, stacked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument("--dataset-config", default="ai2d", help="Cauldron MCQ config (e.g. ai2d, scienceqa).")
    parser.add_argument("--split", default="train")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--num-samples", type=positive_int, default=1024)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument(
        "--checkpoint",
        action="append",
        type=parse_named_ckpt,
        required=True,
        help="Named SmolVLA checkpoint as NAME=PATH (repeatable).",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    configure_logging()

    started = perf_counter()
    model, processor, device, dtype = load_vlm(args)
    standalone_prefix, decoder = find_decoder_layers(model, args.num_vlm_layers)
    model.to(device)
    pristine_lower = copy.deepcopy(decoder[:args.num_vlm_layers].state_dict())

    items = load_cauldron_mcq_samples(args.dataset_config, args.num_samples, split=args.split, offset=args.offset)
    if not items:
        raise RuntimeError(f"No valid 4-way MCQ samples loaded for {args.dataset_config}")

    results: dict[str, Any] = {
        "dataset": CAULDRON,
        "dataset_config": args.dataset_config,
        "split": args.split,
        "offset": args.offset,
        "num_samples": len(items),
        "models": {},
        "mcnemar": {},
    }
    correct_vectors: dict[str, list[int]] = {}
    pristine_preds: list[int] | None = None
    pristine_logits: Tensor | None = None

    def eval_current(name: str, graft_info: dict[str, Any] | None = None) -> None:
        nonlocal pristine_preds, pristine_logits
        LOG.info("Evaluating %s on %s (%d samples)...", name, args.dataset_config, len(items))
        acc, c01, preds, logits = evaluate_mcq(model, processor, items, device, dtype, args.batch_size)
        correct_vectors[name] = c01
        if pristine_preds is None:
            pristine_preds = preds
            pristine_logits = logits
            agree_pct = 100.0
            total_flips = 0
            kl_vs_pristine = 0.0
            prob_l1_vs_pristine = 0.0
            choice_logit_cos = 1.0
        else:
            assert pristine_logits is not None
            agree = sum(1 for a, b in zip(preds, pristine_preds, strict=True) if a == b)
            agree_pct = 100.0 * agree / len(preds)
            total_flips = len(preds) - agree
            p_ref = F.softmax(pristine_logits, dim=-1)
            log_p_ref = F.log_softmax(pristine_logits, dim=-1)
            log_p_cur = F.log_softmax(logits, dim=-1)
            p_cur = log_p_cur.exp()
            kl_vs_pristine = float((p_ref * (log_p_ref - log_p_cur)).sum(dim=-1).mean().item())
            prob_l1_vs_pristine = float((p_ref - p_cur).abs().sum(dim=-1).mean().item())
            choice_logit_cos = float(F.cosine_similarity(pristine_logits, logits, dim=-1).mean().item())

        results["models"][name] = {
            "graft": graft_info or {"tensors_grafted": 0, "weight_delta_l2": 0.0},
            "acc": acc,
            "num_correct": sum(c01),
            "num_samples": len(c01),
            "agreement_with_pristine_pct": agree_pct,
            "total_choice_flips_vs_pristine": total_flips,
            "kl_div_vs_pristine": kl_vs_pristine,
            "prob_l1_vs_pristine": prob_l1_vs_pristine,
            "choice_logit_cos_vs_pristine": choice_logit_cos,
        }
        LOG.info(
            "  [%s] %s acc=%.2f%% (%d/%d) | agree_pristine=%.2f%% (%d flips) | KL=%.5f | L1=%.4f",
            name, args.dataset_config, acc, sum(c01), len(c01), agree_pct, total_flips, kl_vs_pristine, prob_l1_vs_pristine,
        )

    eval_current("pristine")

    for name, ckpt_path in args.checkpoint:
        decoder[:args.num_vlm_layers].load_state_dict(pristine_lower, strict=True)
        raw_state, meta = load_checkpoint(ckpt_path, local_files_only=args.local_files_only, revision=None)
        selected = select_decoder_state(raw_state, standalone_prefix, POLICY_LAYER_PREFIX, args.num_vlm_layers)
        merged_state, _ = merge_candidate_adapters(decoder[:args.num_vlm_layers], selected, meta.get("lora_alpha"))
        graft_info = graft_decoder_weights(decoder, merged_state, args.num_vlm_layers)
        eval_current(name, graft_info)

    names = list(correct_vectors.keys())
    for i, na in enumerate(names):
        for nb in names[i + 1:]:
            results["mcnemar"][f"{na}__vs__{nb}"] = exact_mcnemar(correct_vectors[na], correct_vectors[nb])

    results["wall_clock_seconds"] = perf_counter() - started
    write_json(args.output_json, results)
    LOG.info("Saved %s MCQ report to %s (%.1fs)", args.dataset_config, args.output_json, results["wall_clock_seconds"])


if __name__ == "__main__":
    main()
