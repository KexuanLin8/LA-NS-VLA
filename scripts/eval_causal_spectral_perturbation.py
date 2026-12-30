"""Causal equal-norm spectral perturbation study on SmolVLM2-500M.

Directly tests whether equal-Frobenius-norm weight perturbations confined to three mutually
orthogonal calibrated spectral bands cause qualitatively different VLM degradation:
  - ``top_95``:   principal calibrated subspace (modes 1 .. k_l capturing gamma=95% trace)
  - ``tail_5``:   calibrated unprojected tail (modes k_l+1 .. k_max)
  - ``far_comp``: far orthogonal complement (orthogonal to all k_max calibrated modes)
  - ``isotropic``: unconstrained Gaussian control across all d_in directions

Perturbations are normalized per-projection (either uniform across the 112 projections or matched
to a reference checkpoint's per-layer Frobenius norm profile) so total ||delta W||_F is identical
across bands at each scale. Evaluates accuracy, prediction agreement, and KL divergence on
AI2D, ScienceQA, and held-out VSR.
"""

from __future__ import annotations

import argparse
import copy
import logging
import math
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ns_vla.projector import load_calibration
from scripts.audit_weight_update_spectrum import _relative_cal_key, adaptive_rank
from scripts.calibrate_smolvla import (
    CAULDRON,
    POLICY_LAYER_PREFIX,
    TARGET_SUFFIXES,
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
from scripts.eval_cauldron_mcq import evaluate_mcq, load_cauldron_mcq_samples
from scripts.eval_vlm_graft import (
    VSR_CALIBRATION_SAMPLES,
    VSR_LABELS,
    load_checkpoint,
    merge_candidate_adapters,
    select_decoder_state,
    vsr_answer_tokens,
)

LOG = logging.getLogger(__name__)
VALID_BANDS = ("top_95", "tail_5", "far_comp", "isotropic")


def parse_float_list(raw: str) -> list[float]:
    values = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise argparse.ArgumentTypeError(f"Expected comma-separated positive floats, got {raw!r}")
    return values


def parse_int_list(raw: str) -> list[int]:
    values = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not values:
        raise argparse.ArgumentTypeError(f"Expected comma-separated ints, got {raw!r}")
    return values


def parse_band_list(raw: str) -> list[str]:
    bands = [b.strip() for b in raw.split(",") if b.strip()]
    if not bands or any(b not in VALID_BANDS for b in bands):
        raise argparse.ArgumentTypeError(f"Bands must be drawn from {VALID_BANDS}, got {raw!r}")
    return bands


@torch.no_grad()
def build_band_perturbation(
    weight_shape: tuple[int, int],
    u_k: Tensor,
    k_l: int,
    band: str,
    target_frob: float,
    generator: torch.Generator,
) -> Tensor:
    """Generate a random weight perturbation of exact Frobenius norm strictly inside ``band``.

    All linear algebra is executed on CPU in float64 to guarantee <1e-6 spectral leakage.
    """
    if band not in VALID_BANDS:
        raise ValueError(f"Unknown spectral band {band!r}")
    if target_frob < 0:
        raise ValueError(f"target_frob must be nonnegative, got {target_frob}")
    d_out, d_in = weight_shape
    u_fp64 = u_k.detach().to(device="cpu", dtype=torch.float64)
    if u_fp64.shape[0] != d_in:
        raise ValueError(f"U_k shape {tuple(u_fp64.shape)} does not match d_in={d_in}")
    k_max = int(u_fp64.shape[1])
    if not 0 < k_l <= k_max:
        raise ValueError(f"Invalid k_l={k_l} for k_max={k_max}")

    if target_frob == 0.0:
        return torch.zeros((d_out, d_in), dtype=torch.float64)

    if band == "top_95":
        u_band = u_fp64[:, :k_l]
        coeffs = torch.randn((d_out, k_l), generator=generator, dtype=torch.float64)
        dw = coeffs @ u_band.T
    elif band == "tail_5":
        if k_l < k_max:
            u_band = u_fp64[:, k_l:]
            coeffs = torch.randn((d_out, k_max - k_l), generator=generator, dtype=torch.float64)
            dw = coeffs @ u_band.T
        else:
            # For wide layers (e.g., W_down) where top-k_max < gamma so k_l == k_max,
            # the unprojected residual tail begins immediately beyond k_max (orthogonal to U_k).
            if k_max >= d_in:
                raise ValueError(f"Empty residual tail: k_l={k_l}, k_max={k_max}, d_in={d_in}")
            raw = torch.randn((d_out, d_in), generator=generator, dtype=torch.float64)
            dw = raw - (raw @ u_fp64) @ u_fp64.T
            dw = dw - (dw @ u_fp64) @ u_fp64.T
    elif band == "far_comp":
        if k_max >= d_in:
            raise ValueError(f"Empty far_comp band: k_max={k_max} >= d_in={d_in}")
        raw = torch.randn((d_out, d_in), generator=generator, dtype=torch.float64)
        # Double projection eliminates floating-point drift in the orthogonal complement.
        dw = raw - (raw @ u_fp64) @ u_fp64.T
        dw = dw - (dw @ u_fp64) @ u_fp64.T
    else:  # isotropic
        dw = torch.randn((d_out, d_in), generator=generator, dtype=torch.float64)

    norm = float(dw.norm().item())
    if norm <= 1e-15:
        raise RuntimeError(f"Degenerate zero perturbation for band={band}, shape={weight_shape}")
    return dw * (target_frob / norm)


def compute_layer_norm_weights(
    pristine_lower: dict[str, Tensor],
    cal_by_rel: dict[str, dict[str, Any]],
    *,
    profile: str,
    match_checkpoint: str | None,
    base_checkpoint: str,
    num_vlm_layers: int,
    local_files_only: bool,
) -> dict[str, float]:
    """Return nonnegative per-projection weights w_l whose squares sum to 1.

    Multiplying each weight by ``total_scale`` produces target Frobenius norms satisfying
    sum_l ||delta W^(l)||_F^2 == total_scale^2.
    """
    keys = sorted(cal_by_rel.keys())
    raw_sq: dict[str, float] = {}
    if match_checkpoint is not None:
        raw_base, _ = load_checkpoint(base_checkpoint, local_files_only=local_files_only, revision=None)
        base_state = select_decoder_state(raw_base, "model.text_model.layers", POLICY_LAYER_PREFIX, num_vlm_layers)
        del raw_base
        raw_cand, _ = load_checkpoint(match_checkpoint, local_files_only=local_files_only, revision=None)
        cand_state = select_decoder_state(raw_cand, "model.text_model.layers", POLICY_LAYER_PREFIX, num_vlm_layers)
        del raw_cand
        for rel in keys:
            w_key = f"{rel}.weight"
            dw = cand_state[w_key].float() - base_state[w_key].float()
            raw_sq[rel] = float(dw.pow(2).sum().item())
    elif profile == "uniform":
        for rel in keys:
            raw_sq[rel] = 1.0
    elif profile == "param_proportional":
        for rel in keys:
            raw_sq[rel] = float(pristine_lower[f"{rel}.weight"].numel())
    else:
        raise ValueError(f"Unknown norm profile {profile!r}")

    total_sq = sum(raw_sq.values())
    if total_sq <= 0.0:
        raise ValueError("Reference norm weights have zero total energy")
    return {rel: math.sqrt(val / total_sq) for rel, val in raw_sq.items()}


@torch.no_grad()
def evaluate_vsr_with_logits(
    model: nn.Module,
    processor: Any,
    vsr_samples: list[Any],
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
) -> tuple[float, list[int], list[int], Tensor]:
    """Evaluate VSR binary accuracy and return 2-way logits for KL/agreement tracking."""
    _, candidates = vsr_answer_tokens(processor.tokenizer)
    correct_01: list[int] = []
    pred_indices: list[int] = []
    all_logits: list[Tensor] = []

    for start in range(0, len(vsr_samples), batch_size):
        chunk = vsr_samples[start:start + batch_size]
        labels = [VSR_LABELS.index(sample.answer) for sample in chunk]
        batch, _ = encode_batch(processor, chunk)
        inputs = move_batch(batch, device, dtype)
        positions = torch.arange(inputs["attention_mask"].shape[1], device=device)
        last = (positions * inputs["attention_mask"]).amax(dim=1)
        rows = torch.arange(len(chunk), device=device)
        logit_positions, indices = last.unique(sorted=True, return_inverse=True)
        out = model(**inputs, use_cache=False, logits_to_keep=logit_positions, return_dict=True)
        choice_logits = out.logits[rows, indices][:, candidates].float()  # (B, 2)
        preds = choice_logits.argmax(dim=-1).tolist()
        for pred, gold in zip(preds, labels, strict=True):
            pred_indices.append(int(pred))
            correct_01.append(1 if int(pred) == gold else 0)
        all_logits.append(choice_logits.cpu())

    stacked = torch.cat(all_logits, dim=0) if all_logits else torch.empty((0, 2))
    acc = 100.0 * sum(correct_01) / max(1, len(correct_01))
    return acc, correct_01, pred_indices, stacked


def summarize_against_pristine(
    acc: float,
    preds: list[int],
    logits: Tensor,
    ref_preds: list[int],
    ref_logits: Tensor,
) -> dict[str, float | int]:
    agree = sum(1 for a, b in zip(preds, ref_preds, strict=True) if a == b)
    p_ref = F.softmax(ref_logits, dim=-1)
    log_p_ref = F.log_softmax(ref_logits, dim=-1)
    log_p_cur = F.log_softmax(logits, dim=-1)
    p_cur = log_p_cur.exp()
    kl = float((p_ref * (log_p_ref - log_p_cur)).sum(dim=-1).mean().item())
    l1 = float((p_ref - p_cur).abs().sum(dim=-1).mean().item())
    return {
        "acc": acc,
        "agreement_pct": 100.0 * agree / max(1, len(preds)),
        "flips": len(preds) - agree,
        "kl_vs_pristine": kl,
        "prob_l1_vs_pristine": l1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument("--calibration", type=Path, required=True, help="Calibrated VLM spectrum (e.g. smolvlm_cov_k512.pt)")
    parser.add_argument("--scales", type=parse_float_list, default=[16.0, 32.0, 48.0],
                        help="Comma-separated total Frobenius norms ||delta W||_F to inject")
    parser.add_argument("--bands", type=parse_band_list, default=["top_95", "tail_5", "far_comp", "isotropic"],
                        help="Comma-separated bands from top_95,tail_5,far_comp,isotropic")
    parser.add_argument("--seeds", type=parse_int_list, default=[0, 1, 2], help="Comma-separated perturbation seeds")
    parser.add_argument("--norm-profile", choices=("uniform", "param_proportional"), default="param_proportional")
    parser.add_argument("--match-checkpoint", help="Optional checkpoint whose layerwise ||Delta W||_F profile to match")
    parser.add_argument("--base-checkpoint", default="lerobot/smolvla_base")
    parser.add_argument("--energy-threshold", type=float, default=0.95)
    parser.add_argument("--min-rank", type=int, default=16)
    parser.add_argument("--ai2d-samples", type=int, default=512)
    parser.add_argument("--scienceqa-samples", type=int, default=512)
    parser.add_argument("--vsr-samples", type=int, default=512)
    parser.add_argument("--vsr-offset", type=int, default=VSR_CALIBRATION_SAMPLES)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    configure_logging()

    started = perf_counter()
    factors, _ = load_calibration(args.calibration)
    cal_by_rel: dict[str, dict[str, Any]] = {}
    for key, factor in factors.items():
        rel = _relative_cal_key(key, POLICY_LAYER_PREFIX, args.num_vlm_layers)
        if rel is not None and rel.rsplit(".", 1)[-1] in TARGET_SUFFIXES:
            cal_by_rel[rel] = factor
    expected_n = args.num_vlm_layers * len(TARGET_SUFFIXES)
    if len(cal_by_rel) != expected_n:
        raise ValueError(f"Expected {expected_n} projections in calibration, found {len(cal_by_rel)}")

    k_l_map = {
        rel: adaptive_rank(
            factor["eigenvalues"].cpu(),
            float(factor["trace"]),
            args.energy_threshold,
            args.min_rank,
        )
        for rel, factor in cal_by_rel.items()
    }

    model, processor, device, dtype = load_vlm(args)
    _, decoder = find_decoder_layers(model, args.num_vlm_layers)
    model.to(device)
    pristine_lower = copy.deepcopy(decoder[:args.num_vlm_layers].state_dict())

    norm_weights = compute_layer_norm_weights(
        pristine_lower,
        cal_by_rel,
        profile=args.norm_profile,
        match_checkpoint=args.match_checkpoint,
        base_checkpoint=args.base_checkpoint,
        num_vlm_layers=args.num_vlm_layers,
        local_files_only=args.local_files_only,
    )

    ai2d_items = load_cauldron_mcq_samples("ai2d", args.ai2d_samples) if args.ai2d_samples > 0 else []
    sciqa_items = load_cauldron_mcq_samples("scienceqa", args.scienceqa_samples) if args.scienceqa_samples > 0 else []
    vsr_items: list[Any] = []
    if args.vsr_samples > 0:
        with closing(hf_samples(CAULDRON, "vsr", "train", None, offset=args.vsr_offset)) as stream:
            for chunk in batches(stream, args.vsr_samples, args.batch_size):
                vsr_items.extend(chunk)

    def eval_benchmarks() -> dict[str, tuple[float, list[int], Tensor]]:
        out: dict[str, tuple[float, list[int], Tensor]] = {}
        if ai2d_items:
            acc, _, preds, logits = evaluate_mcq(model, processor, ai2d_items, device, dtype, args.batch_size)
            out["ai2d"] = (acc, preds, logits)
        if sciqa_items:
            acc, _, preds, logits = evaluate_mcq(model, processor, sciqa_items, device, dtype, args.batch_size)
            out["scienceqa"] = (acc, preds, logits)
        if vsr_items:
            acc, _, preds, logits = evaluate_vsr_with_logits(model, processor, vsr_items, device, dtype, args.batch_size)
            out["vsr"] = (acc, preds, logits)
        return out

    LOG.info("Evaluating pristine SmolVLM2 baseline...")
    pristine_raw = eval_benchmarks()
    pristine_summary = {
        bench: {"acc": vals[0], "num_samples": len(vals[1])}
        for bench, vals in pristine_raw.items()
    }
    LOG.info("Pristine accuracies: %s", {k: round(v["acc"], 2) for k, v in pristine_summary.items()})

    runs: list[dict[str, Any]] = []
    for scale in args.scales:
        for band in args.bands:
            for seed in args.seeds:
                gen = torch.Generator(device="cpu").manual_seed(seed * 1009 + int(round(scale * 100)) + VALID_BANDS.index(band) * 17)
                decoder[:args.num_vlm_layers].load_state_dict(pristine_lower, strict=True)

                e_tot = e_top = e_tail = e_comp = d_top = d_tail = 0.0
                for rel, factor in sorted(cal_by_rel.items()):
                    w_key = f"{rel}.weight"
                    base_w = pristine_lower[w_key]
                    u_k = factor["U_k"]
                    eigs = factor["eigenvalues"].to(dtype=torch.float64).clamp_min(0)
                    k_l = k_l_map[rel]
                    target_frob = scale * norm_weights[rel]
                    dw = build_band_perturbation(tuple(base_w.shape), u_k, k_l, band, target_frob, gen)

                    # Audit realized perturbation energy & theoretical activation drift D_cal
                    z = dw @ u_k.to(device="cpu", dtype=torch.float64)
                    mode_e = z.pow(2).sum(dim=0)
                    e_l = float(dw.pow(2).sum().item())
                    et_l = float(mode_e[:k_l].sum().item())
                    el_tail = float(mode_e[k_l:].sum().item())
                    e_tot += e_l
                    e_top += et_l
                    e_tail += el_tail
                    e_comp += max(0.0, e_l - et_l - el_tail)
                    d_top += float((mode_e[:k_l] * eigs[:k_l]).sum().item())
                    d_tail += float((mode_e[k_l:] * eigs[k_l:]).sum().item())

                    # Inject into live decoder module
                    layer_idx_str, rest = rel.split(".", 1)
                    mod = decoder[int(layer_idx_str)].get_submodule(rest)
                    mod.weight.data.copy_((base_w.to(device="cpu", dtype=torch.float64) + dw).to(device=device, dtype=mod.weight.dtype))

                cur_raw = eval_benchmarks()
                metrics = {
                    bench: summarize_against_pristine(
                        cur_raw[bench][0], cur_raw[bench][1], cur_raw[bench][2],
                        pristine_raw[bench][1], pristine_raw[bench][2],
                    )
                    for bench in cur_raw
                }
                entry = {
                    "scale": scale,
                    "band": band,
                    "seed": seed,
                    "realized_frob": math.sqrt(e_tot),
                    "e_top_frac": e_top / max(e_tot, 1e-18),
                    "e_tail_frac": e_tail / max(e_tot, 1e-18),
                    "e_comp_frac": e_comp / max(e_tot, 1e-18),
                    "d_top": d_top,
                    "d_tail": d_tail,
                    "d_cal": d_top + d_tail,
                    "metrics": metrics,
                }
                runs.append(entry)
                LOG.info(
                    "scale=%.1f band=%-9s seed=%d | frob=%.2f (top=%.3f tail=%.3f comp=%.3f D_cal=%.2f) | %s",
                    scale, band, seed, entry["realized_frob"],
                    entry["e_top_frac"], entry["e_tail_frac"], entry["e_comp_frac"], entry["d_cal"],
                    " | ".join(f"{b}={m['acc']:.2f}% (KL={m['kl_vs_pristine']:.4f})" for b, m in metrics.items()),
                )

    # Aggregate mean/std across seeds per (scale, band)
    summary: dict[str, dict[str, Any]] = {}
    for scale in args.scales:
        for band in args.bands:
            subset = [r for r in runs if r["scale"] == scale and r["band"] == band]
            key = f"scale_{scale:g}__{band}"
            agg_metrics: dict[str, dict[str, float]] = {}
            for bench in pristine_summary:
                accs = [r["metrics"][bench]["acc"] for r in subset]
                kls = [r["metrics"][bench]["kl_vs_pristine"] for r in subset]
                agrees = [r["metrics"][bench]["agreement_pct"] for r in subset]
                mean_acc = sum(accs) / len(accs)
                sd_acc = math.sqrt(sum((a - mean_acc) ** 2 for a in accs) / max(1, len(accs) - 1)) if len(accs) > 1 else 0.0
                mean_kl = sum(kls) / len(kls)
                sd_kl = math.sqrt(sum((k - mean_kl) ** 2 for k in kls) / max(1, len(kls) - 1)) if len(kls) > 1 else 0.0
                agg_metrics[bench] = {
                    "acc_mean": mean_acc,
                    "acc_std": sd_acc,
                    "delta_acc_mean": mean_acc - pristine_summary[bench]["acc"],
                    "kl_mean": mean_kl,
                    "kl_std": sd_kl,
                    "agreement_mean": sum(agrees) / len(agrees),
                }
            summary[key] = {
                "scale": scale,
                "band": band,
                "n_seeds": len(subset),
                "mean_d_cal": sum(r["d_cal"] for r in subset) / len(subset),
                "mean_e_top_frac": sum(r["e_top_frac"] for r in subset) / len(subset),
                "mean_e_tail_frac": sum(r["e_tail_frac"] for r in subset) / len(subset),
                "mean_e_comp_frac": sum(r["e_comp_frac"] for r in subset) / len(subset),
                "metrics": agg_metrics,
            }

    payload = {
        "calibration": str(args.calibration),
        "norm_profile": "matched_checkpoint" if args.match_checkpoint else args.norm_profile,
        "match_checkpoint": args.match_checkpoint,
        "energy_threshold": args.energy_threshold,
        "min_rank": args.min_rank,
        "mean_k_l": sum(k_l_map.values()) / len(k_l_map),
        "pristine": pristine_summary,
        "summary": summary,
        "runs": runs,
        "wall_clock_seconds": perf_counter() - started,
    }
    write_json(args.output_json, payload)
    LOG.info("Wrote causal spectral perturbation results to %s (%.1fs)", args.output_json, payload["wall_clock_seconds"])


if __name__ == "__main__":
    main()
