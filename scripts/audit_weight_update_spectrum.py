"""Audit actual trained weight updates Delta W against calibrated VLM activation spectra.

For each candidate SmolVLA checkpoint vs. pristine base weights, decomposes Delta W^(l) across
all 112 lower VLM projections into:
  1. Top-gamma VLM principal subspace (1 .. k_l, where k_l captures gamma=95% trace, min_rank=16)
  2. Calibrated VLM spectral tail (k_l+1 .. k_max, the unprojected 5% tail up to top-k=512)
  3. Far orthogonal complement (i > k_max)

Computes both raw update energy E_i = ||Delta W u_i||_2^2 and eigenvalue-weighted activation
perturbation D_i = sigma_i * ||Delta W u_i||_2^2 = E[||Delta W x_i||_2^2], directly measuring
whether methods like InfLoRA leak weight updates into the unprojected 5% spectral tail or whether
Random Subspace (P_rand) perturbs the principal VLM subspace.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch import Tensor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ns_vla.projector import load_calibration
from scripts.calibrate_smolvla import (
    POLICY_LAYER_PREFIX,
    TARGET_SUFFIXES,
    configure_logging,
    positive_int,
    remap_layer_key,
    write_json,
)
from scripts.eval_vlm_graft import load_checkpoint, select_decoder_state

LOG = logging.getLogger(__name__)


def parse_named_ckpt(spec: str) -> tuple[str, str]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"Expected NAME=PATH, got {spec!r}")
    name, path = spec.split("=", 1)
    return name.strip(), path.strip()


def adaptive_rank(eigenvalues: Tensor, trace: float, energy_threshold: float, min_rank: int) -> int:
    k = int(eigenvalues.numel())
    cumulative = eigenvalues.to(dtype=torch.float64).clamp_min(0).cumsum(dim=0)
    total = cumulative[-1].item() if k else 0.0
    denom = max(total, trace) if math.isfinite(trace) else total
    rank = (
        int(torch.searchsorted(cumulative / denom, energy_threshold).item()) + 1
        if denom > 0
        else k
    )
    return min(k, max(min_rank, rank))


def _relative_cal_key(key: str, policy_prefix: str, num_layers: int) -> str | None:
    for prefix in (policy_prefix.rstrip("."), "model.text_model.layers", "model.language_model.layers", "layers", ""):
        rel = remap_layer_key(key, prefix, "", num_layers)
        if rel is not None:
            return rel
    return None


@torch.no_grad()
def audit_checkpoint(
    base_state: dict[str, Tensor],
    cand_state: dict[str, Tensor],
    cal_by_rel: dict[str, dict[str, Any]],
    energy_threshold: float,
    min_rank: int,
    device: torch.device,
) -> dict[str, Any]:
    sum_e_tot = 0.0
    sum_e_top16 = 0.0
    sum_e_top = 0.0
    sum_e_tail = 0.0
    sum_e_comp = 0.0

    sum_d_top16 = 0.0
    sum_d_top = 0.0
    sum_d_tail = 0.0
    sum_d_comp_ub = 0.0
    sum_trace = 0.0

    ratio_e_top_list: list[float] = []
    ratio_e_tail_list: list[float] = []
    ratio_d_top_list: list[float] = []
    ratio_d_tail_list: list[float] = []
    k_l_list: list[int] = []

    by_layer: dict[int, dict[str, float]] = {}
    by_module: dict[str, dict[str, float]] = {}
    per_projection: dict[str, dict[str, float | int]] = {}

    for rel_key, factor in sorted(cal_by_rel.items()):
        w_key = f"{rel_key}.weight"
        if w_key not in base_state or w_key not in cand_state:
            raise KeyError(f"Missing weight tensor {w_key!r} in base or candidate state")
        dw = (cand_state[w_key].to(device=device, dtype=torch.float32) - base_state[w_key].to(device=device, dtype=torch.float32))
        U_k = factor["U_k"].to(device=device, dtype=torch.float32)  # (d_in, k)
        eigs = factor["eigenvalues"].to(device=device, dtype=torch.float64).clamp_min(0)  # (k,)
        trace = float(factor["trace"])
        k_max = int(U_k.shape[1])
        k_l = adaptive_rank(eigs.cpu(), trace, energy_threshold, min_rank)
        k_16 = min(16, k_l)
        k_l_list.append(k_l)

        # Z = Delta W @ U_k, shape (d_out, k_max)
        Z = dw @ U_k
        mode_e = Z.to(dtype=torch.float64).pow(2).sum(dim=0)  # (k_max,)
        mode_d = mode_e * eigs  # exact E[||Delta W x_i||_2^2] along mode i

        e_tot = float(dw.to(dtype=torch.float64).pow(2).sum().item())
        e_top16 = float(mode_e[:k_16].sum().item())
        e_top = float(mode_e[:k_l].sum().item())
        e_tail = float(mode_e[k_l:].sum().item())
        e_comp = max(0.0, e_tot - e_top - e_tail)

        d_top16 = float(mode_d[:k_16].sum().item())
        d_top = float(mode_d[:k_l].sum().item())
        d_tail = float(mode_d[k_l:].sum().item())
        d_cal = d_top + d_tail
        sigma_min_cal = float(eigs[-1].item()) if k_max > 0 else 0.0
        d_comp_ub = sigma_min_cal * e_comp

        sum_e_tot += e_tot
        sum_e_top16 += e_top16
        sum_e_top += e_top
        sum_e_tail += e_tail
        sum_e_comp += e_comp
        sum_d_top16 += d_top16
        sum_d_top += d_top
        sum_d_tail += d_tail
        sum_d_comp_ub += d_comp_ub
        sum_trace += trace

        if e_tot > 1e-18:
            ratio_e_top_list.append(e_top / e_tot)
            ratio_e_tail_list.append(e_tail / e_tot)
        if d_cal > 1e-18:
            ratio_d_top_list.append(d_top / d_cal)
            ratio_d_tail_list.append(d_tail / d_cal)

        layer_idx = int(rel_key.split(".", 1)[0])
        suffix = rel_key.rsplit(".", 1)[-1]
        for bucket_map, bucket_key in ((by_layer, layer_idx), (by_module, suffix)):
            b = bucket_map.setdefault(
                bucket_key,
                {"e_tot": 0.0, "e_top": 0.0, "e_tail": 0.0, "e_comp": 0.0, "d_top": 0.0, "d_tail": 0.0, "d_comp_ub": 0.0},
            )
            b["e_tot"] += e_tot
            b["e_top"] += e_top
            b["e_tail"] += e_tail
            b["e_comp"] += e_comp
            b["d_top"] += d_top
            b["d_tail"] += d_tail
            b["d_comp_ub"] += d_comp_ub

        per_projection[rel_key] = {
            "d_in": int(U_k.shape[0]),
            "k_l": k_l,
            "k_max": k_max,
            "dw_frob": math.sqrt(e_tot),
            "e_tot": e_tot,
            "e_top16": e_top16,
            "e_top": e_top,
            "e_tail": e_tail,
            "e_comp": e_comp,
            "d_top16": d_top16,
            "d_top": d_top,
            "d_tail": d_tail,
            "d_cal": d_cal,
            "d_comp_ub": d_comp_ub,
        }

    sum_d_cal = sum_d_top + sum_d_tail
    n_proj = len(cal_by_rel)
    return {
        "num_projections": n_proj,
        "mean_k_l": sum(k_l_list) / max(1, n_proj),
        "delta_w_frob_total": math.sqrt(sum_e_tot),
        "e_tot": sum_e_tot,
        "e_top16": sum_e_top16,
        "e_top": sum_e_top,
        "e_tail": sum_e_tail,
        "e_comp": sum_e_comp,
        "e_top16_frac": sum_e_top16 / sum_e_tot if sum_e_tot > 0 else 0.0,
        "e_top_frac": sum_e_top / sum_e_tot if sum_e_tot > 0 else 0.0,
        "e_tail_frac": sum_e_tail / sum_e_tot if sum_e_tot > 0 else 0.0,
        "e_comp_frac": sum_e_comp / sum_e_tot if sum_e_tot > 0 else 0.0,
        "mean_proj_e_top_frac": sum(ratio_e_top_list) / max(1, len(ratio_e_top_list)),
        "mean_proj_e_tail_frac": sum(ratio_e_tail_list) / max(1, len(ratio_e_tail_list)),
        "d_top16": sum_d_top16,
        "d_top": sum_d_top,
        "d_tail": sum_d_tail,
        "d_cal": sum_d_cal,
        "d_comp_ub": sum_d_comp_ub,
        "d_total_ub": sum_d_cal + sum_d_comp_ub,
        "sqrt_d_cal": math.sqrt(sum_d_cal),
        "sqrt_d_top": math.sqrt(sum_d_top),
        "sqrt_d_tail": math.sqrt(sum_d_tail),
        "d_top_frac_of_cal": sum_d_top / sum_d_cal if sum_d_cal > 0 else 0.0,
        "d_tail_frac_of_cal": sum_d_tail / sum_d_cal if sum_d_cal > 0 else 0.0,
        "mean_proj_d_top_frac": sum(ratio_d_top_list) / max(1, len(ratio_d_top_list)),
        "mean_proj_d_tail_frac": sum(ratio_d_tail_list) / max(1, len(ratio_d_tail_list)),
        "effective_sigma_ratio": sum_d_cal / sum_e_tot if sum_e_tot > 0 else 0.0,
        "normalized_d_cal_over_trace": sum_d_cal / sum_trace if sum_trace > 0 else 0.0,
        "by_layer": {str(k): v for k, v in sorted(by_layer.items())},
        "by_module": by_module,
        "per_projection": per_projection,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", type=Path, required=True, help="Calibration .pt file (e.g. smolvlm_cov_k512.pt).")
    parser.add_argument("--base-checkpoint", default="lerobot/smolvla_base", help="Pristine base SmolVLA checkpoint or HF ID.")
    parser.add_argument("--checkpoint", action="append", type=parse_named_ckpt, required=True, help="Candidate NAME=PATH (repeatable).")
    parser.add_argument("--num-vlm-layers", type=positive_int, default=16)
    parser.add_argument("--energy-threshold", type=float, default=0.95)
    parser.add_argument("--min-rank", type=int, default=16)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    configure_logging()

    started = perf_counter()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    LOG.info("Loading calibration %s...", args.calibration)
    factors, cal_meta = load_calibration(args.calibration)
    cal_by_rel: dict[str, dict[str, Any]] = {}
    for key, factor in factors.items():
        rel = _relative_cal_key(key, POLICY_LAYER_PREFIX, args.num_vlm_layers)
        if rel is not None and rel.rsplit(".", 1)[-1] in TARGET_SUFFIXES:
            cal_by_rel[rel] = factor
    if len(cal_by_rel) != args.num_vlm_layers * len(TARGET_SUFFIXES):
        raise ValueError(f"Expected {args.num_vlm_layers * len(TARGET_SUFFIXES)} projections, found {len(cal_by_rel)}")

    LOG.info("Loading base checkpoint %s...", args.base_checkpoint)
    raw_base, _ = load_checkpoint(args.base_checkpoint, local_files_only=args.local_files_only, revision=None)
    base_state = select_decoder_state(raw_base, "model.text_model.layers", POLICY_LAYER_PREFIX, args.num_vlm_layers)
    del raw_base

    summary_rows: list[dict[str, Any]] = []
    models_out: dict[str, Any] = {}
    for name, ckpt_path in args.checkpoint:
        LOG.info("Auditing %s (%s)...", name, ckpt_path)
        raw_cand, _ = load_checkpoint(ckpt_path, local_files_only=args.local_files_only, revision=None)
        cand_state = select_decoder_state(raw_cand, "model.text_model.layers", POLICY_LAYER_PREFIX, args.num_vlm_layers)
        del raw_cand
        res = audit_checkpoint(base_state, cand_state, cal_by_rel, args.energy_threshold, args.min_rank, device)
        models_out[name] = {"checkpoint": ckpt_path, **res}
        summary_rows.append({
            "name": name,
            "delta_w_frob": res["delta_w_frob_total"],
            "e_top_frac_pct": 100.0 * res["e_top_frac"],
            "e_tail_frac_pct": 100.0 * res["e_tail_frac"],
            "e_comp_frac_pct": 100.0 * res["e_comp_frac"],
            "d_top": res["d_top"],
            "d_tail": res["d_tail"],
            "d_cal": res["d_cal"],
            "d_comp_ub": res["d_comp_ub"],
            "d_tail_frac_pct": 100.0 * res["d_tail_frac_of_cal"],
            "effective_sigma": res["effective_sigma_ratio"],
        })
        LOG.info(
            "  [%s] ||dW||_F=%.2f | E_top=%.2f%% E_tail=%.2f%% E_comp=%.2f%% | D_top=%.3f D_tail=%.3f D_cal=%.3f (D_comp_ub=%.4f)",
            name,
            res["delta_w_frob_total"],
            100.0 * res["e_top_frac"],
            100.0 * res["e_tail_frac"],
            100.0 * res["e_comp_frac"],
            res["d_top"],
            res["d_tail"],
            res["d_cal"],
            res["d_comp_ub"],
        )

    payload = {
        "calibration": str(args.calibration),
        "calibration_metadata": cal_meta,
        "base_checkpoint": args.base_checkpoint,
        "energy_threshold": args.energy_threshold,
        "min_rank": args.min_rank,
        "wall_clock_seconds": perf_counter() - started,
        "summary": summary_rows,
        "models": models_out,
    }
    write_json(args.output_json, payload)
    LOG.info("Wrote spectral audit to %s (%.1fs)", args.output_json, payload["wall_clock_seconds"])


if __name__ == "__main__":
    main()
