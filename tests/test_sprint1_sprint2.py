"""Unit tests for Sprint 1 & Sprint 2 mechanisms (causal perturbation, VQA scoring, post_adamw, lora_null_svd)."""

from __future__ import annotations

import math

import torch
from torch import nn

from ns_vla.ns_lora import NSLoRALinear
from scripts.eval_causal_spectral_perturbation import build_band_perturbation
from scripts.eval_pi05_native_vqa import normalize_vqa_answer, score_vqa_prediction
from scripts.train_smolvla_nsvla import (
    initialize_lora_null_svd_adapter,
    project_post_adamw_adapters,
)


def test_build_band_perturbation_exact_norm_and_orthogonality() -> None:
    d_out, d_in, k_max, k_l = 16, 24, 10, 4
    gen = torch.Generator().manual_seed(7)
    q_mat, _ = torch.linalg.qr(torch.randn((d_in, d_in), generator=gen, dtype=torch.float64))
    u_k = q_mat[:, :k_max]
    target = 3.5

    for band in ("top_95", "tail_5", "far_comp", "isotropic"):
        dw = build_band_perturbation((d_out, d_in), u_k, k_l, band, target, torch.Generator().manual_seed(123))
        assert math.isclose(float(dw.norm().item()), target, rel_tol=1e-6)
        proj = dw @ u_k
        e_tot = float(dw.pow(2).sum().item())
        e_top = float(proj[:, :k_l].pow(2).sum().item())
        e_tail = float(proj[:, k_l:].pow(2).sum().item())
        e_comp = max(0.0, e_tot - e_top - e_tail)

        if band == "top_95":
            assert e_top / e_tot > 1.0 - 1e-10
            assert e_tail / e_tot < 1e-10
            assert e_comp / e_tot < 1e-10
        elif band == "tail_5":
            assert e_top / e_tot < 1e-10
            assert e_tail / e_tot > 1.0 - 1e-10
            assert e_comp / e_tot < 1e-10
        elif band == "far_comp":
            assert e_top / e_tot < 1e-10
            assert e_tail / e_tot < 1e-10
            assert e_comp / e_tot > 1.0 - 1e-10


def test_vqa_normalization_and_scoring() -> None:
    assert normalize_vqa_answer("The Two Cats!") == "2 cats"
    assert normalize_vqa_answer("  An apple. ") == "apple"
    soft, em = score_vqa_prediction("two", ["2", "two", "2", "three"])
    assert math.isclose(soft, 1.0)
    assert em == 1
    soft2, em2 = score_vqa_prediction("three", ["2", "two", "2", "three"])
    assert math.isclose(soft2, 1.0 / 3.0)
    assert em2 == 0


def test_lora_null_svd_exact_reconstruction_and_trainability() -> None:
    torch.manual_seed(42)
    d_in, d_out, k_top, r = 32, 20, 8, 4
    base = nn.Linear(d_in, d_out, bias=False)
    w0 = base.weight.detach().clone()
    q_mat, _ = torch.linalg.qr(torch.randn((d_in, d_in), dtype=torch.float64))
    u_top = q_mat[:, :k_top].float()

    adapter = NSLoRALinear(base, r=r, alpha=8.0, V_k=None)
    rel_err, vlm_overlap = initialize_lora_null_svd_adapter(adapter, u_top)

    assert rel_err < 1e-5
    assert vlm_overlap < 1e-5
    assert adapter.lora_A.requires_grad is True
    assert adapter.lora_B.requires_grad is True
    merged = adapter.to_merged_linear().weight
    assert torch.allclose(merged, w0, atol=1e-5, rtol=1e-4)

    # Confirm forward outputs match W_0 x at initialization
    x = torch.randn(5, d_in)
    assert torch.allclose(adapter(x), x @ w0.T, atol=1e-5)


def test_post_adamw_projection_zeroes_principal_overlap() -> None:
    torch.manual_seed(99)
    d_in, d_out, k_top, r = 24, 16, 6, 4
    model = nn.Sequential(NSLoRALinear(nn.Linear(d_in, d_out, bias=False), r=r, alpha=8.0, V_k=None))
    adapter = model[0]
    q_mat, _ = torch.linalg.qr(torch.randn((d_in, d_in), dtype=torch.float64))
    u_top = q_mat[:, :k_top].float()
    adapter.register_buffer("post_proj_V_k", u_top, persistent=False)

    opt = torch.optim.AdamW([adapter.lora_A, adapter.lora_B], lr=1e-2, weight_decay=1e-2)
    for _ in range(5):
        opt.zero_grad()
        x = torch.randn(8, d_in)
        loss = (adapter(x) - torch.randn(8, d_out)).pow(2).mean()
        loss.backward()
        opt.step()
        project_post_adamw_adapters(model, ["0"])
        overlap = float((adapter.lora_A.detach().float() @ u_top).abs().max().item())
        assert overlap < 1e-5
