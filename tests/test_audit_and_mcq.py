"""Unit tests for weight-update spectral audit and Cauldron MCQ answer parsing."""

from __future__ import annotations

import math

import torch

from scripts.audit_weight_update_spectrum import adaptive_rank, audit_checkpoint
from scripts.eval_cauldron_mcq import extract_mcq_letter


def test_extract_mcq_letter_variants() -> None:
    assert extract_mcq_letter("Answer: B") == "B"
    assert extract_mcq_letter("answer: A") == "A"
    assert extract_mcq_letter("(C)") == "C"
    assert extract_mcq_letter("D.") == "D"
    assert extract_mcq_letter("D") == "D"
    assert extract_mcq_letter("Answer: E") is None
    assert extract_mcq_letter("Yes.") is None
    assert extract_mcq_letter(None) is None


def test_audit_checkpoint_exact_spectral_decomposition() -> None:
    # Construct a 12-dim orthonormal eigenbasis with known eigenvalues:
    # top-2 modes carry 95%+ of trace; mode 3..6 are the calibrated tail; modes 7..12 are complement.
    d_in, d_out, k_max = 12, 8, 6
    gen = torch.Generator().manual_seed(0)
    Q, _ = torch.linalg.qr(torch.randn((d_in, d_in), generator=gen, dtype=torch.float64))
    U_k = Q[:, :k_max].float()
    eigs = torch.tensor([100.0, 90.0, 4.0, 3.0, 2.0, 1.0], dtype=torch.float32)  # sum=200
    trace = 200.0

    # min_rank=2 so k_l should be 2 (190 / 200 = 0.95)
    assert adaptive_rank(eigs, trace, 0.95, min_rank=2) == 2

    # Build Delta W purely in the tail (mode index 2, eig=4.0) with norm 3.0
    v_tail = Q[:, 2].float()
    dw = torch.zeros((d_out, d_in), dtype=torch.float32)
    dw[0] = 3.0 * v_tail

    base_state = {"0.self_attn.q_proj.weight": torch.zeros((d_out, d_in))}
    cand_state = {"0.self_attn.q_proj.weight": dw}
    cal = {"0.self_attn.q_proj": {"U_k": U_k, "eigenvalues": eigs, "trace": trace}}

    res = audit_checkpoint(base_state, cand_state, cal, energy_threshold=0.95, min_rank=2, device=torch.device("cpu"))
    assert math.isclose(res["e_tot"], 9.0, rel_tol=1e-4)
    assert res["e_top"] < 1e-5
    assert math.isclose(res["e_tail"], 9.0, rel_tol=1e-4)
    assert res["e_comp"] < 1e-5
    assert res["d_top"] < 1e-4
    # D_tail = sigma_3 * ||dw u_3||^2 = 4.0 * 9.0 = 36.0
    assert math.isclose(res["d_tail"], 36.0, rel_tol=1e-4)
    assert math.isclose(res["d_tail_frac_of_cal"], 1.0, rel_tol=1e-4)
