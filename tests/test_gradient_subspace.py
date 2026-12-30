from __future__ import annotations

import json
import sys
from types import ModuleType

import pytest
import torch
from torch import nn

from ns_vla.projector import save_calibration
from scripts import analyze_gradient_subspace as diagnostic


def test_gradient_in_vlm_null_space():
    basis = torch.eye(3)[:, :2]
    grad = torch.tensor([[0.0, 0.0, 3.0], [0.0, 0.0, -4.0]])
    metrics = diagnostic.analyze_gradient_alignment(grad, basis, torch.tensor([9.0, 1.0]), 0.1, 1.0, 10.0)
    assert metrics["rho_vlm"] == 0.0
    assert metrics["rho_vlm_top_eff_rank"] == 0.0
    assert metrics["eta_soft"] == 1.0
    assert metrics["cosine"] == 1.0
    assert metrics["grad_fro_norm"] == 5.0


def test_gradient_in_leading_vlm_direction():
    basis = torch.eye(3)[:, :2]
    grad = torch.tensor([[2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    lam, sigma_1 = 0.5, 9.0
    metrics = diagnostic.analyze_gradient_alignment(grad, basis, torch.tensor([sigma_1, 1.0]), lam, 1.0, 10.0)
    assert metrics["rho_vlm"] == 1.0
    assert metrics["rho_vlm_top_eff_rank"] == 1.0
    assert metrics["eta_soft"] == pytest.approx(lam / (sigma_1 + lam))
    assert metrics["cosine"] == pytest.approx(1.0)


@pytest.mark.parametrize("lam", [0.0, 0.05, 5.0])
def test_soft_projector_matches_dense_formula_and_cosine_bound(lam):
    rng = torch.Generator().manual_seed(7)
    basis = torch.linalg.qr(torch.randn(6, 4, generator=rng, dtype=torch.float64)).Q
    grad = torch.randn(3, 6, generator=rng, dtype=torch.float64)
    spectrum = torch.tensor([5.0, 2.0, 1.0, 0.5], dtype=torch.float64)
    metrics = diagnostic.analyze_gradient_alignment(grad, basis, spectrum, lam, 2.6, 9.0, energy_threshold=0.75)
    projected = grad @ (torch.eye(6) - (basis * (spectrum / (spectrum + lam))) @ basis.T)
    norm = grad.norm()
    assert metrics["energy_rank"] == 2
    assert metrics["projector_rank"] == 4
    assert metrics["effective_rank_used"] == 3
    assert metrics["rho_vlm"] == pytest.approx(((grad @ basis[:, :2]).norm() / norm).square().item())
    assert metrics["rho_vlm_top_eff_rank"] == pytest.approx(((grad @ basis[:, :3]).norm() / norm).square().item())
    assert metrics["eta_soft"] == pytest.approx((projected.norm() / norm).item())
    assert metrics["cosine"] == pytest.approx(((grad * projected).sum() / (norm * projected.norm())).item())
    assert metrics["cosine"] >= metrics["eta_soft"] - 1e-12


def test_truncated_factors_report_full_trace_coverage_and_clip_effective_rank():
    metrics = diagnostic.analyze_gradient_alignment(
        torch.tensor([[0.0, 1.0, 0.0]]), torch.eye(3)[:, :2], torch.tensor([8.0, 1.0]), 0.2, 3.0, 10.0,
    )
    assert metrics["energy_rank"] == metrics["effective_rank_used"] == 2
    assert metrics["activation_energy_fraction"] == pytest.approx(0.9)
    assert not metrics["energy_threshold_met"]
    assert metrics["rho_vlm"] == metrics["rho_vlm_top_eff_rank"] == 1.0


def test_undefined_ratios_for_zero_or_annihilated_gradients():
    basis, spectrum = torch.eye(2), torch.tensor([9.0, 1.0])
    zero = diagnostic.analyze_gradient_alignment(torch.zeros(1, 2), basis, spectrum, 0.05, 1.0, 10.0)
    assert zero["grad_fro_norm"] == 0.0
    assert all(zero[metric] is None for metric in diagnostic.METRICS if metric != "grad_fro_norm")

    annihilated = diagnostic.analyze_gradient_alignment(
        torch.tensor([[1.0, 0.0]]), basis, spectrum, 0.0, 1.0, 10.0,
    )
    assert annihilated["eta_soft"] == 0.0
    assert annihilated["cosine"] is None


def test_aggregation_by_block_and_projection():
    def entry(value, norm):
        return {metric: norm if metric == "grad_fro_norm" else value for metric in diagnostic.METRICS}

    report = diagnostic.aggregate_layer_metrics({
        "model.layers.10.self_attn.q_proj": entry(0.8, 8.0),
        "model.layers.2.self_attn.q_proj": entry(0.4, 4.0),
        "model.layers.2.mlp.up_proj": entry(0.6, 6.0),
        "model.layers.10.mlp.up_proj": entry(None, 0.0),
    })
    assert list(report["per_block"]) == ["L2", "L10"]
    assert report["per_block"]["L2"]["eta_soft"] == pytest.approx(0.5)
    assert report["per_block"]["L10"]["grad_fro_norm"] == pytest.approx(4.0)
    assert report["per_projection"]["q"]["rho_vlm"] == pytest.approx(0.6)
    assert report["per_projection"]["up"]["cosine"] == pytest.approx(0.6)
    assert report["overall"]["eta_soft"] == pytest.approx(0.6)
    assert report["overall"]["num_layers"] == 4
    assert report["overall"]["num_nonzero_gradients"] == report["overall"]["num_defined_cosines"] == 3


def test_batch_gradient_mean_includes_disconnected_batches_and_uses_signed_gradients():
    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.target = nn.Linear(2, 1, bias=False)
            self.unused = nn.Linear(2, 1, bias=False)
            self.expert = nn.Linear(1, 1, bias=False)
            self.expert.weight.data.fill_(2.0)

        def forward(self, batch):
            if batch is None:
                return torch.zeros(()), {}
            return self.expert(self.target(batch)).mean(), {}

    policy = Policy()
    weights = {"target": policy.target.weight, "unused": policy.unused.weight}
    grads, connected = diagnostic.collect_action_gradients(
        policy, weights, [torch.tensor([[4.0, 1.0]]), None, torch.tensor([[-1.0, 2.0]])],
        lambda batch: batch, 3, torch.device("cpu"), use_bf16=False,
    )
    torch.testing.assert_close(grads["target"], torch.tensor([[2.0, 2.0]]))
    assert connected == {"target": 2, "unused": 0}
    assert "unused" not in grads
    assert not policy.expert.weight.requires_grad
    assert all(weight.grad is None for weight in weights.values())


@pytest.mark.parametrize("arch", ["smolvla", "pi05"])
def test_cli_writes_report_for_each_architecture(arch, tmp_path, monkeypatch):
    prefix = diagnostic.DECODER_PREFIXES[arch]
    q_name = f"{prefix}.0.self_attn.q_proj"
    v_name = f"{prefix}.0.self_attn.v_proj"

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            parent = self
            for part in prefix.split(".")[:-1]:
                child = nn.Module()
                parent.add_module(part, child)
                parent = child
            block = nn.Module()
            block.self_attn = nn.Module()
            block.self_attn.q_proj = nn.Linear(3, 1, bias=False)
            block.self_attn.v_proj = nn.Linear(3, 1, bias=False)
            parent.layers = nn.ModuleList([block])

        def forward(self, batch):
            return self.get_submodule(q_name)(batch["input"]).mean(), {}

    calibration_prefix = "custom.layers" if arch == "smolvla" else prefix
    entries = {
        name.replace(prefix, calibration_prefix): {
            "d_in": 3, "trace": 10.0, "effective_rank": 1.0,
            "U_k": torch.eye(3)[:, :2], "eigenvalues": torch.tensor([9.0, 1.0]),
        }
        for name in (q_name, v_name)
    }
    calibration = tmp_path / "calibration.pt"
    save_calibration(calibration, entries, {"key_prefix": calibration_prefix})
    output = tmp_path / "analysis" / "report.json"

    rename_map = {"wrist": "input"}
    dataset = [{"wrist": torch.tensor([2.0, 0.0, 0.0])}] * 4

    def rename(batch, mapping):
        return {mapping.get(key, key): value for key, value in batch.items()}

    def load_training_components(args, device, **kwargs):
        assert args.pretrained_policy == diagnostic.POLICY_DEFAULTS[arch]
        assert args.rename_map == rename_map and device.type == "cpu"
        if arch == "pi05":
            assert args.tokenizer_name == "custom-tokenizer"
            assert kwargs == {"use_bf16": False}
            return Policy(), dataset, lambda batch: rename(batch, args.rename_map), None
        assert not kwargs
        return Policy(), dataset, lambda batch: batch, None

    if arch == "pi05":
        monkeypatch.setattr(diagnostic.train_pi05_nsvla, "load_training_components", load_training_components)
        arch_args = ["--arch", arch, "--tokenizer-name", "custom-tokenizer"]
    else:
        monkeypatch.setattr(diagnostic.train_smolvla_nsvla, "load_training_components", load_training_components)
        rename_module = ModuleType("lerobot.processor.rename_processor")
        rename_module.rename_batch_keys = rename
        monkeypatch.setitem(sys.modules, rename_module.__name__, rename_module)
        arch_args = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    diagnostic.main([
        *arch_args, "--calibration-path", str(calibration), "--output-json", str(output),
        "--num-batches", "2", "--batch-size", "2", "--rename-map", json.dumps(rename_map),
    ])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["arch"] == arch
    assert report["dataset_repo_id"] == "lerobot/libero_spatial_image"
    q_metrics = report["layers"][q_name]
    assert q_metrics["grad_fro_norm"] == 2.0
    assert q_metrics["rho_vlm"] == 1.0
    assert q_metrics["lambda"] == pytest.approx(0.05 * 10.0 / 3)
    assert q_metrics["eta_soft"] == pytest.approx(q_metrics["lambda"] / (9.0 + q_metrics["lambda"]))
    assert q_metrics["gradient_batches"] == 2
    assert report["layers"][v_name]["gradient_batches"] == 0
    assert report["per_projection"]["v"]["eta_soft"] is None
    assert report["per_block"]["L0"]["num_layers"] == 2
    assert report["overall"]["num_nonzero_gradients"] == 1
