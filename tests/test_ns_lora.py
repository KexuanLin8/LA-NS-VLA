import math
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from ns_vla import (
    NSLoRALinear,
    StreamingCovarianceCollector,
    attention_entropy,
    build_projector_factor,
    compute_layerwise_lambdas,
    compute_spectral_factors,
    inject_ns_lora,
    linear_cka,
    load_calibration,
    measure_rms_drift,
    merge_ns_lora,
    save_calibration,
)


@pytest.fixture
def spectrum() -> tuple[Tensor, Tensor, Tensor]:
    generator = torch.Generator().manual_seed(42)
    U, _ = torch.linalg.qr(torch.randn(8, 8, generator=generator, dtype=torch.float64))
    sigma = torch.logspace(1, -1, 8, dtype=torch.float64)
    half_tokens = U * (sigma * len(sigma)).sqrt()
    K0 = torch.cat((half_tokens, -half_tokens), dim=1)
    return U, sigma, K0


def test_full_projector_matches_dense(spectrum: tuple[Tensor, Tensor, Tensor]) -> None:
    U, sigma, _ = spectrum
    identity = torch.eye(len(sigma), dtype=U.dtype)
    for lam in (0.001, 0.1, 1.0, 10.0):
        V = build_projector_factor(U, sigma, lam)
        expected = (U * (lam / (sigma + lam))) @ U.T
        torch.testing.assert_close(identity - V @ V.T, expected, atol=1e-13, rtol=1e-12)

    V = build_projector_factor(U, sigma, 0.0, mode="hard", hard_rank=3)
    torch.testing.assert_close(V, U[:, :3])
    torch.testing.assert_close((identity - V @ V.T) @ V, torch.zeros_like(V))


def test_rms_bound_and_monotonic_drift(spectrum: tuple[Tensor, Tensor, Tensor]) -> None:
    U, sigma, K0 = spectrum
    generator = torch.Generator().manual_seed(12)
    A = torch.randn(3, len(sigma), generator=generator, dtype=U.dtype)
    B = torch.randn(5, 3, generator=generator, dtype=U.dtype)
    previous = math.inf
    for lam in (10.0, 1.0, 0.1, 0.01, 0.001):
        V = build_projector_factor(U, sigma, lam)
        delta = B @ (A - (A @ V) @ V.T)
        drift, bound = measure_rms_drift(delta, K0, lam, B @ A)
        assert drift == pytest.approx(measure_rms_drift(delta, K0))
        assert bound == pytest.approx(math.sqrt(lam) * (B @ A).norm().item() / 2)
        assert 0 < drift <= bound
        assert drift < previous
        previous = drift

    # Drift in a fully omitted eigendirection is independent of lambda.
    delta = U[:, -1].unsqueeze(0)
    V = build_projector_factor(U[:, :-1], sigma[:-1], 0.001)
    drift, bound = measure_rms_drift(delta - (delta @ V) @ V.T, K0, 0.001, delta)
    assert drift == pytest.approx(sigma[-1].sqrt().item())
    assert drift > bound


def test_adamw_preserves_bound(spectrum: tuple[Tensor, Tensor, Tensor]) -> None:
    U, sigma, K0 = spectrum
    lam = 0.002
    base = nn.Linear(len(sigma), 5, dtype=U.dtype)
    control_base = nn.Linear(len(sigma), 5, dtype=U.dtype)
    control_base.load_state_dict(base.state_dict())
    projected = NSLoRALinear(base, r=3, alpha=6, V_k=build_projector_factor(U, sigma, lam))
    control = NSLoRALinear(control_base, r=3, alpha=6)
    with torch.no_grad():
        control.lora_A.copy_(projected.lora_A)
    factor_before = projected.V_k.clone()
    weight_before = base.weight.detach().clone()
    optimizer = torch.optim.AdamW(
        (p for layer in (projected, control) for p in layer.parameters() if p.requires_grad),
        lr=0.03,
        betas=(0.8, 0.95),
        weight_decay=0.1,
    )
    generator = torch.Generator().manual_seed(5)
    inputs = torch.randn(32, len(sigma), generator=generator, dtype=U.dtype)
    target = torch.randn(32, base.out_features, generator=generator, dtype=U.dtype)
    for _ in range(20):
        optimizer.zero_grad()
        loss = sum((layer(inputs) - target).square().mean() for layer in (projected, control))
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            drift, bound = measure_rms_drift(
                projected.delta_weight(), K0, lam, (projected.lora_B @ projected.lora_A) * projected.scaling
            )
            control_drift, control_bound = measure_rms_drift(
                control.delta_weight(), K0, lam, (control.lora_B @ control.lora_A) * control.scaling
            )
        assert 0 < drift < bound
        assert control_drift > control_bound
    assert base.weight.grad is None and base.bias.grad is None
    assert torch.equal(base.weight, weight_before)
    assert torch.equal(projected.V_k, factor_before)


@pytest.mark.parametrize("bias", (True, False))
def test_merge_equivalence(bias: bool, spectrum: tuple[Tensor, Tensor, Tensor]) -> None:
    U, sigma, _ = spectrum
    base = nn.Linear(len(sigma), 5, bias=bias, dtype=U.dtype)
    adapted = NSLoRALinear(base, r=3, alpha=6, dropout=0.2, V_k=build_projector_factor(U, sigma, 0.2)).eval()
    x = torch.randn(2, 4, len(sigma), dtype=U.dtype)
    torch.testing.assert_close(adapted(x), base(x))
    with torch.no_grad():
        adapted.lora_B.normal_()
    merged = adapted.to_merged_linear()
    assert type(merged) is nn.Linear
    assert (merged.bias is not None) == bias
    assert not merged.training
    torch.testing.assert_close(adapted(x), merged(x), atol=1e-12, rtol=1e-12)


class ToyBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.o_proj(self.q_proj(input=x).tanh() * self.v_proj(x))


def test_streaming_covariance_with_mask_and_prefix() -> None:
    model = nn.ModuleDict({"vlm": ToyBlock(4), "vlm_aux": ToyBlock(4)})
    generator = torch.Generator().manual_seed(7)
    batch = torch.randn(2, 3, 4, generator=generator)
    next_batch = torch.randn(3, 4, generator=generator)
    last_batch = torch.randn(2, 4, generator=generator)
    mask = torch.tensor([[1, 0, 1], [0, 1, 0]])
    next_mask = torch.tensor([[False], [True], [True]])

    with StreamingCovarianceCollector(model, ("q_proj", "v_proj"), module_prefix="vlm") as collector:
        collector.set_attention_mask(torch.zeros_like(mask))
        model["vlm"](batch)
        assert collector.get_covariances() == {}
        collector.set_attention_mask(mask)
        with torch.inference_mode():
            model["vlm"](batch)
        model["vlm_aux"](batch)
        collector.set_attention_mask(next_mask)
        model["vlm"](next_batch)
        collector.set_attention_mask(None)
        model["vlm"](last_batch)
    model["vlm"](last_batch)
    collector.remove()

    K0 = torch.cat((batch[mask.bool()], next_batch[next_mask.flatten()], last_batch)).double().T
    covariances = collector.get_covariances()
    assert set(covariances) == {"vlm.q_proj", "vlm.v_proj"}
    assert collector.token_counts == dict.fromkeys(covariances, K0.shape[1])
    for covariance in covariances.values():
        torch.testing.assert_close(covariance, K0 @ K0.T / K0.shape[1], atol=1e-14, rtol=1e-14)
        assert torch.equal(covariance, covariance.T)

    with StreamingCovarianceCollector(model, ("q_proj",), "vlm", max_tokens_per_layer=2) as capped:
        capped.set_attention_mask(mask)
        model["vlm"](batch)
        model["vlm"](batch)
    first_tokens = batch[mask.bool()][:2].double()
    torch.testing.assert_close(capped.get_covariances()["vlm.q_proj"], first_tokens.T @ first_tokens / 2)


def test_spectral_stats_and_checkpoint(tmp_path: Path) -> None:
    eigenvalues = torch.tensor([9.0, 4.0, 1.0, -1e-12], dtype=torch.float64)
    factors = compute_spectral_factors({"proj": eigenvalues.diag(), "zero": torch.zeros(2, 2)}, top_k=2)
    stats = factors["proj"]
    torch.testing.assert_close(stats["eigenvalues"], eigenvalues[:2])
    assert stats["U_k"].shape == (4, 2) and stats["U_k"].dtype == torch.float32
    probabilities = eigenvalues[:3] / 14
    assert stats["d_in"] == 4
    assert stats["trace"] == pytest.approx(14)
    assert stats["effective_rank"] == pytest.approx((-probabilities.dot(probabilities.log())).exp().item())
    assert stats["explained_variance_ratio"] == pytest.approx(13 / 14)
    assert stats["max_eig"] == 9 and stats["min_top_k_eig"] == 4
    assert factors["zero"]["effective_rank"] == factors["zero"]["explained_variance_ratio"] == 0

    path = tmp_path / "calibration.pt"
    save_calibration(path, factors, {"n_tokens": 24})
    loaded, metadata = load_calibration(path)
    assert metadata == {"n_tokens": 24}
    assert loaded.keys() == factors.keys()
    torch.testing.assert_close(loaded, factors)


def test_inject_and_merge_transformer() -> None:
    model = nn.Sequential(ToyBlock(6), ToyBlock(6)).eval()
    targets = ("q_proj", "v_proj")
    x = torch.randn(2, 4, 6)
    with StreamingCovarianceCollector(model, targets) as collector:
        original_output = model(x)
    factors = compute_spectral_factors(collector.get_covariances(), top_k=4)
    lambdas = compute_layerwise_lambdas(factors)
    summary = inject_ns_lora(model, targets, r=2, spectral_factors=factors, lambda_map=lambdas)
    assert summary == {
        "injected_modules": ["0.q_proj", "0.v_proj", "1.q_proj", "1.v_proj"],
        "trainable_params": 4 * (2 * 6 + 6 * 2),
        "projector_memory_mb": 4 * 6 * 4 * 4 / 1024**2,
    }
    torch.testing.assert_close(model(x), original_output)
    for name in summary["injected_modules"]:
        layer = model.get_submodule(name)
        assert isinstance(layer, NSLoRALinear) and not layer.training
        assert not any(p.requires_grad for p in layer.base_layer.parameters())
        with torch.no_grad():
            layer.lora_B.normal_(std=0.1)
    assert model[0].o_proj.weight.requires_grad
    adapted_output = model(x)
    assert merge_ns_lora(model) == 4
    assert merge_ns_lora(model) == 0
    assert all(type(model.get_submodule(name)) is nn.Linear for name in summary["injected_modules"])
    torch.testing.assert_close(model(x), adapted_output)

    standard = inject_ns_lora(model, targets, r=2, module_prefix="0")
    assert standard["injected_modules"] == ["0.q_proj", "0.v_proj"]
    assert standard["projector_memory_mb"] == 0
    assert model[0].q_proj.V_k is None


def test_diagnostics() -> None:
    X = torch.tensor([1.0, -1.0, 1.0, -1.0]).unsqueeze(1)
    Y = torch.tensor([1.0, 1.0, -1.0, -1.0]).unsqueeze(1)
    assert linear_cka(X, X) == 1.0
    assert linear_cka(X, Y) == 0.0
    assert linear_cka(X, torch.ones_like(X)) == 0.0
    assert linear_cka(X.repeat(1, 8), 3 * X + 7) == pytest.approx(1.0)
    attention = torch.tensor([[[[0.5, 0.5], [1.0, 0.0]]]])
    assert attention_entropy(attention) == pytest.approx(math.log(2) / 2)


def test_layerwise_lambdas() -> None:
    names = [f"vlm.layers.{i}.q_proj" for i in (8, 0, 4)]
    stats = {name: {"effective_rank": 4.0} for name in names}
    late, early, middle = names
    neutral = compute_layerwise_lambdas(stats)
    high_sensitivity = compute_layerwise_lambdas(stats, grad_sensitivities={late: 1, early: 1, middle: 4})
    assert neutral[middle] < neutral[early] < neutral[late]
    assert high_sensitivity[middle] < neutral[middle]
    stats[early]["effective_rank"] = 16.0
    assert compute_layerwise_lambdas(stats)[early] < neutral[early]

    base = 0.2
    bounded = compute_layerwise_lambdas(stats, base_lambda=base, min_scale=0.8, max_scale=1.2)
    assert all(0.8 * base <= value <= 1.2 * base for value in bounded.values())
    assert bounded[middle] == 0.8 * base and bounded[late] == 1.2 * base
    assert compute_layerwise_lambdas(stats, base_lambda=base, mode="uniform") == dict.fromkeys(names, base)
