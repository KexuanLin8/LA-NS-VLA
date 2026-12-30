from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn

from ns_vla import NSLoRALinear, compute_spectral_factors, load_calibration, measure_rms_drift, save_calibration
from scripts.train_smolvla_nsvla import (
    ARMS,
    POLICY_LAYER_PREFIX,
    TARGET_SUFFIXES,
    configure_smolvla_arm,
    initialize_inflora_adapters,
    save_merged_checkpoint,
)


WIDTH = 4
VLM_PREFIX = "model.vlm_with_expert.vlm."


class MockDecoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for suffix in TARGET_SUFFIXES:
            self.add_module(suffix, nn.Linear(WIDTH, WIDTH))

    def forward(self, x: Tensor) -> Tensor:
        # SmolVLA's manual attention uses the weight dtype before calling the module.
        outputs = [proj(x.to(proj.weight.dtype)).tanh() for proj in self.children()]
        return x + torch.stack(outputs).mean(dim=0)


class MockVLMWithExpert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.freeze_vision_encoder = False
        self.train_expert_only = False
        self.vlm = nn.Module()
        self.vlm.model = nn.Module()
        self.vlm.model.vision_model = nn.Sequential(nn.Linear(WIDTH, WIDTH))
        self.vlm.model.text_model = nn.Module()
        self.vlm.model.text_model.layers = nn.Sequential(*(MockDecoderLayer() for _ in range(16)))
        self.vlm.model.connector = nn.Linear(WIDTH, WIDTH)
        self.lm_expert = nn.ModuleDict({"q_proj": nn.Linear(WIDTH, WIDTH)})

    def set_requires_grad(self) -> None:
        if self.freeze_vision_encoder:
            self.vlm.model.vision_model.eval().requires_grad_(False)
        if self.train_expert_only:
            self.vlm.eval().requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        vlm = self.vlm.model
        x = vlm.connector(vlm.vision_model(x))
        return self.lm_expert["q_proj"](vlm.text_model.layers(x))


class MockSmolVLA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(freeze_vision_encoder=False, train_expert_only=False, load_vlm_weights=True)
        self.model = nn.Module()
        self.model.vlm_with_expert = MockVLMWithExpert()
        self.model.state_proj = nn.Linear(WIDTH, WIDTH)
        self.model.action_in_proj = nn.Linear(WIDTH, WIDTH)
        self.model.action_out_proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x: Tensor) -> Tensor:
        x = self.model.state_proj(x) + self.model.action_in_proj(x)
        return self.model.action_out_proj(self.model.vlm_with_expert(x))

    def save_pretrained(self, path: Path) -> None:
        assert not self.training
        assert not self.config.load_vlm_weights
        assert not any(isinstance(module, NSLoRALinear) for module in self.modules())
        torch.save(self.state_dict(), path / "model.pt")


class MockProcessor:
    def save_pretrained(self, path: Path, *, config_filename: str) -> None:
        (path / config_filename).write_text("{}", encoding="utf-8")


@pytest.fixture
def calibration(tmp_path: Path) -> tuple[Path, Tensor]:
    eigenvalues = torch.tensor([4.0, 3.0, 2.0, 1.0], dtype=torch.float64)
    directions = torch.diag((eigenvalues * WIDTH).sqrt())
    tokens = torch.cat([directions, -directions], dim=1)
    base_factors = compute_spectral_factors({"proj": eigenvalues.diag()}, top_k=WIDTH)["proj"]
    path = tmp_path / "calibration.pt"
    save_calibration(path, {
        f"{POLICY_LAYER_PREFIX}.{index}.{suffix}": base_factors
        for index in range(16) for suffix in TARGET_SUFFIXES
    })
    return path, tokens


@pytest.mark.parametrize("arm", ARMS)
def test_configure_smolvla_arm_isolates_trainable_parameters(arm: str, calibration) -> None:
    policy = MockSmolVLA()
    expected_expert = {name for name, _ in policy.named_parameters() if not name.startswith(VLM_PREFIX)}
    targets = {f"{POLICY_LAYER_PREFIX}.{index}.{suffix}" for index in range(16) for suffix in TARGET_SUFFIXES}
    lora_names = {f"{target}.{factor}" for target in targets for factor in ("lora_A", "lora_B")}

    summary = configure_smolvla_arm(policy, arm, calibration_path=calibration[0], lora_r=2, lora_dropout=0.1)
    adapter_names = {name for name, module in policy.named_modules() if isinstance(module, NSLoRALinear)}
    assert set(summary["injected_modules"]) == adapter_names == (set() if arm == "frozen_vlm" else targets)
    expected_trainable = expected_expert | (set() if arm == "frozen_vlm" else lora_names)
    assert {name for name, p in policy.named_parameters() if p.requires_grad} == expected_trainable

    expert = policy.model.vlm_with_expert
    assert policy.config.freeze_vision_encoder and expert.freeze_vision_encoder
    assert policy.config.train_expert_only and expert.train_expert_only
    assert not expert.vlm.training and not expert.vlm.model.vision_model.training
    for name in adapter_names:
        adapter = policy.get_submodule(name)
        assert adapter.weight is adapter.base_layer.weight
        assert (adapter.V_k is not None) == (arm == "ns_lora")
        assert adapter.lora_dropout.training


def test_grad_decay_scales_only_adapter_gradients() -> None:
    torch.manual_seed(42)
    control = MockSmolVLA().double()
    decay = MockSmolVLA().double()
    configure_smolvla_arm(control, "standard_lora", lora_r=2)
    scale = 0.3
    configure_smolvla_arm(decay, "grad_decay", lora_r=2, vlm_grad_scale=scale)
    with torch.no_grad():
        for module in control.modules():
            if isinstance(module, NSLoRALinear):
                module.lora_B.normal_(std=0.1)  # Exercise lora_A's gradient as well.
    decay.load_state_dict(control.state_dict(), strict=True)
    x = torch.randn(5, WIDTH, dtype=torch.float64)
    for policy in (control, decay):
        policy(x).square().mean().backward()

    for (name, baseline), (_, scaled) in zip(control.named_parameters(), decay.named_parameters(), strict=True):
        if not baseline.requires_grad:
            assert baseline.grad is None and scaled.grad is None
            continue
        assert baseline.grad is not None and baseline.grad.abs().max() > 0
        multiplier = scale if name.endswith((".lora_A", ".lora_B")) else 1.0
        torch.testing.assert_close(scaled.grad, baseline.grad * multiplier)


def test_ns_lora_adamw_step_preserves_theorem_one_bound(calibration) -> None:
    path, tokens = calibration
    torch.manual_seed(42)
    policy = MockSmolVLA().double()
    lam = 0.05
    configure_smolvla_arm(policy, "ns_lora", calibration_path=path, lambda_mode="uniform", lambda_base=lam, lora_r=2)
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=0.01, weight_decay=0.1)
    policy(torch.randn(5, WIDTH, dtype=torch.float64)).square().mean().backward()
    optimizer.step()

    for adapter in (module for module in policy.modules() if isinstance(module, NSLoRALinear)):
        unprojected = (adapter.lora_B @ adapter.lora_A) * adapter.scaling
        drift, bound = measure_rms_drift(adapter.delta_weight(), tokens, lam, unprojected)
        assert 0 < drift <= bound


def test_export_merges_copy_and_preserves_live_adapters(tmp_path: Path, calibration) -> None:
    torch.manual_seed(42)
    policy = MockSmolVLA().double()
    configure_smolvla_arm(policy, "ns_lora", calibration_path=calibration[0], lora_r=2)
    adapters = {name: module for name, module in policy.named_modules() if isinstance(module, NSLoRALinear)}
    with torch.no_grad():
        for adapter in adapters.values():
            adapter.lora_B.normal_(std=0.1)
        x = torch.randn(5, WIDTH, dtype=torch.float64)
        expected = policy(x)
    params = {name: id(param) for name, param in policy.named_parameters()}
    rng_state = torch.random.get_rng_state()

    merged_path = save_merged_checkpoint(policy, MockProcessor(), MockProcessor(), tmp_path / "step_000001")
    assert merged_path == tmp_path / "step_000001" / "merged_policy"
    assert (merged_path / "policy_preprocessor.json").is_file()
    assert (merged_path / "policy_postprocessor.json").is_file()
    assert policy.training
    assert policy.config.load_vlm_weights
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    assert all(policy.get_submodule(name) is adapter for name, adapter in adapters.items())
    assert {name: id(param) for name, param in policy.named_parameters()} == params

    merged = MockSmolVLA().double()
    merged.load_state_dict(torch.load(merged_path / "model.pt", weights_only=True), strict=True)
    assert all(type(merged.get_submodule(name)) is nn.Linear for name in adapters)
    torch.testing.assert_close(merged(x), expected)
    torch.testing.assert_close(policy(x), expected)


def test_lora_null_freezes_a_in_null_space(calibration) -> None:
    path, _ = calibration
    torch.manual_seed(42)
    policy = MockSmolVLA().double()
    summary = configure_smolvla_arm(
        policy, "lora_null", calibration_path=path, hard_rank=2, lora_r=2,
    )
    assert summary["injected_modules"]
    factors, _ = load_calibration(path)
    for name in summary["injected_modules"]:
        adapter = policy.get_submodule(name)
        assert adapter.V_k is None
        assert not adapter.lora_A.requires_grad
        assert adapter.lora_B.requires_grad
        u_top = factors[name]["U_k"][:, :2].double()
        overlap = (adapter.lora_A.data @ u_top).abs().max().item()
        assert overlap < 1e-6


def test_grad_proj_projects_lora_a_gradient(calibration) -> None:
    path, _ = calibration
    torch.manual_seed(42)
    policy = MockSmolVLA().double()
    summary = configure_smolvla_arm(
        policy, "grad_proj", calibration_path=path, lambda_mode="uniform",
        lambda_base=0.05, lambda_scale_mode="absolute", projector_mode="hard", hard_rank=2, lora_r=2,
    )
    for name in summary["injected_modules"]:
        adapter = policy.get_submodule(name)
        assert adapter.V_k is None
        with torch.no_grad():
            adapter.lora_B.normal_(std=0.1)
    policy(torch.randn(5, WIDTH, dtype=torch.float64)).square().mean().backward()
    factors, _ = load_calibration(path)
    for name in summary["injected_modules"]:
        adapter = policy.get_submodule(name)
        u_top = factors[name]["U_k"][:, :2].double()
        grad_overlap = (adapter.lora_A.grad @ u_top).abs().max().item()
        assert grad_overlap < 1e-5


def test_full_ft_unfreezes_pre_frozen_vlm_text_decoder() -> None:
    policy = MockSmolVLA().double()
    expert = policy.model.vlm_with_expert
    # Simulate SmolVLAPolicy.from_pretrained(train_expert_only=True) freezing all VLM params.
    expert.train_expert_only = True
    expert.freeze_vision_encoder = True
    expert.set_requires_grad()
    assert all(not p.requires_grad for p in expert.vlm.parameters())

    summary = configure_smolvla_arm(policy, "full_ft")
    assert summary["injected_modules"] == []
    assert summary["trainable_params"] > 0
    assert not policy.config.train_expert_only
    assert all(p.requires_grad for p in expert.vlm.model.text_model.parameters())
    assert all(not p.requires_grad for p in expert.vlm.model.vision_model.parameters())
    assert expert.vlm.training
    assert not expert.vlm.model.vision_model.training


def test_random_subspace_matches_rank_and_spectrum_but_rotates_basis(calibration) -> None:
    path, _ = calibration
    sem = MockSmolVLA().double()
    rnd = MockSmolVLA().double()
    configure_smolvla_arm(
        sem, "ns_lora", calibration_path=path, lambda_mode="adaptive",
        lambda_base=0.05, lambda_scale_mode="mean_eig", projector_mode="soft", hard_rank=2, lora_r=2, seed=42,
    )
    configure_smolvla_arm(
        rnd, "random_subspace", calibration_path=path, lambda_mode="adaptive",
        lambda_base=0.05, lambda_scale_mode="mean_eig", projector_mode="soft", hard_rank=2, lora_r=2, seed=42,
    )
    differences = 0
    for (name, m_sem), (_, m_rnd) in zip(sem.named_modules(), rnd.named_modules(), strict=True):
        if isinstance(m_sem, NSLoRALinear):
            assert isinstance(m_rnd, NSLoRALinear)
            assert m_sem.V_k is not None and m_rnd.V_k is not None
            assert m_sem.V_k.shape == m_rnd.V_k.shape
            sv_sem = torch.linalg.svdvals(m_sem.V_k.double())
            sv_rnd = torch.linalg.svdvals(m_rnd.V_k.double())
            torch.testing.assert_close(sv_rnd, sv_sem, rtol=1e-5, atol=1e-5)
            if not torch.allclose(m_sem.V_k, m_rnd.V_k, atol=1e-2):
                differences += 1
    assert differences > 0


def test_inflora_initializes_frozen_a_strictly_in_null_space_from_new_cov(calibration) -> None:
    path, _ = calibration
    torch.manual_seed(42)
    policy = MockSmolVLA().double()
    summary = configure_smolvla_arm(
        policy, "inflora", calibration_path=path, hard_rank=2, lora_r=2,
    )
    factors, _ = load_calibration(path)
    stats = initialize_inflora_adapters(
        policy,
        summary["injected_modules"],
        factors,
        lambda: policy(torch.randn(6, WIDTH, dtype=torch.float64)),
        num_batches=3,
        hard_rank=2,
        energy_threshold=None,
    )
    assert stats["inflora_layers_from_cov"] == len(summary["injected_modules"])
    assert stats["inflora_max_vlm_overlap"] < 1e-6
    for name in summary["injected_modules"]:
        adapter = policy.get_submodule(name)
        assert adapter.V_k is None
        assert not adapter.lora_A.requires_grad
        assert adapter.lora_B.requires_grad
        u_top = factors[name]["U_k"][:, :2].double()
        assert (adapter.lora_A.data @ u_top).abs().max().item() < 1e-6
