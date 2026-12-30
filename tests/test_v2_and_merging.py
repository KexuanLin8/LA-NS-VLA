import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ns_vla.ns_lora import inject_ns_lora
from ns_vla.projector import build_projector_factor, compute_layerwise_lambdas
from scripts import eval_vlm_graft
from scripts.calibrate_smolvla import POLICY_LAYER_PREFIX, Sample
from scripts.merge_posthoc_baselines import Variant, export_variants, merge_policy_states, parse_args


def test_mean_eigenvalue_lambda_respects_schedule_bounds():
    names = [f"vlm.layers.{index}.q_proj" for index in range(3)]
    stats = dict(zip(names, [
        {"trace": 80.0, "d_in": 40},
        {"trace": 160.0, "d_in": 40},
        {"trace": 400.0, "d_in": 50},
    ], strict=True))
    tau = 0.1
    adaptive = compute_layerwise_lambdas(
        stats, base_lambda=tau, min_scale=0.8, max_scale=1.2, scale_mode="mean_eig",
    )
    assert list(adaptive.values()) == pytest.approx([tau * 2, tau * 4 * 0.8, tau * 8 * 1.2])
    uniform = compute_layerwise_lambdas(stats, base_lambda=tau, mode="uniform", scale_mode="mean_eig")
    assert list(uniform.values()) == pytest.approx([tau * 2, tau * 4, tau * 8])
    missing = {"a": {}, "b": {"trace": 0.0, "d_in": 4}, "c": {"trace": 5.0, "d_in": -1}}
    assert compute_layerwise_lambdas(missing, base_lambda=tau, mode="uniform", scale_mode="mean_eig") == {
        "a": tau, "b": tau, "c": tau,
    }
    eigenvalues = torch.tensor([5.0, 3.0])
    basis = torch.eye(2)
    original = build_projector_factor(basis, eigenvalues, uniform[names[0]])
    scaled = build_projector_factor(basis, 4 * eigenvalues, uniform[names[2]])
    torch.testing.assert_close(original, scaled)


def test_energy_threshold_selects_minimal_rank_and_passes_through_injection():
    spectrum = torch.tensor([78.0] + [1.0] * 20)
    axes = torch.eye(21)
    # With trace=100 the first 18 components reach exactly 95%. Ignoring the
    # omitted trace would instead choose 17 components.
    soft = build_projector_factor(axes, spectrum, 0.5, energy_threshold=0.95, trace=100)
    assert soft.shape == (21, 18)
    expected = axes[:, :18] * (spectrum[:18] / (spectrum[:18] + 0.5)).sqrt()
    torch.testing.assert_close(soft, expected)
    assert build_projector_factor(axes, spectrum, 0.5, energy_threshold=0.95, trace=90).shape[1] == 17
    assert build_projector_factor(axes, spectrum, 0.5, energy_threshold=0.99, trace=100).shape[1] == 21
    assert build_projector_factor(axes, spectrum, 0.5, energy_threshold=0.2).shape[1] == 16
    hard = build_projector_factor(axes, spectrum, 0.5, "hard", 2, energy_threshold=0.95, trace=100)
    assert torch.equal(hard, axes[:, :18])

    model = nn.Sequential(nn.Linear(21, 2))
    summary = inject_ns_lora(
        model, ("0",), r=2, spectral_factors={"0": {"U_k": axes, "eigenvalues": spectrum, "trace": 100}},
        lambda_map={"0": 0.5}, energy_threshold=0.95,
    )
    assert summary["effective_ranks_used"] == {"0": 18}
    torch.testing.assert_close(model[0].V_k, expected)


@pytest.fixture
def policy_states():
    decoder = f"{POLICY_LAYER_PREFIX}.0.proj.weight"
    expert = "model.vlm_with_expert.lm_expert.layers.0.proj.weight"
    upper_block = f"{POLICY_LAYER_PREFIX}.16.proj.weight"
    pristine = {
        f"{POLICY_LAYER_PREFIX}.{index}.proj.weight": torch.zeros(2, 2, dtype=torch.float64)
        for index in range(16)
    }
    tuned = {**pristine, decoder: torch.diag(torch.tensor([3.0, 4.0], dtype=torch.float64))}
    for key in (expert, upper_block, "model.action_out_proj.weight"):
        pristine[key] = torch.zeros(2, dtype=torch.float32)
        tuned[key] = torch.tensor([-0.0, float("nan")], dtype=torch.float32)
    return pristine, tuned, decoder


@pytest.mark.parametrize("method", ["linear", "slerp"])
def test_interpolation_endpoints_and_zero_norm_fallback(method, policy_states):
    base, tuned, key = policy_states
    variants = [Variant(method, alpha) for alpha in (0.0, 0.5, 1.0)]
    states, norms = merge_policy_states(base, tuned, variants)
    for variant in variants:
        assert torch.equal(states[variant.name][key], variant.value * tuned[key])
        assert norms[variant.name] == 5.0 * variant.value


def test_slerp_preserves_equal_norms_and_falls_back_for_collinear_weights(policy_states):
    base, tuned, key = policy_states
    base[key] = torch.tensor([[5.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    tuned[key] = torch.tensor([[0.0, 5.0], [0.0, 0.0]], dtype=torch.float64)
    variant = Variant("slerp", 0.5)
    states, norms = merge_policy_states(base, tuned, [variant])
    weight = states[variant.name][key]
    torch.testing.assert_close(weight, (base[key] + tuned[key]) / math.sqrt(2))
    assert weight.norm().item() == pytest.approx(5.0)
    assert norms[variant.name] == pytest.approx((weight - base[key]).norm().item())
    tuned[key] = -base[key]
    states, _ = merge_policy_states(base, tuned, [variant])
    assert torch.count_nonzero(states[variant.name][key]) == 0


def test_svd_energy_topk_and_soft_merges_leave_action_expert_bit_identical(policy_states):
    base, tuned, key = policy_states
    base[key] = torch.eye(2, dtype=torch.float64)
    tuned[key] += base[key]
    variants = [
        Variant("svd", 0.25), Variant("svd", 0.64), Variant("svd", 0.65),
        Variant("svd_topk", 1), Variant("svd_soft", 0.5),
    ]
    states, norms = merge_policy_states(base, tuned, variants)
    for variant, expected in zip(variants, ((0, 4), (0, 4), (3, 4), (0, 4), (1, 2)), strict=True):
        state = states[variant.name]
        delta = state[key] - base[key]
        expected_delta = torch.diag(torch.tensor(expected, dtype=delta.dtype))
        torch.testing.assert_close(delta, expected_delta)
        assert norms[variant.name] == pytest.approx(expected_delta.norm().item())
        for other in tuned.keys() - {key}:
            assert state[other] is tuned[other]
    rank_one = states["svd_e0.64"][key] - base[key]
    assert rank_one.square().sum() / (tuned[key] - base[key]).square().sum() == pytest.approx(0.64)


def test_merge_cli_parses_repeatable_lists(monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "merge_posthoc_baselines.py", "--ft-policy", "tuned", "--output-dir", "merged",
        "--methods", "linear,svd", "--methods", "svd_topk", "--alphas", "0,1", "--svd-ranks", "2,4",
    ])
    _, variants = parse_args()
    assert [variant.name for variant in variants] == [
        "linear_a0.00", "linear_a1.00", "svd_e0.25", "svd_e0.50", "svd_e0.75", "svd_topk_r2", "svd_topk_r4",
    ]


def test_merge_export_preserves_processor_files_and_reloads_for_graft(policy_states, tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    base, tuned, key = policy_states
    base_dir, tuned_dir = tmp_path / "base", tmp_path / "tuned"
    base_dir.mkdir()
    tuned_dir.mkdir()
    safetensors.save_file(base, base_dir / "model.safetensors")
    shard = "model-00001-of-00001.safetensors"
    safetensors.save_file(tuned, tuned_dir / shard)
    (tuned_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tuned, shard)}), encoding="utf-8",
    )
    preprocessor = b'{"steps": []}'
    postprocessor = b'{"steps": [{"state_file": "stats/processor_state.safetensors"}]}'
    (tuned_dir / "config.json").write_text('{"load_vlm_weights": true, "type": "smolvla"}', encoding="utf-8")
    (tuned_dir / "policy_preprocessor.json").write_bytes(preprocessor)
    (tuned_dir / "policy_postprocessor.json").write_bytes(postprocessor)
    sidecar = tuned_dir / "stats" / "processor_state.safetensors"
    sidecar.parent.mkdir()
    safetensors.save_file({"mean": torch.tensor([1.0])}, sidecar)

    manifest_path = export_variants(base_dir, tuned_dir, tmp_path / "output", [Variant("svd", 0.25)])
    (record,) = json.loads(manifest_path.read_text(encoding="utf-8"))["variants"]
    exported = Path(record["path"])
    restored, config = eval_vlm_graft.load_checkpoint(str(exported), local_files_only=True, revision=None)
    assert config == {"load_vlm_weights": False, "type": "smolvla"}
    assert (exported / "policy_preprocessor.json").read_bytes() == preprocessor
    assert (exported / "policy_postprocessor.json").read_bytes() == postprocessor
    assert (exported / sidecar.relative_to(tuned_dir)).read_bytes() == sidecar.read_bytes()
    assert not (exported / shard).exists()
    assert not (exported / "model.safetensors.index.json").exists()
    assert record["vlm_weight_delta_l2"] == (restored[key] - base[key]).norm().item() == 4.0
    for other in tuned.keys() - {key}:
        assert torch.equal(restored[other].view(torch.uint8), tuned[other].view(torch.uint8))


def test_token_cka_detects_drift_across_batches():
    x = torch.tensor([1.0, -1.0, 1.0, -1.0]).reshape(1, 4, 1)
    y = torch.tensor([1.0, 1.0, -1.0, -1.0]).reshape(1, 4, 1)
    pristine = list(x.split(2, dim=1))
    grafted = list(y.split(2, dim=1))
    assert eval_vlm_graft.token_level_cka(pristine, pristine) == [{"layer": 0, "linear_cka": 1.0}]
    assert eval_vlm_graft.token_level_cka(pristine, grafted) == [{"layer": 0, "linear_cka": 0.0}]
    hidden = torch.randn(2, 16, 22, generator=torch.Generator().manual_seed(7))
    assert [score["linear_cka"] for score in eval_vlm_graft.token_level_cka([hidden], [hidden])] == [1.0, 1.0]


class TokenModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.ModuleList([nn.Identity()])

    def forward(self, input_ids, attention_mask, logits_to_keep, **kwargs):
        hidden = self.decoder[0](input_ids.unsqueeze(-1).float())
        logits = torch.zeros((*input_ids.shape, 10))
        logits[..., 5] = hidden.squeeze(-1)
        logits[..., 6] = -hidden.squeeze(-1)
        return SimpleNamespace(logits=logits[:, logits_to_keep])


def test_prompt_token_capture_excludes_padding_and_answers_before_cap():
    model = TokenModel()
    inputs = {
        "input_ids": torch.tensor([[0, 1, 2, 3], [4, 5, 6, 0]]),
        "attention_mask": torch.tensor([[0, 1, 1, 1], [1, 1, 1, 0]]),
    }
    answers = torch.tensor([[False, False, False, True], [False, False, True, False]])
    scores = eval_vlm_graft.measure_batch(model, model.decoder, inputs, answers, max_prompt_tokens=3)
    assert scores.prompt_tokens.flatten().tolist() == [1.0, 2.0, 4.0]
    assert scores.pooled.flatten().tolist() == [1.5, 4.5]
    assert scores.answer_logits[:, 5].tolist() == [2.0, 5.0]


def test_vsr_scoring_uses_held_out_rows_and_last_non_padding_position(monkeypatch):
    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            return {"Assistant:": [7], "Assistant: Yes.": [7, 5, 8], "Assistant: No.": [7, 6, 8]}[text]

        def decode(self, tokens):
            return {5: " Yes", 6: " No"}[tokens[0]]

    def mock_samples(dataset, config, split, revision, *, offset):
        assert (dataset, config, split, revision, offset) == (eval_vlm_graft.CAULDRON, "vsr", "train", None, 512)
        yield Sample([], "Statement A", "Yes.")
        yield Sample([], "Statement B", "No.")

    def mock_encode(processor, samples):
        return {
            "input_ids": torch.tensor([[0, 1, 7], [1, 7, 0]]),
            "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 0]]),
        }, None

    class GraftedModel(TokenModel):
        def forward(self, **kwargs):
            output = super().forward(**kwargs)
            output.logits[1] *= -1
            return output

    monkeypatch.setattr(eval_vlm_graft, "hf_samples", mock_samples)
    monkeypatch.setattr(eval_vlm_graft, "encode_batch", mock_encode)
    result = eval_vlm_graft.evaluate_vsr(
        {"pristine": TokenModel(), "grafted": GraftedModel()}, SimpleNamespace(tokenizer=Tokenizer()),
        torch.device("cpu"), torch.float32, count=2, offset=512, batch_size=2,
    )
    assert result == {"pristine": 50.0, "grafted": 100.0, "delta": 50.0, "num_samples": 2}
