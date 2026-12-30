from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from torch import nn

from ns_vla import NSLoRALinear, StreamingCovarianceCollector, compute_spectral_factors, load_calibration, save_calibration
from ns_vla import projector
from scripts import calibrate_pi05, eval_pi05_vlm, merge_posthoc_baselines, train_pi05_nsvla
from scripts.calibrate_smolvla import Sample
from scripts.eval_pi05_vlm import bbox_iou, parse_paligemma_bbox, refcoco_metrics
from scripts.pi05_common import PI05_BASE, PI05_LAYER_PREFIX
from scripts.train_pi05_nsvla import configure_pi05_arm, save_merged_checkpoint

Q_PROJ = f"{PI05_LAYER_PREFIX}.0.self_attn.q_proj"


class MockDecoderBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.self_attn = nn.Module()
        self.mlp = nn.Module()
        for suffix in ("q_proj", "k_proj", "v_proj", "o_proj"):
            self.self_attn.add_module(suffix, nn.Linear(width, width))
        for suffix in ("gate_proj", "up_proj", "down_proj"):
            self.mlp.add_module(suffix, nn.Linear(width, width))

    def forward(self, x):
        attn, mlp = self.self_attn, self.mlp
        assert x.dtype == attn.q_proj.weight.dtype
        x = x + 0.1 * attn.o_proj(attn.q_proj(x) + attn.k_proj(x) + attn.v_proj(x))
        return x + 0.1 * mlp.down_proj(mlp.gate_proj(x) * mlp.up_proj(x))


class MockVLM(nn.Module):
    def __init__(self, width=32, layers=1):
        super().__init__()
        self.config = SimpleNamespace(image_token_index=63)
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(MockDecoderBlock(width) for _ in range(layers))
        self.model.vision_tower = nn.Linear(3, width)
        self.embed = nn.Embedding(64, width)
        self.lm_head = nn.Linear(width, 64)

    def forward(self, input_ids, attention_mask, pixel_values, use_cache, logits_to_keep, **kwargs):
        assert not torch.is_grad_enabled()
        x = self.embed(input_ids)
        for block in self.model.language_model.layers:
            x = block(x)
        positions = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        return SimpleNamespace(logits=self.lm_head(x[:, positions]))

    def generate(self, input_ids, *, do_sample, max_new_tokens, **kwargs):
        assert not do_sample and max_new_tokens >= 4
        return torch.cat((input_ids, input_ids.new_ones((len(input_ids), 4))), dim=1)


class MockBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.paligemma = MockVLM()
        self.gemma_expert = nn.Linear(32, 4)
        self.freeze_vision_encoder = self.train_expert_only = False
        self.freeze_calls = 0

    def _set_requires_grad(self):
        self.freeze_calls += 1
        assert self.freeze_vision_encoder and self.train_expert_only
        self.paligemma.eval().requires_grad_(False)


class MockPI05Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.paligemma_with_expert = MockBackbone()
        self.model.action_out_proj = nn.Linear(4, 3)
        self.config = SimpleNamespace(freeze_vision_encoder=False, train_expert_only=False, dtype="bfloat16")

    def forward(self, x):
        q = self.get_submodule(Q_PROJ)
        expert = self.model.paligemma_with_expert.gemma_expert
        return self.model.action_out_proj(expert(q(x.to(q.weight.dtype))))

    def save_pretrained(self, directory):
        assert not self.training
        assert all(tensor.device.type == "cpu" for tensor in self.state_dict().values())
        assert not any(isinstance(module, NSLoRALinear) for module in self.modules())
        save_file(self.state_dict(), directory / "model.safetensors")
        serialized = {
            k: str(v).removeprefix("torch.") if isinstance(v, torch.dtype) else v
            for k, v in vars(self.config).items()
        }
        (directory / "config.json").write_text(json.dumps(serialized), encoding="utf-8")


class MockSidecar:
    def save_pretrained(self, directory, *, config_filename):
        (directory / config_filename).write_text("{}", encoding="utf-8")


@pytest.fixture
def calibration(tmp_path):
    policy = MockPI05Policy()
    spectrum = torch.tensor([96.0] + [0.0] * 31, dtype=torch.float64)
    entry = {
        "d_in": 32, "trace": 96.0, "effective_rank": 1.0, "max_eig": 96.0,
        "min_top_k_eig": 0.0, "explained_variance_ratio": 1.0,
        "U_k": torch.eye(32), "eigenvalues": spectrum,
    }
    factors = {
        name: entry for name, module in policy.named_modules()
        if isinstance(module, nn.Linear) and name.startswith(PI05_LAYER_PREFIX)
    }
    path = tmp_path / "calibration.pt"
    save_calibration(path, factors)
    return path


@pytest.mark.parametrize("arm", ("frozen_vlm", "standard_lora", "ns_lora", "grad_decay"))
def test_configure_pi05_arm(arm, calibration):
    policy = MockPI05Policy().train()
    q = policy.get_submodule(Q_PROJ)
    summary = configure_pi05_arm(policy, arm, calibration_path=calibration, lora_r=2, lambda_mode="uniform")
    backbone = policy.model.paligemma_with_expert
    assert backbone.freeze_calls == 1
    assert policy.config.freeze_vision_encoder and policy.config.train_expert_only
    assert not any(p.requires_grad for p in backbone.paligemma.model.vision_tower.parameters())
    assert not backbone.paligemma.lm_head.weight.requires_grad
    assert all(p.requires_grad for p in backbone.gemma_expert.parameters())
    assert all(p.requires_grad for p in policy.model.action_out_proj.parameters())
    adapter = policy.get_submodule(Q_PROJ)
    if arm == "frozen_vlm":
        assert adapter is q
        assert summary["injected_modules"] == []
        assert not any(p.requires_grad for p in backbone.paligemma.parameters())
        return
    assert len(summary["injected_modules"]) == 7
    assert isinstance(adapter, NSLoRALinear) and adapter.weight is q.weight
    assert not adapter.weight.requires_grad and adapter.lora_A.requires_grad and adapter.lora_B.requires_grad
    if arm == "ns_lora":
        assert summary["lambda_map"][Q_PROJ] == pytest.approx(0.05 * 96 / 32)
        assert summary["effective_ranks_used"][Q_PROJ] == 16
        assert adapter.V_k[0, 0].item() == pytest.approx((96 / (96 + 0.15)) ** 0.5)
        assert summary["projector_memory_mb"] > 0
    else:
        assert adapter.V_k is None


def test_pi05_grad_decay_scales_adapter_gradients_only():
    torch.manual_seed(5)
    standard, decay = MockPI05Policy(), MockPI05Policy()
    configure_pi05_arm(standard, "standard_lora", lora_r=2)
    configure_pi05_arm(decay, "grad_decay", lora_r=2, vlm_grad_scale=0.23)
    with torch.no_grad():
        standard.get_submodule(Q_PROJ).lora_B.normal_()
    decay.load_state_dict(standard.state_dict())
    inputs = torch.randn(3, 32)
    for policy in (standard, decay):
        policy(inputs).square().sum().backward()
    for adapter_param in ("lora_A", "lora_B"):
        full_grad = standard.get_parameter(f"{Q_PROJ}.{adapter_param}").grad
        assert torch.count_nonzero(full_grad)
        torch.testing.assert_close(decay.get_parameter(f"{Q_PROJ}.{adapter_param}").grad, full_grad * 0.23)
    torch.testing.assert_close(decay.model.action_out_proj.weight.grad, standard.model.action_out_proj.weight.grad)
    torch.testing.assert_close(
        decay.model.paligemma_with_expert.gemma_expert.weight.grad,
        standard.model.paligemma_with_expert.gemma_expert.weight.grad,
    )


def test_pi05_cpu_export_preserves_small_updates_and_live_adapters(tmp_path, calibration):
    live = MockPI05Policy().to(dtype=torch.bfloat16).train()
    configure_pi05_arm(live, "ns_lora", calibration_path=calibration, lora_r=2)
    adapter = live.get_submodule(Q_PROJ)
    with torch.no_grad():
        adapter.lora_B.fill_(1e-5)
        factor = adapter.V_k.float()
        a = adapter.lora_A.float()
        expected = adapter.weight.float() + (adapter.lora_B.float() @ (a - (a @ factor) @ factor.T)) * adapter.scaling
    checkpoint = save_merged_checkpoint(live, MockSidecar(), MockSidecar(), tmp_path)
    assert checkpoint.name == "merged_policy"
    assert live.training and live.config.dtype == "bfloat16" and live.get_submodule(Q_PROJ) is adapter
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    assert config["dtype"] == "float32"
    state = load_file(checkpoint / "model.safetensors")
    assert not any("lora_" in name or "base_layer" in name or "V_k" in name for name in state)
    assert not torch.equal(expected, adapter.weight.float())
    torch.testing.assert_close(state[f"{Q_PROJ}.weight"], expected, atol=1e-8, rtol=1e-7)
    assert torch.equal(state["model.paligemma_with_expert.gemma_expert.weight"],
                       live.model.paligemma_with_expert.gemma_expert.weight)
    assert (checkpoint / "policy_preprocessor.json").is_file()
    assert (checkpoint / "policy_postprocessor.json").is_file()

    live_td = MockPI05Policy().to(dtype=torch.bfloat16).train()
    live_td.config.dtype = torch.bfloat16
    configure_pi05_arm(live_td, "ns_lora", calibration_path=calibration, lora_r=2)
    td_dir = tmp_path / "torch_dtype_export"
    td_ckpt = save_merged_checkpoint(live_td, MockSidecar(), MockSidecar(), td_dir)
    assert live_td.config.dtype == torch.bfloat16
    assert (td_ckpt / "model.safetensors").is_file()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("<loc0000><loc0512><loc1024><loc1024>", (0, 0.5, 1, 1)),
        ("<loc0001> <loc0002> <loc0512> <loc1023> object", (1 / 1024, 2 / 1024, 0.5, 1023 / 1024)),
        ("no object", None),
        ("<loc0000><loc0000><loc1025><loc1024>", None),
        ("<loc1023><loc0000><loc0512><loc0512>", None),
        ("<loc0000><loc0000><loc0000><loc1024>", None),
        ("<loc0000><loc0000> broken <loc1024><loc1024>", None),
    ],
)
def test_parse_paligemma_bbox(text, expected):
    assert parse_paligemma_bbox(text) == expected


def test_bbox_iou_and_accuracy_threshold():
    full = (0.0, 0.0, 1.0, 1.0)
    assert bbox_iou(full, full) == 1.0
    assert bbox_iou(full, (0, 0.5, 1, 1)) == 0.5
    assert bbox_iou((0, 0, 0.5, 0.5), (0.5, 0.5, 1, 1)) == 0.0
    assert bbox_iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0
    result = refcoco_metrics([
        "<loc0000><loc0512><loc1024><loc1024>",
        "<loc0000><loc0513><loc1024><loc1024>",
        "invalid",
    ], [full, full, full])
    assert result["acc_at_05"] == pytest.approx(1 / 3)
    assert result["mean_iou"] == pytest.approx((0.5 + 511 / 1024) / 3)


def test_refcoco_jsonl_and_hub_annotation_formats(tmp_path):
    image = Image.new("RGB", (100, 50))
    image.save(tmp_path / "image.png")
    path = tmp_path / "labels.jsonl"
    path.write_text('{"image":"image.png","expression":"red hat","bbox":[0.1,0.2,0.5,0.6]}\n', encoding="utf-8")
    sample, box = eval_pi05_vlm.load_refcoco(
        SimpleNamespace(synthetic_smoke=False, refcoco_jsonl=path, refcoco_image_root=None), 1,
    )[0]
    assert sample.question == "detect red hat" and box == (0.1, 0.2, 0.5, 0.6)
    for dataset, bbox in [("jxu124/refcoco", [20, 5, 60, 25]), ("lmms-lab/RefCOCO", [20, 5, 40, 20])]:
        _, native_box = eval_pi05_vlm.refcoco_example(
            {"image": image, "answer": ["red hat"], "bbox": bbox}, dataset=dataset,
        )
        assert native_box == box


@pytest.mark.parametrize("dataset,split", [("lmms-lab/RefCOCO", "val"), ("jxu124/refcoco", "validation")])
def test_refcoco_hub_defaults_use_validation_split(dataset, split, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "eval", "--checkpoint", "mock", "--output-json", "metrics.json", "--refcoco-dataset", dataset,
    ])
    assert eval_pi05_vlm.parse_args().refcoco_split == split


def test_pi05_merge_cli_preserves_expert_and_native_config(tmp_path, monkeypatch):
    base_dir, ft_dir, output = (tmp_path / name for name in ("base", "ft", "out"))
    base_dir.mkdir()
    ft_dir.mkdir()
    decoder_keys = [f"{PI05_LAYER_PREFIX}.{i}.self_attn.q_proj.weight" for i in range(18)]
    expert = "model.paligemma_with_expert.gemma_expert.model.layers.0.mlp.down_proj.weight"
    base = {name.removeprefix("model."): torch.zeros(2, 2) for name in decoder_keys}
    base[expert.removeprefix("model.")] = torch.ones(2, 2, dtype=torch.bfloat16)
    tuned = {name: torch.full((2, 2), i + 1.0) for i, name in enumerate(decoder_keys)}
    tuned[expert] = torch.tensor([[0.0, -0.0], [1.0, -1.0]], dtype=torch.bfloat16)
    save_file(base, base_dir / "model.safetensors")
    save_file(tuned, ft_dir / "model.safetensors")
    (ft_dir / "config.json").write_text('{"type":"pi05"}', encoding="utf-8")
    (ft_dir / "policy_preprocessor.json").write_text("{}", encoding="utf-8")
    (ft_dir / "policy_postprocessor.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "merge", "--arch", "pi05", "--ft-policy", str(ft_dir), "--output-dir", str(output),
        "--methods", "linear", "--alphas", "0.5", "--device", "cpu",
    ])
    assert merge_posthoc_baselines.parse_args()[0].base_policy == PI05_BASE
    sys.argv.extend(["--base-policy", str(base_dir)])
    merge_posthoc_baselines.main()
    result = output / "linear_a0.50"
    merged = load_file(result / "model.safetensors")
    assert set(merged) == set(tuned)
    for key in decoder_keys:
        torch.testing.assert_close(merged[key], tuned[key] * 0.5)
    assert torch.equal(merged[expert].view(torch.uint8), tuned[expert].view(torch.uint8))
    assert json.loads((result / "config.json").read_text(encoding="utf-8")) == {"type": "pi05"}
    manifest = json.loads((output / "merge_manifest.json").read_text(encoding="utf-8"))
    assert manifest["arch"] == "pi05" and manifest["num_vlm_layers"] == 18


def test_fp32_wide_eigenpairs_match_float64():
    generator = torch.Generator().manual_seed(18)
    q, _ = torch.linalg.qr(torch.randn(48, 48, generator=generator, dtype=torch.float64))
    covariance = (q * torch.linspace(1, 25, 48, dtype=q.dtype)) @ q.T
    inputs = {"wide": covariance, "narrow": covariance[:4, :4]}
    reference = compute_spectral_factors(inputs, top_k=6, device="cpu")
    actual = compute_spectral_factors(iter(inputs.items()), top_k=6, wide_float32_threshold=16, device="cpu")
    assert actual["wide"]["eigenvalues"].dtype == torch.float32
    assert actual["narrow"]["eigenvalues"].dtype == torch.float64
    torch.testing.assert_close(
        actual["wide"]["eigenvalues"].double(), reference["wide"]["eigenvalues"], rtol=2e-6, atol=1e-7,
    )
    alignment = (actual["wide"]["U_k"] * reference["wide"]["U_k"]).sum(dim=0).abs()
    torch.testing.assert_close(alignment, torch.ones(6))
    for stat in ("trace", "effective_rank", "explained_variance_ratio", "max_eig", "min_top_k_eig"):
        assert actual["wide"][stat] == pytest.approx(reference["wide"][stat], rel=2e-6)


def test_wide_eigh_falls_back_after_cuda_oom(monkeypatch):
    native_eigh = projector._leading_eigensystem
    calls = []

    def eigh(covariance, k, device, dtype):
        calls.append((device.type, dtype))
        if device.type == "cuda":
            raise torch.cuda.OutOfMemoryError("test")
        return native_eigh(covariance, k, device, dtype)

    monkeypatch.setattr(projector, "_leading_eigensystem", eigh)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("clear"))
    result = compute_spectral_factors({"wide": torch.eye(8)}, top_k=3, wide_float32_threshold=4, device="cuda")
    assert calls == [("cuda", torch.float32), "clear", ("cpu", torch.float32)]
    torch.testing.assert_close(result["wide"]["eigenvalues"], torch.ones(3))


def test_wide_calibration_replay_respects_mask_and_token_cap(tmp_path):
    model = nn.Sequential(nn.Linear(8, 4).bfloat16())
    inputs = torch.arange(32).reshape(1, 4, 8).bfloat16()
    with StreamingCovarianceCollector(
        model, ["0"], max_tokens_per_layer=3, wide_token_cache_dir=tmp_path, wide_float32_threshold=4,
    ) as collector:
        collector.set_attention_mask(torch.tensor([[True, False, True, False]]))
        model(inputs)
        model(inputs + 1)
    assert collector.token_counts == {"0": 3}
    tokens = torch.stack([inputs[0, 0], inputs[0, 2], inputs[0, 0] + 1]).float()
    torch.testing.assert_close(dict(collector.iter_covariances())["0"], tokens.T @ tokens / 3)


class MockPaliProcessor:
    image_token = "<image>"
    image_token_id = 63

    def __init__(self):
        self.tokenizer = self
        self.padding_side = "right"

    def encode(self, text, add_special_tokens=False):
        return [ord(character) - 30 if character != "\n" else 1 for character in text]

    def decode(self, tokens):
        return "".join(chr(token + 30) for token in tokens)

    def __call__(self, *, images, text, **kwargs):
        ids = torch.tensor([[63, 2, 1, 0] if i % 2 == 0 else [63, 2, 3, 1] for i in range(len(text))])
        return {"input_ids": ids, "attention_mask": ids.ne(0), "pixel_values": torch.zeros(len(text), 3, 4, 4)}

    def batch_decode(self, continuations, *, skip_special_tokens):
        assert continuations.shape[1] == 4 and not skip_special_tokens
        return ["<loc0000><loc0000><loc1024><loc1024>"] * len(continuations)


def test_pi05_scoring_uses_last_attended_token_and_label_ids(monkeypatch):
    processor = MockPaliProcessor()
    assert eval_pi05_vlm.next_label_ids(processor, ("A", "B", "C", "D")) == [35, 36, 37, 38]
    examples = [Sample([None], "question", "B"), Sample([None], "long question", "D")]
    model = MockVLM()

    def forward(*, logits_to_keep, **kwargs):
        assert logits_to_keep.tolist() == [2, 3]
        logits = torch.zeros(2, 2, 64)
        logits[0, 0, 36] = logits[1, 1, 38] = 10
        logits[0, 1, 38] = logits[1, 0, 36] = 10
        return SimpleNamespace(logits=logits)

    monkeypatch.setattr(model, "forward", forward)
    assert eval_pi05_vlm.evaluate_choices(model, processor, torch.device("cpu"), examples, ("A", "B", "C", "D"), 2) == {
        "accuracy": 1.0, "num_samples": 2,
    }


def test_pi05_synthetic_eval_writes_all_metrics(tmp_path, monkeypatch):
    processor = MockPaliProcessor()
    # Use whole words as the first VSR tokens, as PaliGemma's tokenizer does.
    native_encode = processor.encode
    answers = {"\nYes.": [1, 60, 2], "\nNo.": [1, 61, 2]}
    monkeypatch.setattr(processor, "encode", lambda text, **kwargs: answers.get(text, native_encode(text)))
    monkeypatch.setattr(processor, "decode", lambda tokens: {60: "Yes", 61: "No"}.get(tokens[0], chr(tokens[0] + 30)))
    model = MockVLM(width=4, layers=18).eval()
    monkeypatch.setattr(eval_pi05_vlm, "load_paligemma_processor", lambda *args, **kwargs: processor)
    monkeypatch.setattr(eval_pi05_vlm, "load_pi05_vlm", lambda *args, **kwargs: model)
    output = tmp_path / "metrics.json"
    monkeypatch.setattr(sys, "argv", ["eval", "--checkpoint", "mock", "--synthetic-smoke",
                                     "--device", "cpu", "--output-json", str(output)])
    eval_pi05_vlm.main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["refcoco"]["candidate"]["num_samples"] == result["mmstar"]["candidate"]["num_samples"] == 4
    assert result["vsr_accuracy"]["delta"] == 0
    assert result["num_cka_prompt_tokens"] == 14
    assert result["layer_token_cka"] == [{"layer": i, "linear_cka": 1.0} for i in range(18)]


def test_pi05_calibration_smoke_saves_126_policy_path_factors(tmp_path, monkeypatch):
    model = MockVLM(width=4, layers=18).eval()
    monkeypatch.setattr(calibrate_pi05, "load_paligemma_processor", lambda *args, **kwargs: MockPaliProcessor())
    monkeypatch.setattr(calibrate_pi05, "load_pi05_vlm", lambda *args, **kwargs: model)
    output = tmp_path / "calibration.pt"
    monkeypatch.setattr(sys, "argv", ["calibrate", "--output", str(output), "--synthetic-smoke",
                                     "--device", "cpu", "--num-samples", "2", "--top-k", "2"])
    calibrate_pi05.main()
    factors, metadata = load_calibration(output)
    assert len(factors) == 126 and set(factors) == {
        "model.paligemma_with_expert.paligemma." + name for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.startswith("model.language_model.layers")
    }
    stats = json.loads((tmp_path / "calibration.pt.stats.json").read_text(encoding="utf-8"))
    assert metadata["num_samples"] == 2
    assert stats["layers"][Q_PROJ]["num_tokens"] == 7
    assert {"effective_rank", "explained_variance_ratio", "trace", "max_eig", "min_top_k_eig"} <= stats["layers"][Q_PROJ].keys()


def test_pi05_training_defaults(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["train", "--arm", "standard_lora", "--output-dir", str(tmp_path)])
    args = train_pi05_nsvla.parse_args()
    assert args.bf16 and args.gradient_checkpointing
    assert args.batch_size == 8 and args.grad_accum_steps == 2
    assert args.lambda_scale_mode == "mean_eig" and args.energy_threshold == 0.95


def test_pi05_quantile_fallback_reads_only_missing_numeric_columns():
    class RawColumns:
        def select_columns(self, names):
            assert names == ["observation.state"]
            return self

        def with_format(self, name):
            assert name == "numpy"
            return self

        def __getitem__(self, selection):
            assert selection == slice(None)
            return {"observation.state": [[0.0, 10.0], [1.0, 20.0], [2.0, 30.0]]}

    action_stats = {"q01": [0.0], "q99": [1.0]}
    stats = {"observation.state": {"min": [0.0, 10.0]}, "action": action_stats}
    train_pi05_nsvla.add_missing_quantiles(SimpleNamespace(hf_dataset=RawColumns()), stats, list(stats))
    assert stats["observation.state"]["q01"] == pytest.approx([0.02, 10.2])
    assert stats["observation.state"]["q99"] == pytest.approx([1.98, 29.8])
    assert stats["action"] is action_stats
