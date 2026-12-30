import copy

import pytest
import torch
from torch import nn

from ns_vla.ns_lora import NSLoRALinear
from scripts.calibrate_smolvla import POLICY_LAYER_PREFIX, find_decoder_layers, remap_layer_key
from scripts.eval_vlm_graft import graft_decoder_weights, merge_candidate_adapters, select_decoder_state


@pytest.mark.parametrize("source", ["model.text_model.layers", "model.language_model.layers"])
def test_remap_decoder_keys(source):
    model = nn.Module()
    model.model = nn.Module()
    parent_path = source.rsplit(".", 1)[0]
    model.model.add_module(parent_path.split(".")[-1], nn.Module())
    model.get_submodule(parent_path).layers = nn.ModuleList(nn.Linear(2, 2) for _ in range(17))
    prefix, layers = find_decoder_layers(model, 16)
    assert prefix == source
    assert len(layers) == 17

    subpath = "15.self_attn.q_proj.weight"
    assert remap_layer_key(f"{prefix}.{subpath}", prefix, POLICY_LAYER_PREFIX, 16) == (
        f"{POLICY_LAYER_PREFIX}.{subpath}"
    )
    assert remap_layer_key(f"{prefix}.16.mlp.up_proj", prefix, POLICY_LAYER_PREFIX, 16) is None
    assert remap_layer_key(f"{prefix}_extra.{subpath}", prefix, POLICY_LAYER_PREFIX, 16) is None
    assert remap_layer_key(f"{prefix}.final_norm.weight", prefix, POLICY_LAYER_PREFIX, 16) is None
    tensor = torch.ones(1)
    state = {f"{POLICY_LAYER_PREFIX}.{subpath}": tensor, "model.action_out_proj.weight": tensor}
    assert select_decoder_state(state, prefix, POLICY_LAYER_PREFIX, 16) == {subpath: tensor}


def test_graft_transfers_lower_weights_and_preserves_upper_layers():
    pristine = nn.ModuleList(nn.Linear(2, 2) for _ in range(3))
    grafted = copy.deepcopy(pristine)
    candidate = {key: value + 1 for key, value in pristine[:2].state_dict().items()}

    result = graft_decoder_weights(grafted, candidate, num_layers=2)

    assert result["tensors_grafted"] == 4
    assert result["weight_delta_l2"] == pytest.approx(12**0.5)
    for key, value in grafted[:2].state_dict().items():
        torch.testing.assert_close(value, candidate[key], rtol=0, atol=0)
    for key, value in grafted[2].state_dict().items():
        torch.testing.assert_close(value, pristine[2].state_dict()[key], rtol=0, atol=0)


def test_identity_graft_has_zero_delta():
    pristine = nn.ModuleList([nn.Linear(3, 2), nn.Linear(2, 2)])
    grafted = copy.deepcopy(pristine)

    result = graft_decoder_weights(grafted, pristine[:1].state_dict(), num_layers=1)

    assert result == {"tensors_grafted": 2, "weight_delta_l2": 0.0}
    for key, value in grafted.state_dict().items():
        torch.testing.assert_close(value, pristine.state_dict()[key], rtol=0, atol=0)


@pytest.mark.parametrize("invalid_key", ["missing", "extra", "shape"])
def test_graft_rejects_mismatched_state_before_copying(invalid_key):
    decoder = nn.ModuleList([nn.Linear(2, 2)])
    original = copy.deepcopy(decoder.state_dict())
    candidate = {"0.weight": original["0.weight"] + 1, "0.bias": original["0.bias"]}
    if invalid_key == "missing":
        del candidate["0.bias"]
    elif invalid_key == "extra":
        candidate["0.unexpected"] = torch.zeros(1)
    else:
        candidate["0.bias"] = torch.zeros(3)

    with pytest.raises(ValueError, match="Decoder keys differ|Shape mismatch"):
        graft_decoder_weights(decoder, candidate, num_layers=1)
    torch.testing.assert_close(decoder.state_dict()["0.weight"], original["0.weight"], rtol=0, atol=0)


def test_unmerged_checkpoint_uses_projection_and_original_scaling():
    decoder = nn.ModuleList([nn.Linear(3, 2, bias=False)])
    factor = torch.tensor([[1.0], [0.0], [0.0]])
    adapter = NSLoRALinear(copy.deepcopy(decoder[0]), r=1, alpha=3, V_k=factor)
    with torch.no_grad():
        adapter.lora_A.copy_(torch.tensor([[5.0, 2.0, -1.0]]))
        adapter.lora_B.fill_(1.0)
    state = nn.ModuleList([adapter]).state_dict()

    with pytest.raises(ValueError, match="lora-alpha"):
        merge_candidate_adapters(decoder, state, lora_alpha=None)
    merged, count = merge_candidate_adapters(decoder, state, lora_alpha=3)

    expected = decoder[0].weight + torch.tensor([[0.0, 6.0, -3.0], [0.0, 6.0, -3.0]])
    assert count == 1
    assert set(merged) == {"0.weight"}
    torch.testing.assert_close(merged["0.weight"], expected, rtol=0, atol=0)
