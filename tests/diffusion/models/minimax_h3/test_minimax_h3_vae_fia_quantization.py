# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Configuration and ownership contracts for quantized H3 decoder FIA."""

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3 import vae, vae_npu_fia
from vllm_omni.diffusion.models.minimax_h3.vae_mxfp8 import supports_h3_vae_mxfp8_cpu_load
from vllm_omni.quantization import ComponentQuantizationConfig, build_quant_config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _config(**components):
    return build_quant_config({"video_vae_attention": {"method": "npu_fia"}, **components})


def test_attention_config_build_preserves_projection_scope():
    config = _config(video_vae={"method": "int8"})
    assert isinstance(config, ComponentQuantizationConfig)
    assert config.component_configs["video_vae"].get_name() == "int8"
    attention_config = config.component_configs["video_vae_attention"]
    assert attention_config.get_name() == "npu_fia"
    assert attention_config.get_quant_method(torch.nn.Linear(64, 64), "video_vae_attention") is None


@pytest.mark.parametrize("name,precision", [("Ascend910B4-1", "int8"), ("Ascend950PR", "mxfp8")])
def test_attention_config_selects_precision_from_device(mocker, name, precision):
    device = mocker.Mock(spec=torch.device, type="npu")
    device_name = mocker.patch("torch_npu.npu.get_device_name", return_value=name)
    actual = vae_npu_fia.resolve_h3_vae_fia_quantization(_config(), device, enabled=True)
    assert actual == precision
    device_name.assert_called_once_with(device)


@pytest.mark.parametrize("config", [None, {"video_vae_attention": None}, {"video_vae": None}])
def test_absent_attention_config_preserves_float_fia(mocker, config):
    quant_config = build_quant_config(config) if config is not None else None
    device_name = mocker.patch("torch_npu.npu.get_device_name")
    assert vae_npu_fia.resolve_h3_vae_fia_quantization(quant_config, torch.device("cpu"), enabled=True) is None
    device_name.assert_not_called()


def test_disabled_fia_rejects_requested_quantization_before_hardware_access(mocker):
    device = mocker.Mock(spec=torch.device, type="npu")
    device_name = mocker.patch("torch_npu.npu.get_device_name")
    with pytest.raises(ValueError, match="video_vae_fused_infer_attention"):
        vae_npu_fia.resolve_h3_vae_fia_quantization(_config(), device, enabled=False)
    device_name.assert_not_called()


@pytest.mark.parametrize("device", [torch.device("cpu"), torch.device("cuda")])
def test_non_npu_attention_quantization_fails_before_checkpoint_loading(mocker, device):
    checkpoint = mocker.patch.object(vae, "_load_component_config")
    with pytest.raises(ValueError, match="NPU"):
        vae.MiniMaxH3VideoVAE("unused", device=device, quantization_config=_config(), use_fused_infer_attention=True)
    checkpoint.assert_not_called()


def test_unknown_hardware_does_not_become_int8(mocker):
    device = mocker.Mock(spec=torch.device, type="npu")
    mocker.patch("torch_npu.npu.get_device_name", return_value="Ascend310P")
    with pytest.raises(ValueError, match="910B.*950"):
        vae_npu_fia.resolve_h3_vae_fia_quantization(_config(), device, enabled=True)


def test_attention_only_quantization_keeps_cpu_weight_loading(mocker):
    device = mocker.Mock(spec=torch.device, type="npu")
    assert supports_h3_vae_mxfp8_cpu_load(_config(), device)
    assert not supports_h3_vae_mxfp8_cpu_load(_config(transformer={"method": "int8"}), device)
    assert not supports_h3_vae_mxfp8_cpu_load(_config(), torch.device("cpu"))


def test_explicit_fia_quantization_can_share_entry_with_mxfp8_projections(mocker):
    config = _config(video_vae={"method": "mxfp8"})
    device = mocker.Mock(spec=torch.device, type="npu")
    mocker.patch("torch_npu.npu.get_device_name", return_value="Ascend950PR")
    mocker.patch.object(vae, "resolve_h3_vae_mxfp8", return_value=config.component_configs["video_vae"])
    checkpoint = mocker.patch.object(vae, "_load_component_config", side_effect=RuntimeError("checkpoint boundary"))
    with pytest.raises(RuntimeError, match="checkpoint boundary"):
        vae.MiniMaxH3VideoVAE("unused", device=device, quantization_config=config, use_fused_infer_attention=True)
    checkpoint.assert_called_once()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_int8_fia_passes_dtype_specific_kv_scales_to_native_operator(mocker, dtype):
    from vllm_omni.platforms.npu.quant.fia import int8_kv_fia

    query, key, value = (torch.randn(2, 195, 2, 64, dtype=dtype) for _ in range(3))

    def quantize(tensor):
        return tensor.to(torch.int8), torch.ones(tensor.shape[0], dtype=torch.float32)

    quantize_native = mocker.patch("torch_npu.npu_dynamic_quant", side_effect=quantize)
    native = mocker.patch("torch_npu.npu_fused_infer_attention_score", return_value=(query, None))
    assert int8_kv_fia(query, key, value) is query
    assert quantize_native.call_count == 2
    for call in quantize_native.call_args_list:
        assert call.args[0].shape == ((128, 390) if dtype == torch.float16 else (390, 128))
        assert call.args[0].is_contiguous()
    q, k, v = native.call_args.args
    assert q.dtype == dtype
    assert k.dtype == v.dtype == torch.int8
    assert q.shape == k.shape == v.shape == query.shape
    kwargs = native.call_args.kwargs
    assert kwargs["input_layout"] == "BSND"
    assert kwargs["scale"] == 64**-0.5
    if dtype == torch.bfloat16:
        assert kwargs["key_antiquant_mode"] == kwargs["value_antiquant_mode"] == 1
        assert kwargs["key_antiquant_scale"].shape == kwargs["value_antiquant_scale"].shape == (1, 2, 195)
    else:
        assert kwargs.get("antiquant_mode", 0) == 0
        assert kwargs["antiquant_scale"].shape == (2, 2, 64)
        assert kwargs["antiquant_scale"].dtype == torch.float16
        assert torch.equal(k, key.to(torch.int8))
        assert torch.equal(v, value.to(torch.int8))


def test_mxfp8_projection_only_install_preserves_original_attention(mocker):
    from vllm_omni.diffusion.models.minimax_h3 import vae_mxfp8
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    class Attention(torch.nn.Module):
        heads = 1
        dim_head = 64

        def __init__(self):
            super().__init__()
            self.to_qkv = torch.nn.Linear(64, 192)
            self.to_out = torch.nn.Linear(64, 64)

        def perform_attention(self, query, key, value, pack_info=None):
            return value

    block = torch.nn.Module()
    block.attn = Attention()
    block.ff = torch.nn.Module()
    block.ff.w1 = torch.nn.Linear(64, 64)
    block.ff.w2 = torch.nn.Linear(64, 64)
    decoder = torch.nn.Module()
    decoder.transformer_blocks = torch.nn.ModuleList([block])
    original = block.attn.perform_attention
    projections = mocker.patch.object(vae_mxfp8, "_NPUMxfp8VideoVAELinear", side_effect=lambda linear, *_: linear)
    vae_mxfp8.install_h3_vae_mxfp8(
        decoder,
        DiffusionMXFP8Config(),
        device=torch.device("cpu"),
        load_device=torch.device("cpu"),
        quantize_attention=False,
    )
    assert projections.call_count == 4
    assert block.attn.perform_attention == original
    assert not hasattr(block.attn, "_omni_mxfp8_fa")


def test_benchmark_consumes_the_unified_attention_quantization_config():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[4] / "benchmarks/diffusion/minimax_h3_vae_decode_cli.py"
    spec = importlib.util.spec_from_file_location("fia_quantization_benchmark_cli", path)
    assert spec is not None and spec.loader is not None
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    _, options = helper.parse_args(
        [
            "--arm",
            "quantized",
            "--model",
            "model",
            "--inputs",
            "inputs",
            "--output-dir",
            "output",
            "--additional-config",
            '{"video_vae_fused_infer_attention":true}',
            "--diffusion-quantization-config",
            '{"video_vae_attention":{"method":"npu_fia"}}',
        ]
    )
    assert options["use_fused_infer_attention"] is True
    assert options["quantization_config"].component_configs["video_vae_attention"].get_name() == "npu_fia"
