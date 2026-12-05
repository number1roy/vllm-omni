# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Online FIA quantization and hardware selection on Ascend."""

from typing import Literal

import torch

FIAQuantizationPrecision = Literal["int8", "mxfp8"]


def resolve_npu_fia_precision(device: torch.device) -> FIAQuantizationPrecision:
    """Select only the hardware families with a declared FIA quantization path."""
    import torch_npu

    device_name = torch_npu.npu.get_device_name(device)
    if device_name.startswith("Ascend910B"):
        return "int8"
    if device_name.startswith("Ascend950"):
        return "mxfp8"
    raise ValueError(f"NPU FIA quantization requires Ascend 910B or 950, got {device_name!r}")


def _quantize_bsnd(tensor: torch.Tensor, *, per_channel: bool) -> tuple[torch.Tensor, torch.Tensor]:
    import torch_npu

    batch, sequence_length, num_heads, head_dim = tensor.shape
    if per_channel:
        matrix = tensor.permute(2, 3, 0, 1).reshape(num_heads * head_dim, batch * sequence_length)
    else:
        matrix = tensor.reshape(batch * sequence_length, num_heads * head_dim)
    payload, scale = torch_npu.npu_dynamic_quant(matrix.contiguous())
    if per_channel:
        payload = payload.reshape(num_heads, head_dim, batch, sequence_length).permute(2, 3, 0, 1).contiguous()
        scale = scale.reshape(num_heads, head_dim)
    else:
        payload = payload.reshape(batch, sequence_length, num_heads, head_dim)
        scale = scale.reshape(batch, sequence_length)
    return payload, scale


def int8_kv_fia(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Run BSND FIA with floating Q and native dynamic INT8 K/V quantization."""
    import torch_npu

    num_heads, head_dim = query.shape[-2:]
    per_channel = query.dtype == torch.float16
    key_int8, key_scale = _quantize_bsnd(key, per_channel=per_channel)
    value_int8, value_scale = _quantize_bsnd(value, per_channel=per_channel)
    quantization_arguments: dict[str, torch.Tensor | int]
    if per_channel:
        quantization_arguments = {"antiquant_scale": torch.stack((key_scale, value_scale)).to(query.dtype)}
    else:
        quantization_arguments = {
            "key_antiquant_scale": key_scale.unsqueeze(0),
            "value_antiquant_scale": value_scale.unsqueeze(0),
            "key_antiquant_mode": 1,
            "value_antiquant_mode": 1,
        }
    output, _ = torch_npu.npu_fused_infer_attention_score(
        query.contiguous(),
        key_int8,
        value_int8,
        num_heads=num_heads,
        num_key_value_heads=num_heads,
        input_layout="BSND",
        scale=head_dim**-0.5,
        pre_tokens=2147483647,
        next_tokens=2147483647,
        sparse_mode=0,
        inner_precise=0,
        softmax_lse_flag=False,
        **quantization_arguments,
    )
    return output


def prepare_int8_fia_value_layout(value: torch.Tensor) -> torch.Tensor:
    if value.dtype == torch.float16:
        # The per-channel quantizer reads a contiguous (H*D, B*S) matrix.
        # This permutation is its own inverse, so the returned view is BSND.
        return value.permute(2, 3, 0, 1).contiguous().permute(2, 3, 0, 1)
    return value.contiguous()


def mxfp8_tile_batched_fia(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    softmax_scale: float,
) -> torch.Tensor:
    """Run dense BSND self-attention with tile-local MXFP8 scales in one TND call."""
    import torch_npu

    from .kv_quant_npu import get_quant_attention_rotation

    batch, length, heads, head_dim = query.shape
    tnd_shape = (batch * length, heads, head_dim)
    rotation = get_quant_attention_rotation(query.device, query.dtype, head_dim)
    quantize = torch_npu.npu_dynamic_mx_quant
    fp8_dtype = torch.float8_e4m3fn
    q, q_scale = quantize(torch.matmul(query, rotation).reshape(tnd_shape), dst_type=fp8_dtype, axis=-1)
    k, k_scale = quantize(torch.matmul(key, rotation).reshape(tnd_shape), dst_type=fp8_dtype, axis=-1)

    # The TND kernel indexes V scales by sequence: each tile has ceil(S / 64)
    # pairs of E8M0 scales. Keep B separate until after quantizing along S so
    # the partial block at the end of one tile cannot reach into the next one.
    v, v_scale = quantize(value.contiguous(), dst_type=fp8_dtype, axis=1)
    sequence_ends = list(range(length, batch * length + 1, length))
    scale_dtype = torch_npu.float8_e8m0fnu
    output, _ = torch_npu.npu_fused_infer_attention_score_v2(
        q,
        k,
        v.reshape(tnd_shape),
        input_layout="TND",
        num_query_heads=heads,
        num_key_value_heads=heads,
        softmax_scale=softmax_scale,
        actual_seq_qlen=sequence_ends,
        actual_seq_kvlen=sequence_ends,
        sparse_mode=0,
        query_quant_mode=6,
        key_quant_mode=6,
        value_quant_mode=8,
        dequant_scale_query=q_scale,
        dequant_scale_key=k_scale,
        dequant_scale_value=v_scale.reshape(-1, heads, head_dim, 2),
        dequant_scale_query_dtype=scale_dtype,
        dequant_scale_key_dtype=scale_dtype,
        dequant_scale_value_dtype=scale_dtype,
        out_dtype=query.dtype,
    )
    return output.reshape(query.shape)
