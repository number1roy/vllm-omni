# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Materialize the FIA value layout at the decoder's QKV projection."""

from collections.abc import Callable
from types import FunctionType, MethodType, SimpleNamespace

import torch
from torch import nn

_NATIVE_FORWARD_NAMES = tuple(
    (
        "shape to_qkv view dim_head torch chunk spatial_parallel get_parallel_state all_to_all_4D "
        "norm_q _vit_norm_input to dtype norm_k apply_rotary_pos_emb perform_attention reshape to_out"
    ).split()
)
_PACKED_ATTENTION_KEYS = ("cu_seqlens", "mask_mod", "block_sparse")


def bind_early_fia_value(
    attention: nn.Module,
    prepare_layout: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    """Adapt the released checkpoint's dense, local Attention.forward."""
    original = attention.forward
    forward = getattr(original, "__func__", None)
    # The NPU RoPE installer can clone this same code with a different RoPE
    # callable in its globals. Keep whatever callable is active on the module.
    if (
        not isinstance(forward, FunctionType)
        or forward.__code__ is not getattr(type(attention).forward, "__code__", None)
        or forward.__code__.co_argcount != 4
        or forward.__code__.co_names != _NATIVE_FORWARD_NAMES
        or forward.__globals__.get("torch") is not torch
    ):
        return

    def chunk_with_early_value(qkv, chunks, *, dim):
        query, key, value = torch.chunk(qkv, chunks, dim=dim)
        if value.dtype in (torch.float16, torch.bfloat16) and value.numel():
            value = prepare_layout(value)
        return query, key, value

    # The supported checkpoint forward uses the torch global only for its
    # QKV split. Keep its norm, RoPE, attention and projection calls intact.
    namespace = dict(forward.__globals__, torch=SimpleNamespace(chunk=chunk_with_early_value))
    patched = FunctionType(forward.__code__, namespace, forward.__name__, forward.__defaults__, forward.__closure__)
    patched.__kwdefaults__ = forward.__kwdefaults__

    def forward_with_early_value(self, hidden_states, rotary_pos_emb=None, pack_info=None):
        pack_info = {} if pack_info is None else pack_info
        if (
            torch.compiler.is_compiling()
            or self.training
            or torch.is_grad_enabled()
            or self.spatial_parallel
            or hidden_states.device.type != "npu"
            or (pack_info and any(pack_info.get(name) is not None for name in _PACKED_ATTENTION_KEYS))
        ):
            return original(hidden_states, rotary_pos_emb, pack_info)
        return patched(self, hidden_states, rotary_pos_emb, pack_info)

    attention.forward = MethodType(forward_with_early_value, attention)
