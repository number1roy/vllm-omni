# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in NPU fused-infer attention for the MiniMax-H3 Video VAE decoder.

Use ``video_vae_fused_infer_attention`` in the model's additional config.
FIA requires nonempty, equal-shape BSND Q/K/V in FP16 or BF16 and unmasked,
non-causal inference. Other calls keep the original attention.
"""

from collections.abc import Mapping
from functools import partial
from logging import Logger
from types import MethodType
from typing import TYPE_CHECKING

import torch

from .ops.vae.dispatch import supports_h3_vae_npu_fia
from .vae_fia_value import bind_early_fia_value

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.platforms.npu.quant.fia import FIAQuantizationPrecision

_CONFIG_KEY = "video_vae_fused_infer_attention"
_STATS_LOG_INTERVAL = 1000


def resolve_video_vae_fused_infer_attention(additional_config: Mapping[str, object] | None) -> bool:
    """Read the MiniMax-H3 launch option without coercing non-boolean values."""
    enabled = (additional_config or {}).get(_CONFIG_KEY, False)
    if not isinstance(enabled, bool):
        raise ValueError(f"additional_config.{_CONFIG_KEY} must be a boolean")
    return enabled


def resolve_h3_vae_fia_quantization(
    config: "QuantizationConfig | None", device: torch.device, *, enabled: bool
) -> "FIAQuantizationPrecision | None":
    """Read the explicit attention component without inheriting weight quantization."""
    from vllm_omni.quantization.component_config import ComponentQuantizationConfig
    from vllm_omni.quantization.npu_fia_config import DiffusionNPUFIAConfig

    if isinstance(config, DiffusionNPUFIAConfig):
        raise ValueError("npu_fia requires an explicit video_vae_attention component")
    if not isinstance(config, ComponentQuantizationConfig):
        return None
    components = config.component_configs
    attention_config = components.get("video_vae_attention")
    if any(
        name.startswith("video_vae_attention.") and (attention_config is not None or child is not None)
        for name, child in components.items()
    ):
        raise ValueError("FIA quantization requires the exact video_vae_attention component")
    if attention_config is None:
        return None
    if not isinstance(attention_config, DiffusionNPUFIAConfig):
        raise ValueError("video_vae_attention requires method='npu_fia'")
    if not enabled:
        raise ValueError("video_vae_attention requires additional_config.video_vae_fused_infer_attention=true")
    if device.type != "npu":
        raise ValueError("Video VAE FIA quantization requires an NPU")
    from vllm_omni.platforms.npu.quant.fia import resolve_npu_fia_precision

    precision = resolve_npu_fia_precision(device)
    if precision == "mxfp8":
        from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl

        FlashAttentionImpl.load_quant_runtime(precision)
    return precision


def _shape_fallback_reason(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> str | None:
    """Return a shape rejection for nonempty, equal BSND self-attention."""
    if query.ndim != 4 or query.shape != key.shape or query.shape != value.shape:
        return "expected matching BSND Q/K/V shapes"
    if 0 in query.shape:
        return "empty Q/K/V"
    return None


def _fallback_reason(
    attn: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    pack_info: Mapping[str, object],
) -> str | None:
    """Return why the fused path cannot run, or None when it can."""
    if attn.training:
        return "training mode"
    if any(t.requires_grad for t in (query, key, value)):
        return "gradient tracking"
    if query.device.type != "npu" or key.device != query.device or value.device != query.device:
        return "non-NPU or mismatched devices"
    if query.dtype not in (torch.float16, torch.bfloat16):
        return f"dtype outside the FP16/BF16 envelope ({query.dtype})"
    if key.dtype != query.dtype or value.dtype != query.dtype:
        return "mismatched Q/K/V dtypes"
    shape_reason = _shape_fallback_reason(query, key, value)
    if shape_reason is not None:
        return shape_reason
    if pack_info.get("cu_seqlens") is not None:
        return "varlen attention"
    if pack_info.get("mask_mod") is not None:
        return "masked attention"
    if pack_info.get("block_sparse") is not None:
        return "block-sparse attention"
    return None


def _fused_infer_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Restore BSND and the checkpoint's nonfinite normalization; operator errors propagate."""
    import torch_npu

    q = query.transpose(1, 2).contiguous()
    k = key.transpose(1, 2).contiguous()
    v = value.transpose(1, 2).contiguous()
    hidden_states, _ = torch_npu.npu_fused_infer_attention_score(
        q,
        k,
        v,
        num_heads=q.shape[1],
        num_key_value_heads=k.shape[1],
        input_layout="BNSD",
        scale=q.shape[-1] ** -0.5,
        pre_tokens=2147483647,
        next_tokens=2147483647,
        sparse_mode=0,
        inner_precise=0,
        softmax_lse_flag=False,
    )
    return hidden_states.transpose(1, 2).nan_to_num(0.0)


def _prepare_float_fia_value_layout(value: torch.Tensor) -> torch.Tensor:
    # Preserve the BSND view while materializing the FIA input in BNSD order.
    return value.transpose(1, 2).contiguous().transpose(1, 2)


def install_vae_npu_fia(
    decoder: torch.nn.Module | None,
    device: torch.device,
    logger: Logger,
    *,
    enabled: bool,
    quantization: "FIAQuantizationPrecision | None" = None,
) -> None:
    """Bind each original attention once before stagers; disabled calls install nothing."""
    if not enabled or not supports_h3_vae_npu_fia(device) or decoder is None:
        return
    precision_label = "int8_kv" if quantization == "int8" else (quantization or "float")
    if getattr(decoder, "_h3_npu_fia_stats", None) is not None:
        if decoder._h3_npu_fia_precision != precision_label:
            raise ValueError("Reload the Video VAE to change its FIA quantization precision")
        return
    blocks = list(getattr(decoder, "transformer_blocks", []))
    if not blocks:
        return
    stats = {"calls": 0, "fallbacks": 0}
    seen_fallback_reasons = set()
    if quantization == "int8":
        from vllm_omni.platforms.npu.quant.fia import prepare_int8_fia_value_layout

        prepare_value_layout = prepare_int8_fia_value_layout
    elif quantization == "mxfp8":
        prepare_value_layout = torch.Tensor.contiguous
    else:
        prepare_value_layout = _prepare_float_fia_value_layout

    def _maybe_log_stats():
        if (stats["calls"] + stats["fallbacks"]) % _STATS_LOG_INTERVAL == 0:
            logger.info("[H3_VAE_NPU_FIA] calls=%d fallbacks=%d", stats["calls"], stats["fallbacks"])

    def wrap(original, attn):
        fused_attention = _fused_infer_attention
        if quantization is not None:
            head_dim = attn.dim_head
            if head_dim < 32 or head_dim % 32 or (quantization == "mxfp8" and head_dim & (head_dim - 1)):
                raise ValueError("Unsupported head dimension for quantized Video VAE FIA")
            if quantization == "int8":
                from vllm_omni.platforms.npu.quant.fia import int8_kv_fia

                fused_attention = int8_kv_fia
            else:
                from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl

                from .vae_mxfp8 import _run_mxfp8_fa

                backend = FlashAttentionImpl(
                    num_heads=attn.heads, head_size=head_dim, softmax_scale=head_dim**-0.5, qkv_layout="BSND"
                )
                fused_attention = partial(_run_mxfp8_fa, backend)

        @torch.compiler.disable
        def perform(attn, query, key, value, pack_info=None):
            pack_info = {} if pack_info is None else pack_info
            reason = _fallback_reason(attn, query, key, value, pack_info)
            if reason is not None:
                stats["fallbacks"] += 1
                if reason not in seen_fallback_reasons:
                    seen_fallback_reasons.add(reason)
                    logger.info("[H3_VAE_NPU_FIA] falling back to the original attention: %s", reason)
                _maybe_log_stats()
                return original(query, key, value, pack_info)
            out = fused_attention(query, key, value)
            if quantization == "mxfp8":
                # The native MXFP8 result is owned by this call.
                out.nan_to_num_(0.0)
            elif quantization is not None:
                out = out.nan_to_num(0.0)
            stats["calls"] += 1
            if stats["calls"] == 1:
                logger.info(
                    "[H3_VAE_NPU_FIA] first fast-path call: shape=%s dtype=%s precision=%s",
                    tuple(query.shape),
                    query.dtype,
                    precision_label,
                )
            _maybe_log_stats()
            return out

        return perform

    attention_wrappers = []
    for block in blocks:
        attn = getattr(block, "attn", None)
        if attn is None or not hasattr(attn, "perform_attention"):
            continue
        attention_wrappers.append((attn, MethodType(wrap(attn.perform_attention, attn), attn)))
    if not attention_wrappers:
        return
    for attn, wrapped_attention in attention_wrappers:
        attn.perform_attention = wrapped_attention
        bind_early_fia_value(attn, prepare_value_layout)
        attn._h3_decoder_fused_infer_attention = True
    decoder._h3_npu_fia_stats = stats
    decoder._h3_npu_fia_precision = precision_label
    logger.info("[H3_VAE_NPU_FIA] installed on %d blocks", len(attention_wrappers))


__all__ = ["install_vae_npu_fia", "resolve_h3_vae_fia_quantization", "resolve_video_vae_fused_infer_attention"]
