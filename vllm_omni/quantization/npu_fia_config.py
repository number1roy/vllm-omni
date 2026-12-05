# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Hardware-selected online FIA activation quantization, without weight conversion."""

from typing import TYPE_CHECKING, cast

import torch
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase


class DiffusionNPUFIAConfig(QuantizationConfig):
    """Select FIA quantization through an explicit attention component."""

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return cast(QuantizationMethods, "npu_fia")

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, object]) -> "DiffusionNPUFIAConfig":
        return cls()

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> "QuantizeMethodBase | None":
        return None
