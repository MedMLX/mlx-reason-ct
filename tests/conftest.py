"""Shared fixtures."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from mlx_reason_ct.mlx_model import NativeModel


@pytest.fixture
def bare_native_model() -> Callable[..., NativeModel]:
    """Build a ``NativeModel`` with the state ``__init__`` sets, minus shard loading.

    Tests fill ``weights`` and ``text_inv_freq`` themselves.
    """
    # Keep parser, input and bundle checks runnable without a Metal device.
    from mlx_reason_ct.mlx_model import NativeModel
    from mlx_reason_ct.runtime import import_mlx

    mx = import_mlx()

    def build(precision: str = "bfloat16_matmul") -> NativeModel:
        model = object.__new__(NativeModel)
        model.dtype = mx.bfloat16
        model.precision = precision
        model.quantize = "none"
        model.quantize_bits = None
        model.quantize_group_size = 64
        model.kv_cache_dtype = mx.bfloat16 if precision == "source_bfloat16" else mx.float32
        model.accumulate_float32 = precision == "bfloat16_matmul"
        model.weights = {}
        model.quantized_layers = {}
        model.quantized_embeddings = {}
        return model

    return build
