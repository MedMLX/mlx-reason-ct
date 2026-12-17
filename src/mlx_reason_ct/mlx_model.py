"""Native Metal Primus, multimodal projection and Qwen3.5 hybrid decoding.

All learned arithmetic runs on Metal, and every learned weight is held as its
exact BF16 value. The source_bfloat16 profile (public source-bf16) preserves
NVIDIA's BF16 cast/cache boundaries. The bfloat16_matmul profile (public
fast-bf16) runs multi-token projections as native BF16 matmuls with FP32
accumulation; its activations, norms, recurrence, attention and caches are FP32,
and single-token steps and the LM head read the BF16 weights through
``bf16_gemv`` in FP32 arithmetic.
Source layouts remain visible in the converted cache.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

if TYPE_CHECKING:
    from mlx_reason_ct import gated_delta, source_arithmetic
    from mlx_reason_ct._native_types import Array, Dtype

import numpy as np
from medmlx_core.typing import MlxRuntime, NeuralRuntime

from mlx_reason_ct.bf16_gemv import gemv
from mlx_reason_ct.chunk_delta import chunk_delta
from mlx_reason_ct.errors import InvalidInputError
from mlx_reason_ct.generation_state import cache_capacity
from mlx_reason_ct.mlx_weights import SHARDS, VISION_SHARD
from mlx_reason_ct.runtime import import_mlx

mx: MlxRuntime = import_mlx()
_nn_module = import_module("mlx.nn")
nn: NeuralRuntime = cast(NeuralRuntime, _nn_module)
_quant_core = cast("_QuantizeCore", import_module("mlx.core"))
# Admit Metal before loading the adapted recurrence kernels.
if not TYPE_CHECKING:
    gated_delta = import_module("mlx_reason_ct.gated_delta")
    source_arithmetic = import_module("mlx_reason_ct.source_arithmetic")

type QuantizeMode = Literal["none", "8bit", "4bit"]
type KVCacheDtype = Literal["float32", "bfloat16"]
type _QWeight = tuple[Array, Array, Array]

QUANTIZE_BITS: dict[str, int | None] = {"none": None, "8bit": 8, "4bit": 4}
QUANTIZE_GROUP_SIZE = 64
KV_CACHE_DTYPES: tuple[KVCacheDtype, ...] = ("float32", "bfloat16")
_EMBED_WEIGHT_NAME = "model.language_model.embed_tokens.weight"
_EMBED_PREFIX = "model.language_model.embed_tokens"
# Keep tiny gated-delta exponential-decay gate projections (<8 MB across all 24 layers)
# unquantized so recurrent decay rates stay numerically faithful.
_SENSITIVE_DECODER_WEIGHT_SUFFIXES = (".in_proj_a.weight", ".in_proj_b.weight")


class _QuantizeCore(Protocol):
    def quantize(
        self,
        w: Array,
        group_size: int | None = None,
        bits: int | None = None,
        mode: str = "affine",
    ) -> tuple[Array, Array, Array]: ...

    def quantized_matmul(
        self,
        x: Array,
        w: Array,
        scales: Array,
        biases: Array | None = None,
        transpose: bool = True,
        group_size: int | None = None,
        bits: int | None = None,
        mode: str = "affine",
    ) -> Array: ...


class _LinearModule(Protocol):
    weight: Array


class _QuantizedTensorHolder(Protocol):
    weight: Array
    scales: Array
    biases: Array | None


class _QuantizedLinear(Protocol):
    weight: Array
    scales: Array
    biases: Array | None
    bits: int
    group_size: int

    def __call__(self, x: Array) -> Array: ...


class _QuantizedEmbedding(Protocol):
    weight: Array
    scales: Array
    biases: Array | None
    bits: int
    group_size: int
    num_embeddings: int
    dims: int

    def __call__(self, x: Array) -> Array: ...

    def as_linear(self, x: Array) -> Array: ...


class _LinearFactory(Protocol):
    def __call__(self, input_dims: int, output_dims: int, bias: bool = True) -> _LinearModule: ...


class _QuantizedLinearFactory(Protocol):
    def from_linear(
        self,
        linear_layer: _LinearModule,
        group_size: int | None = None,
        bits: int | None = None,
        mode: str = "affine",
    ) -> _QuantizedLinear: ...


class _QuantizedEmbeddingFactory(Protocol):
    def __call__(
        self,
        num_embeddings: int,
        dims: int,
        group_size: int | None = None,
        bits: int | None = None,
        mode: str = "affine",
    ) -> _QuantizedEmbedding: ...


_LinearCls = cast(_LinearFactory, _nn_module.Linear)
_QuantizedLinearCls = cast(_QuantizedLinearFactory, _nn_module.QuantizedLinear)
_QuantizedEmbeddingCls = cast(_QuantizedEmbeddingFactory, _nn_module.QuantizedEmbedding)


def _is_quantizable_decoder_weight(name: str, value: Array, group_size: int) -> bool:
    """Whether ``name`` is a Qwen3.5 decoder linear weight eligible for affine quantization."""
    return (
        name.startswith("model.language_model.layers.")
        and name.endswith(".weight")
        and not name.endswith(_SENSITIVE_DECODER_WEIGHT_SUFFIXES)
        and value.ndim == 2
        and value.shape[1] % group_size == 0
    )


def _is_quantizable_embedding_weight(
    name: str, value: Array, *, bits: int, group_size: int
) -> bool:
    """Whether ``name`` is the tied embedding and LM head matrix, quantized in 8-bit mode only.

    On HCC_063 the 8-bit matrix kept all 433 greedy report tokens; the 4-bit one
    changed the first.
    """
    return (
        bits == 8
        and name == _EMBED_WEIGHT_NAME
        and value.ndim == 2
        and value.shape[1] % group_size == 0
    )


def _quantize_linear_weight(
    weight: Array, *, bits: int, group_size: int, evaluate: bool = True
) -> tuple[_QuantizedLinear, tuple[Array, ...]]:
    """Pack a 2D BF16 weight into an ``mlx.nn.QuantizedLinear`` layer."""
    # Construct a 1x1 shell so from_linear does not allocate an unused full random weight matrix.
    shell = _LinearCls(1, 1, bias=False)
    shell.weight = weight
    layer = _QuantizedLinearCls.from_linear(shell, group_size=group_size, bits=bits)
    arrays: tuple[Array, ...] = (
        (layer.weight, layer.scales)
        if layer.biases is None
        else (layer.weight, layer.scales, layer.biases)
    )
    if evaluate:
        mx.eval(*arrays)
    return layer, arrays


def _quantize_embedding_weight(
    weight: Array, *, bits: int, group_size: int, evaluate: bool = True
) -> tuple[_QuantizedEmbedding, tuple[Array, ...]]:
    """Pack the tied BF16 embedding matrix into an ``mlx.nn.QuantizedEmbedding`` layer."""
    # Initialize a minimal (1, group_size) shell so MLX never allocates a random 1.27 GB buffer.
    layer = _QuantizedEmbeddingCls(1, group_size, group_size=group_size, bits=bits)
    qw, qs, qb = _quant_core.quantize(weight, group_size=group_size, bits=bits)
    layer.weight = qw
    layer.scales = qs
    layer.biases = qb
    layer.num_embeddings = int(weight.shape[0])
    layer.dims = int(weight.shape[1])
    arrays: tuple[Array, ...] = (layer.weight, layer.scales, qb)
    if evaluate:
        mx.eval(*arrays)
    return layer, arrays


def _quantized_layer_nbytes(layer: _QuantizedTensorHolder) -> int:
    total = int(layer.weight.nbytes) + int(layer.scales.nbytes)
    if layer.biases is not None:
        total += int(layer.biases.nbytes)
    return total


def _rms_fp32(x: Array, weight: Array) -> Array:
    fp = x.astype(mx.float32)
    value = fp * mx.rsqrt(mx.mean(fp * fp, axis=-1, keepdims=True) + 1e-6)
    return value * (1 + weight.astype(mx.float32))


def _silu_fp32(x: Array) -> Array:
    fp = x.astype(mx.float32)
    return (fp / (1 + mx.exp(-fp))).astype(x.dtype)


def _sigmoid_fp32(x: Array) -> Array:
    return (1 / (1 + mx.exp(-x.astype(mx.float32)))).astype(x.dtype)


def _gemv_step(x: Array, weight: Array) -> Array:
    return mx.reshape(gemv(mx.reshape(x, (-1,)), weight), (*x.shape[:-1], -1))


def _rotary_fp32(x: Array, positions: Array, inv_freq: Array) -> Array:
    phase = positions.astype(mx.float32)[..., None] * inv_freq
    channels = [0 if j % 3 == 0 or (j >= 30 and j % 3 == 2) else j % 3 for j in range(32)]
    freqs = mx.stack([phase[axis, ..., j] for j, axis in enumerate(channels)], axis=-1)
    freqs = mx.concatenate([freqs, freqs], axis=-1)
    cos, sin = mx.cos(freqs).astype(x.dtype)[:, None], mx.sin(freqs).astype(x.dtype)[:, None]
    head, tail = x[..., :64], x[..., 64:]
    rotated = mx.concatenate([-head[..., 32:], head[..., :32]], axis=-1)
    return mx.concatenate([head * cos + rotated * sin, tail], axis=-1)


def _qproj_step(
    x: Array, qweight: _QWeight, bits: int, group_size: int
) -> Array:
    weight, scales, biases = qweight
    return _quant_core.quantized_matmul(
        x.astype(mx.bfloat16),
        weight,
        scales,
        biases,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode="affine",
    ).astype(mx.float32)


def _linear_layer_impl[W](
    proj: Callable[[Array, W], Array],
    x: Array,
    conv: Array,
    recurrent: Array,
    w_in_norm: Array,
    w_qkv: W,
    w_conv: Array,
    w_a: Array,
    w_b: Array,
    dt_bias: Array,
    a_log: Array,
    w_norm: Array,
    w_z: W,
    w_out: W,
    w_post_norm: Array,
    w_gate: W,
    w_up: W,
    w_down: W,
) -> tuple[Array, Array, Array]:
    h = _rms_fp32(x, w_in_norm)
    qkv = proj(h, w_qkv)
    conv_input = mx.concatenate([conv, qkv], axis=1)
    new_conv = mx.contiguous(conv_input[:, -3:])
    qkv = _silu_fp32(
        mx.conv1d(conv_input, mx.transpose(w_conv.astype(qkv.dtype), (0, 2, 1)), groups=8192)
    )
    q, k, v = mx.split(qkv, [2048, 4096], axis=-1)
    q, k = mx.reshape(q, (1, 1, 16, 128)), mx.reshape(k, (1, 1, 16, 128))
    v = mx.reshape(v, (1, 1, 32, 128))
    q = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6) * (128**-0.5)
    k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    a = _gemv_step(h, w_a) + dt_bias.astype(mx.float32)
    beta = _sigmoid_fp32(_gemv_step(h, w_b))
    softplus = mx.where(a > 20, a, mx.log1p(mx.exp(a)))
    log_decay = -mx.exp(a_log.astype(mx.float32)) * softplus
    attn_h, new_rec = gated_delta.gated_delta_kernel(
        q, k, v, mx.exp(log_decay), beta, recurrent
    )
    attn_h = (attn_h * mx.rsqrt(mx.mean(attn_h * attn_h, axis=-1, keepdims=True) + 1e-6)) * w_norm
    z = mx.reshape(proj(h, w_z), (1, 1, 32, 128))
    attn_h = attn_h * _silu_fp32(z)
    x = x + proj(mx.reshape(attn_h, (1, 1, -1)), w_out)
    ffn_h = _rms_fp32(x, w_post_norm)
    x = x + proj(_silu_fp32(proj(ffn_h, w_gate)) * proj(ffn_h, w_up), w_down)
    return x, new_conv, new_rec


@mx.compile
def _compiled_linear_layer(
    x: Array,
    conv: Array,
    recurrent: Array,
    w_in_norm: Array,
    w_qkv: Array,
    w_conv: Array,
    w_a: Array,
    w_b: Array,
    dt_bias: Array,
    a_log: Array,
    w_norm: Array,
    w_z: Array,
    w_out: Array,
    w_post_norm: Array,
    w_gate: Array,
    w_up: Array,
    w_down: Array,
) -> tuple[Array, Array, Array]:
    return _linear_layer_impl(
        _gemv_step,
        x,
        conv,
        recurrent,
        w_in_norm,
        w_qkv,
        w_conv,
        w_a,
        w_b,
        dt_bias,
        a_log,
        w_norm,
        w_z,
        w_out,
        w_post_norm,
        w_gate,
        w_up,
        w_down,
    )


@lru_cache(maxsize=4)
def _compiled_quantized_linear_layer(
    bits: int, group_size: int
) -> Callable[..., tuple[Array, Array, Array]]:
    def proj(inp: Array, qw: _QWeight) -> Array:
        return _qproj_step(inp, qw, bits, group_size)

    @mx.compile
    def step(
        x: Array,
        conv: Array,
        recurrent: Array,
        w_in_norm: Array,
        w_qkv: _QWeight,
        w_conv: Array,
        w_a: Array,
        w_b: Array,
        dt_bias: Array,
        a_log: Array,
        w_norm: Array,
        w_z: _QWeight,
        w_out: _QWeight,
        w_post_norm: Array,
        w_gate: _QWeight,
        w_up: _QWeight,
        w_down: _QWeight,
    ) -> tuple[Array, Array, Array]:
        return _linear_layer_impl(
            proj,
            x,
            conv,
            recurrent,
            w_in_norm,
            w_qkv,
            w_conv,
            w_a,
            w_b,
            dt_bias,
            a_log,
            w_norm,
            w_z,
            w_out,
            w_post_norm,
            w_gate,
            w_up,
            w_down,
        )

    return step


def _full_qkv_impl[W](
    proj: Callable[[Array, W], Array],
    x: Array,
    positions: Array,
    inv_freq: Array,
    w_in_norm: Array,
    w_q: W,
    w_qn: Array,
    w_k: W,
    w_kn: Array,
    w_v: W,
) -> tuple[Array, Array, Array, Array]:
    h = _rms_fp32(x, w_in_norm)
    q, gate = mx.split(mx.reshape(proj(h, w_q), (1, 1, 16, 512)), 2, axis=-1)
    q = mx.transpose(_rms_fp32(q, w_qn), (0, 2, 1, 3))
    k = mx.transpose(_rms_fp32(mx.reshape(proj(h, w_k), (1, 1, 4, 256)), w_kn), (0, 2, 1, 3))
    v = mx.transpose(mx.reshape(proj(h, w_v), (1, 1, 4, 256)), (0, 2, 1, 3))
    return _rotary_fp32(q, positions, inv_freq), _rotary_fp32(k, positions, inv_freq), v, gate


@mx.compile
def _compiled_full_qkv(
    x: Array,
    positions: Array,
    inv_freq: Array,
    w_in_norm: Array,
    w_q: Array,
    w_qn: Array,
    w_k: Array,
    w_kn: Array,
    w_v: Array,
) -> tuple[Array, Array, Array, Array]:
    return _full_qkv_impl(
        _gemv_step, x, positions, inv_freq, w_in_norm, w_q, w_qn, w_k, w_kn, w_v
    )


@lru_cache(maxsize=4)
def _compiled_quantized_full_qkv(
    bits: int, group_size: int
) -> Callable[..., tuple[Array, Array, Array, Array]]:
    def proj(inp: Array, qw: _QWeight) -> Array:
        return _qproj_step(inp, qw, bits, group_size)

    @mx.compile
    def step(
        x: Array,
        positions: Array,
        inv_freq: Array,
        w_in_norm: Array,
        w_q: _QWeight,
        w_qn: Array,
        w_k: _QWeight,
        w_kn: Array,
        w_v: _QWeight,
    ) -> tuple[Array, Array, Array, Array]:
        return _full_qkv_impl(proj, x, positions, inv_freq, w_in_norm, w_q, w_qn, w_k, w_kn, w_v)

    return step


@mx.compile
def _compiled_full_kv_sdpa(
    q: Array,
    k: Array,
    v: Array,
    k_buf: Array,
    v_buf: Array,
    offset_arr: Array,
) -> tuple[Array, Array, Array]:
    k_buf = mx.slice_update(k_buf, k, offset_arr, axes=[2])
    v_buf = mx.slice_update(v_buf, v, offset_arr, axes=[2])
    mask = mx.arange(k_buf.shape[2])[None, :] <= offset_arr
    attn = mx.fast.scaled_dot_product_attention(q, k_buf, v_buf, scale=256**-0.5, mask=mask)
    return attn, k_buf, v_buf


@mx.compile
def _compiled_full_kv_sdpa_bf16(
    q: Array,
    k: Array,
    v: Array,
    k_buf: Array,
    v_buf: Array,
    offset_arr: Array,
) -> tuple[Array, Array, Array]:
    k_buf = mx.slice_update(k_buf, k.astype(mx.bfloat16), offset_arr, axes=[2])
    v_buf = mx.slice_update(v_buf, v.astype(mx.bfloat16), offset_arr, axes=[2])
    mask = mx.arange(k_buf.shape[2])[None, :] <= offset_arr
    attn = mx.fast.scaled_dot_product_attention(
        q.astype(mx.bfloat16), k_buf, v_buf, scale=256**-0.5, mask=mask
    ).astype(mx.float32)
    return attn, k_buf, v_buf


def _full_post_impl[W](
    proj: Callable[[Array, W], Array],
    x: Array,
    attn: Array,
    gate: Array,
    w_o: W,
    w_post_norm: Array,
    w_gate: W,
    w_up: W,
    w_down: W,
) -> Array:
    h_attn = mx.reshape(mx.transpose(attn, (0, 2, 1, 3)), (1, 1, -1))
    x = x + proj(h_attn * _sigmoid_fp32(mx.reshape(gate, (1, 1, -1))), w_o)
    ffn_h = _rms_fp32(x, w_post_norm)
    return x + proj(_silu_fp32(proj(ffn_h, w_gate)) * proj(ffn_h, w_up), w_down)


@mx.compile
def _compiled_full_post(
    x: Array,
    attn: Array,
    gate: Array,
    w_o: Array,
    w_post_norm: Array,
    w_gate: Array,
    w_up: Array,
    w_down: Array,
) -> Array:
    return _full_post_impl(_gemv_step, x, attn, gate, w_o, w_post_norm, w_gate, w_up, w_down)


@lru_cache(maxsize=4)
def _compiled_quantized_full_post(bits: int, group_size: int) -> Callable[..., Array]:
    def proj(inp: Array, qw: _QWeight) -> Array:
        return _qproj_step(inp, qw, bits, group_size)

    @mx.compile
    def step(
        x: Array,
        attn: Array,
        gate: Array,
        w_o: _QWeight,
        w_post_norm: Array,
        w_gate: _QWeight,
        w_up: _QWeight,
        w_down: _QWeight,
    ) -> Array:
        return _full_post_impl(proj, x, attn, gate, w_o, w_post_norm, w_gate, w_up, w_down)

    return step


_compiled_final_rms = mx.compile(_rms_fp32)
# One fused kernel: unfused, a prompt-length SiLU holds four FP32 temporaries.
_compiled_silu = mx.compile(_silu_fp32)
# One fused kernel: unfused, a prompt-length sigmoid holds three FP32 temporaries.
_compiled_sigmoid = mx.compile(_sigmoid_fp32)


@mx.compile
def _compiled_linear_gate(h: Array, w_norm: Array, z_bf16: Array) -> Array:
    fp = h.astype(mx.float32)
    inverse = mx.rsqrt(mx.mean(fp * fp, axis=-1, keepdims=True) + 1e-6)
    return fp * inverse * w_norm * _silu_fp32(z_bf16.astype(mx.float32))


@dataclass
class DecoderCache:
    """One request's full-attention KV and linear-attention convolution/state.

    ``layers`` holds one dict per decoder layer. Full-attention layers store
    ``k`` and ``v`` of shape ``(B, 4, tokens, 256)``. Linear-attention layers store
    ``conv`` of shape ``(B, 3, 8192)`` (the last three pre-convolution inputs) and
    ``recurrent`` of shape ``(B, 32, 128, 128)`` in (V, K) order. ``offset`` is the
    number of tokens already decoded. With ``kv_chunk_size > 0``, the KV token
    axis is allocated capacity; only ``:offset`` is valid. Attention never sees
    the unused tail. Capacity grows by chunk multiples, without evicting tokens.
    The recurrent state is stored in BF16 for ``source_bfloat16`` and FP32 for
    ``bfloat16_matmul``. An exact prompt snapshot can keep the original BF16
    values of a bias-free V projection until the next question.
    """

    layers: list[dict[str, Array]] = field(default_factory=lambda: [{} for _ in range(32)])
    offset: int = 0
    kv_chunk_size: int = 0

    def clone(self) -> DecoderCache:
        """Snapshot array handles before continuation; updates use independent handles.

        MLX shares the evaluated backing buffers until an update needs a copy.
        A distinct array object per entry prevents Python indexed assignment from
        replacing the prefix snapshot's array handles.
        """
        return DecoderCache(
            [{name: mx.array(value) for name, value in layer.items()} for layer in self.layers],
            self.offset,
            self.kv_chunk_size,
        )

    @property
    def nbytes(self) -> int:
        """Total bytes held by all cached arrays."""
        return sum(int(array.nbytes) for layer in self.layers for array in layer.values())

    def arrays(self) -> list[Array]:
        """All cached arrays, for evaluation or size accounting."""
        return [array for layer in self.layers for array in layer.values()]


class NativeModel:
    """Pinned 3D network with bounded attention and feed-forward workspaces.

    ``precision`` is a native profile name (``bfloat16_matmul`` or
    ``source_bfloat16``), not the public API name; see the module docstring.
    Weights are loaded from the converted FP32 shards and stored as BF16, which
    holds the source values exactly.
    """

    delta = gated_delta

    def __init__(
        self,
        model_dir: Path,
        *,
        precision: str = "bfloat16_matmul",
        ffn_output_policy: Literal["bounded", "concatenate"] = "bounded",
        quantize: QuantizeMode = "none",
        kv_cache_dtype: KVCacheDtype | None = None,
    ) -> None:
        """Load the generation config and FP32 shards, then store weights as BF16 or quantized.

        Rejects unknown native profile names, unsupported quantization combinations,
        and cache tensors that are not FP32. ``quantize`` opts into native MLX affine
        8-bit or 4-bit quantization (group size 64) for Qwen3.5 language decoder linear
        projections, and in 8-bit mode the tied ``embed_tokens`` matrix, while keeping the
        vision encoder, norms, convolutions, and recurrent decay gates in BF16/FP32.
        ``kv_cache_dtype``
        selects FP32 or BF16 KV storage under ``bfloat16_matmul`` (defaulting to BF16
        when quantized, FP32 otherwise). ``bounded`` fills one FFN residual destination;
        ``concatenate`` retains all chunk outputs until concatenation for throughput
        comparisons.
        """
        if precision not in {"bfloat16_matmul", "source_bfloat16"}:
            raise InvalidInputError("Unsupported NV-Reason-CT precision profile")
        if ffn_output_policy not in {"bounded", "concatenate"}:
            raise InvalidInputError("ffn_output_policy must be bounded or concatenate")
        if quantize not in QUANTIZE_BITS:
            raise InvalidInputError("quantize must be none, 8bit, or 4bit")
        if quantize != "none" and precision != "bfloat16_matmul":
            raise InvalidInputError("LLM weight quantization requires precision='fast-bf16'")
        if kv_cache_dtype is not None and kv_cache_dtype not in KV_CACHE_DTYPES:
            raise InvalidInputError("kv_cache_dtype must be float32, bfloat16, or None")
        if precision == "source_bfloat16" and kv_cache_dtype == "float32":
            raise InvalidInputError(
                "precision='source-bf16' uses native BF16 KV caches; omit kv_cache_dtype "
                "or choose bfloat16"
            )
        self.ffn_output_policy = ffn_output_policy
        self.dtype: Dtype = mx.bfloat16
        self.precision: str = precision
        self.quantize: QuantizeMode = quantize
        self.quantize_bits: int | None = QUANTIZE_BITS[quantize]
        self.quantize_group_size: int = QUANTIZE_GROUP_SIZE
        if precision == "source_bfloat16":
            self.kv_cache_dtype: Dtype = mx.bfloat16
        elif kv_cache_dtype is not None:
            self.kv_cache_dtype = mx.bfloat16 if kv_cache_dtype == "bfloat16" else mx.float32
        else:
            self.kv_cache_dtype = mx.bfloat16 if self.quantize_bits is not None else mx.float32
        self._vision_available = True
        # bfloat16_matmul keeps activations, norms, recurrence and (by default) caches
        # in FP32 and feeds learned projections to native BF16 or quantized matmuls.
        self.accumulate_float32: bool = precision == "bfloat16_matmul"
        self._model_dir = model_dir
        self.weights: dict[str, Array] = {}
        self.quantized_layers: dict[str, _QuantizedLinear] = {}
        self.quantized_embeddings: dict[str, _QuantizedEmbedding] = {}
        for shard in SHARDS:
            loaded = self._read_shard(shard, evaluate=self.quantize_bits is None)
            names = tuple(loaded)
            self.weights.update(loaded)
            del loaded
            if self.quantize_bits is not None:
                _, created = self._quantize_candidates(
                    names, bits=self.quantize_bits, group_size=self.quantize_group_size
                )
                remaining = [self.weights[name] for name in names if name in self.weights]
                batch = [*created, *remaining]
                if batch:
                    mx.eval(*batch)
                del created, remaining, batch
        if self.quantize_bits is not None:
            mx.clear_cache()
        self.delta = gated_delta
        self.eos_ids: tuple[int, ...] = tuple(
            json.loads((model_dir / "generation_config.json").read_text())["eos_token_id"]
        )
        self.vision_sin: Array
        self.vision_cos: Array
        self.vision_sin, self.vision_cos = self._vision_constants()
        # The source constructs this non-learned buffer on the host before transfer.
        # Metal pow differs by one ULP at six frequencies, magnified by positions.
        self.text_inv_freq: Array = mx.array(
            1 / np.power(np.float32(10000000), np.arange(0, 64, 2, dtype=np.float32) / 64)
        )

    def release_vision(self) -> None:
        """Release this model's visual weights/constants after its embeddings are evaluated.

        The decoder remains reusable. Further image encoding is rejected until
        :meth:`restore_vision` reloads them.
        Shared source-arithmetic lookup tables remain owned by their bounded cache.
        """
        if not self._vision_available:
            return
        for name in list(self.weights):
            if name.startswith("model.vision3d."):
                del self.weights[name]
        del self.vision_sin, self.vision_cos
        self._vision_available = False

    def restore_vision(self) -> None:
        """Reload the visual weights and constants that :meth:`release_vision` dropped.

        Reads only the vision shard (0.59 GB FP32, kept as 0.29 GB BF16); the
        decoder weights are left as they are. Does nothing while they are loaded.
        """
        if self._vision_available:
            return
        self.weights.update(self._read_shard(VISION_SHARD))
        self.vision_sin, self.vision_cos = self._vision_constants()
        self._vision_available = True

    def _read_shard(self, shard: str, *, evaluate: bool = True) -> dict[str, Array]:
        """Read one FP32 shard of the bundle and return its tensors cast to BF16."""
        loaded = cast("dict[str, Array]", mx.load(str(self._model_dir / "mlx" / shard)))
        for name, value in loaded.items():
            if value.dtype != mx.float32:
                raise InvalidInputError(f"Native cache must store FP32 tensors: {name}")
            # Every learned weight is a widened BF16 value, so BF16 storage is
            # lossless; FP32 arithmetic widens it again (see bf16_gemv).
            loaded[name] = value.astype(mx.bfloat16)
        # Materialize per shard so the FP32 tensors are never all held at once.
        if evaluate and loaded:
            mx.eval(*loaded.values())
        return loaded

    def _vision_constants(self) -> tuple[Array, Array]:
        """Return the vision rotary ``(sin, cos)`` for this profile, each ``(13824, 72)`` FP32."""
        if self.precision == "source_bfloat16":
            return source_arithmetic.vision_constants()
        # Primus uses 12 frequencies on each of three axes, interleaved pairs, and
        # builds FP32 rotary constants even with BF16 learned weights.
        coords = np.indices((24, 24, 24), dtype=np.float32).reshape(3, -1).T
        inv = 1 / np.power(np.float32(10000), np.arange(12, dtype=np.float32) / 12)
        phase = (coords[..., None] * inv).reshape(13824, 36).repeat(2, axis=-1)
        return mx.array(np.sin(phase)), mx.array(np.cos(phase))

    def _ffn_residual(
        self, x: Array, h: Array, rows: int, project: Callable[[Array], Array], *,
        scale: Array | None = None, offset: int = 0,
    ) -> Array:
        """Fill a residual destination without retaining a full collection of FFN outputs.

        Row sizes and projection arithmetic belong to the caller. ``concatenate``
        retains the historical storage schedule for throughput comparisons; the
        bounded policy evaluates each destination update before advancing.
        """
        if scale is not None and self.accumulate_float32:
            scale = scale.astype(mx.float32)

        def add(part: Array, residual: Array) -> Array:
            if scale is None:
                return residual + part
            if self.accumulate_float32:
                part = part.astype(mx.float32)
            return residual + scale * part

        # Keep the last (potentially very short) projection at its original
        # width when the saved prompt ends inside a feed-forward chunk.
        first = -(offset % rows)
        if h.shape[1] <= first + rows:
            return add(project(h), x)
        spans = [
            (max(0, origin), min(origin + rows, h.shape[1]))
            for origin in range(first, h.shape[1], rows)
        ]
        if self.ffn_output_policy == "concatenate":
            parts: list[Array] = []
            for start, stop in spans:
                part = project(h[:, start:stop])
                mx.eval(part)
                parts.append(part)
            return add(mx.concatenate(parts, axis=1), x)
        result: Array | None = None
        for start, stop in spans:
            part = project(h[:, start:stop])
            # Submit the projection boundary without a second blocking wait.
            mx.async_eval(part)
            value = add(part, x[:, start:stop])
            if result is None:
                result = mx.zeros(x.shape, dtype=value.dtype)
            result[:, start:stop] = value
            mx.eval(result)
        assert result is not None
        return result

    @staticmethod
    def silu(x: Array) -> Array:
        """Apply SiLU in FP32 with ATen's direct division, then cast to the input dtype."""
        if x.dtype == mx.bfloat16:
            return source_arithmetic.silu(x)
        # ATen's SiLU divides directly; x * sigmoid(x) rounds twice in FP32.
        return _compiled_silu(x)

    @staticmethod
    def sigmoid(x: Array) -> Array:
        """Apply sigmoid with FP32 opmath and one cast back to the input dtype."""
        if x.dtype == mx.bfloat16:
            return source_arithmetic.sigmoid(x)
        # ATen computes BF16 activations in opmath FP32, then casts once.
        return _compiled_sigmoid(x)

    @staticmethod
    def gelu(x: Array) -> Array:
        """Apply the exact erf GELU in FP32, then cast back to the input dtype."""
        return nn.gelu(x.astype(mx.float32)).astype(x.dtype)

    def _quantized_layer(self, name: str) -> _QuantizedLinear | None:
        return self.quantized_layers.get(name)

    def _quantize_candidates(
        self, names: Iterable[str], *, bits: int, group_size: int
    ) -> tuple[int, list[Array]]:
        if bits not in {4, 8}:
            raise InvalidInputError(f"Unsupported quantization bit width: {bits}")
        layers = self.quantized_layers
        embeddings = self.quantized_embeddings
        created: list[Array] = []
        converted = 0
        for name in list(names):
            value = self.weights.get(name)
            if value is None:
                continue
            prefix = name.removesuffix(".weight")
            if _is_quantizable_decoder_weight(name, value, group_size):
                ql, arrays = _quantize_linear_weight(
                    value, bits=bits, group_size=group_size, evaluate=False
                )
                layers[prefix] = ql
            elif _is_quantizable_embedding_weight(name, value, bits=bits, group_size=group_size):
                qe, arrays = _quantize_embedding_weight(
                    value, bits=bits, group_size=group_size, evaluate=False
                )
                embeddings[prefix] = qe
            else:
                continue
            del self.weights[name]
            created.extend(arrays)
            converted += 1
        if converted:
            self.quantize = "4bit" if bits == 4 else "8bit"
            self.quantize_bits = bits
            self.quantize_group_size = group_size
            self._compile_ready = None
        return converted, created

    def quantize_decoder_weights(
        self, *, bits: int, group_size: int = QUANTIZE_GROUP_SIZE
    ) -> int:
        """Quantize eligible decoder linear weights, and at 8 bits ``embed_tokens``, in place.

        Each converted linear weight moves into ``self.quantized_layers`` (and an 8-bit
        tied ``embed_tokens.weight`` into ``self.quantized_embeddings``), dropping the BF16
        tensor immediately and evaluating newly quantized buffers in one batch. Vision
        weights, norms, convolutions and decay gates stay unquantized.
        """
        converted, created = self._quantize_candidates(
            tuple(self.weights), bits=bits, group_size=group_size
        )
        if created:
            mx.eval(*created)
        return converted

    def weight_nbytes(self) -> int:
        """Return total resident weight bytes across dense and quantized tensors."""
        total = sum(int(tensor.nbytes) for tensor in self.weights.values())
        total += sum(_quantized_layer_nbytes(layer) for layer in self.quantized_layers.values())
        return total + sum(
            _quantized_layer_nbytes(layer) for layer in self.quantized_embeddings.values()
        )

    def _project_bf16(self, x: Array, name: str) -> Array:
        """Project ``x`` in BF16 using a quantized layer when present, else BF16 matmul."""
        ql = self._quantized_layer(name)
        if ql is not None:
            return ql(x.astype(mx.bfloat16))
        return x.astype(mx.bfloat16) @ self.weights[name + ".weight"].T

    def linear(self, x: Array, name: str, *, source_length: int | None = None) -> Array:
        """Apply the named linear layer (``x @ W.T`` plus optional bias) to ``(B, T, in)``.

        ``source_length`` is the row count of the unchunked activation. Callers that
        process ``x`` in row chunks pass it so the source-BF16 projection partitioning,
        which depends on the full row count, is chosen as in the unchunked source run.
        """
        ql = self._quantized_layer(name)
        if ql is not None:
            bias = self.weights.get(name + ".bias")
            product = ql(x.astype(mx.bfloat16)).astype(mx.float32)
            return product if bias is None else product + bias.astype(mx.float32)
        weight = self.weights[name + ".weight"]
        bias = self.weights.get(name + ".bias")
        rows = x.shape[-2] if source_length is None else source_length
        if self.precision == "source_bfloat16":
            if (
                x.shape[:-1] == (1, 1)
                and rows == 1
                and tuple(reversed(weight.shape)) in source_arithmetic.OBSERVED_LANES
            ):
                assert bias is None
                return source_arithmetic.cached_projection(x, weight)
            decoder_projection = name.endswith(
                (
                    ".in_proj_qkv",
                    ".in_proj_a",
                    ".in_proj_b",
                    ".in_proj_z",
                    ".mlp.gate_proj",
                    ".mlp.up_proj",
                    ".mlp.down_proj",
                    ".linear_attn.out_proj",
                    ".self_attn.q_proj",
                    ".self_attn.k_proj",
                    ".self_attn.v_proj",
                    ".self_attn.o_proj",
                )
            )
            if name.startswith("model.vision3d.") or decoder_projection:
                slices = (
                    2
                    if rows >= 13824 and name.endswith((".in_proj_a", ".in_proj_b"))
                    else 3
                    if rows >= 13824 and name.endswith(".mlp.down_proj")
                    else 1
                )
                sliced = name.endswith(
                    (
                        ".mlp.down_proj",
                        ".linear_attn.out_proj",
                        ".self_attn.k_proj",
                        ".self_attn.v_proj",
                        ".self_attn.o_proj",
                    )
                )
                return source_arithmetic.projection(
                    x,
                    weight,
                    bias=bias,
                    slices=slices,
                    sliced=sliced,
                )
        if (
            bias is None
            and x.dtype == mx.float32
            and weight.dtype == mx.bfloat16
            and math.prod(x.shape[:-1]) == 1
        ):
            # One FP32 row against BF16-stored weights: the bandwidth-bound decode
            # step, bit-identical to the FP32 matmul on widened weights.
            return mx.reshape(gemv(mx.reshape(x, (-1,)), weight), (*x.shape[:-1], -1))
        if not self.accumulate_float32:
            raise InvalidInputError(f"No source-BF16 projection is defined for {name}")
        # BF16 operands with MLX's FP32 accumulation; the product is rounded to
        # BF16 once, as the source GPU's BF16 linear layers do, then widened.
        product = (x.astype(mx.bfloat16) @ weight.T).astype(mx.float32)
        return product if bias is None else product + bias.astype(mx.float32)

    def norm(self, x: Array, name: str, eps: float = 1e-5) -> Array:
        """Apply the named LayerNorm in FP32 opmath, then cast to the working dtype.

        Returns FP32 for the profile that accumulates in FP32, otherwise the input
        dtype. Widths 864 and 2304 under ``source_bfloat16`` use the source-exact kernel.
        """
        if x.dtype == mx.bfloat16 and not self.accumulate_float32 and x.shape[-1] in (864, 2304):
            return source_arithmetic.layernorm(
                x,
                self.weights[name + ".weight"],
                self.weights[name + ".bias"],
                eps,
            )
        # CUDA LayerNorm keeps statistics and affine arithmetic in opmath FP32.
        # MLX's BF16 affine path rounds before the source's single output cast.
        dtype = mx.float32 if self.accumulate_float32 else x.dtype
        return mx.fast.layer_norm(
            x.astype(mx.float32),
            self.weights[name + ".weight"].astype(mx.float32),
            self.weights[name + ".bias"].astype(mx.float32),
            eps,
        ).astype(dtype)

    def rms(self, x: Array, name: str) -> Array:
        """Apply the named Qwen RMSNorm in FP32 with epsilon 1e-6.

        The learned weight is a zero-centered offset applied as ``1 + w``. Returns FP32
        for the profile that accumulates in FP32, otherwise the input dtype.
        """
        # Qwen's learned weight is a zero-centered offset; addition is FP32.
        fp = x.astype(mx.float32)
        if self.precision == "source_bfloat16" and x.shape[-1] in (128, 256, 2560):
            value = fp * source_arithmetic.rsqrt(source_arithmetic.mean_square(fp * fp) + 1e-6)
        else:
            value = fp * mx.rsqrt(mx.mean(fp * fp, axis=-1, keepdims=True) + 1e-6)
        dtype = mx.float32 if self.accumulate_float32 else x.dtype
        return (value * (1 + self.weights[name + ".weight"].astype(mx.float32))).astype(dtype)

    @staticmethod
    def attention(q: Array, k: Array, v: Array, *, causal: bool, offset: int = 0) -> Array:
        """Scaled dot-product attention on ``(B, heads, tokens, head_dim)`` arrays.

        ``k`` and ``v`` may have fewer heads than ``q`` (grouped-query attention).
        With ``causal``, query ``i`` attends to keys ``0..offset + i``, where
        ``offset`` is the number of cached keys before the first query.
        """
        if q.dtype == mx.bfloat16:
            return source_arithmetic.attention(q, k, v, causal=causal, offset=offset)
        scale = q.shape[-1] ** -0.5
        if q.shape[2] > 1:
            # One fused call over all queries: measured bit-identical to 256-query
            # blocks on Metal, and the score matrix is never materialized. "causal" is aligned
            # lower-right, which is query i -> keys 0..offset + i when the keys
            # are exactly the cached prefix plus this call's tokens.
            if causal and k.shape[2] != offset + q.shape[2]:
                raise InvalidInputError("Causal attention keys must cover offset plus queries")
            return mx.fast.scaled_dot_product_attention(
                q, k, v, scale=scale, mask="causal" if causal else None, force_fused=True
            )
        mask = mx.arange(k.shape[2])[None, :] <= offset if causal else None
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)

    @staticmethod
    def _attention_fast_bf16(
        q: Array, k: Array, v: Array, *, causal: bool, offset: int = 0
    ) -> Array:
        """Native Metal BF16 SDPA for fast-bf16 with BF16 KV storage, returning FP32."""
        q_bf16 = q.astype(mx.bfloat16)
        scale = q.shape[-1] ** -0.5
        if q.shape[2] > 1:
            if causal and k.shape[2] != offset + q.shape[2]:
                raise InvalidInputError("Causal attention keys must cover offset plus queries")
            return mx.fast.scaled_dot_product_attention(
                q_bf16, k, v, scale=scale, mask="causal" if causal else None, force_fused=True
            ).astype(mx.float32)
        mask = mx.arange(k.shape[2])[None, :] <= offset if causal else None
        return mx.fast.scaled_dot_product_attention(
            q_bf16, k, v, scale=scale, mask=mask
        ).astype(mx.float32)

    def vision(self, pixels: Array) -> tuple[Array, Array]:
        """Encode one CT crop into visual features and decoder-space embeddings.

        Args:
            pixels: ``(1, 1, 192, 192, 192)`` array, laid out ``(B, C, Z, Y, X)``.
                Values are expected to be HU clipped to [-1000, 1000] and divided
                by 1000; only the shape is checked.

        Returns:
            ``(features, embeddings)`` with shapes ``(1, 13824, 864)`` and
            ``(1, 13824, 2560)``. Tokens follow the 24 x 24 x 24 patch grid in
            ``(Z, Y, X)`` row-major order, one per 8 x 8 x 8 patch.

        Raises:
            InvalidInputError: Visual weights were released, or ``pixels`` has another shape.
        """
        if not self._vision_available:
            raise InvalidInputError("Visual weights were released; restore them to encode a CT")
        if pixels.shape != (1, 1, 192, 192, 192):
            raise InvalidInputError("NV-Reason-CT vision expects a single 192-cubed CZYX CT")
        prefix = "model.vision3d.sub_vision"
        # Non-overlapping Conv3d is exactly a flattened patch projection.
        x = mx.reshape(pixels.astype(self.dtype), (1, 1, 24, 8, 24, 8, 24, 8))
        x = mx.reshape(mx.transpose(x, (0, 2, 4, 6, 1, 3, 5, 7)), (1, 13824, 512))
        weight = mx.reshape(self.weights[prefix + ".down_projection.proj.weight"], (864, 512))
        # CUDA Conv3d rounds its convolution before adding the channel bias.
        x = (
            source_arithmetic.convolution(x, weight)
            if self.precision == "source_bfloat16"
            else x @ weight.T
        ) + self.weights[prefix + ".down_projection.proj.bias"]
        if self.accumulate_float32:
            x = x.astype(mx.float32)
        for i in range(16):
            p = f"{prefix}.eva.blocks.{i}"
            h = self.norm(x, p + ".norm1")
            q, k, v = [
                mx.transpose(
                    mx.reshape(self.linear(h, p + f".attn.{s}_proj"), (1, -1, 12, 72)), (0, 2, 1, 3)
                )
                for s in ("q", "k", "v")
            ]

            def rotate(t: Array) -> Array:
                dtype = t.dtype
                t = t.astype(mx.float32)
                pairs = mx.reshape(t, (*t.shape[:-1], 36, 2))
                rotated = mx.reshape(mx.stack([-pairs[..., 1], pairs[..., 0]], axis=-1), t.shape)
                return (t * self.vision_cos + rotated * self.vision_sin).astype(dtype)

            q, k = rotate(q), rotate(k)
            if self.accumulate_float32:
                q, k, v = (t.astype(mx.float32) for t in (q, k, v))
            h = mx.reshape(
                mx.transpose(self.attention(q, k, v, causal=False), (0, 2, 1, 3)), (1, -1, 864)
            )
            h = self.linear(self.norm(h, p + ".attn.norm"), p + ".attn.proj")
            scale = self.weights[p + ".gamma_1"]
            if self.accumulate_float32:
                scale, h = scale.astype(mx.float32), h.astype(mx.float32)
            x = x + scale * h
            h = self.norm(x, p + ".norm2")
            # Feed-forward rows are evaluated in 512-row chunks to bound workspace memory.
            def vision_ffn(part: Array, prefix: str = p) -> Array:
                part = self.silu(self.linear(part, prefix + ".mlp.fc1_g")) * self.linear(
                    part, prefix + ".mlp.fc1_x"
                )
                return self.linear(self.norm(part, prefix + ".mlp.norm"), prefix + ".mlp.fc2")

            x = self._ffn_residual(x, h, 512, vision_ffn, scale=self.weights[p + ".gamma_2"])
            mx.eval(x)
        features = self.norm(x, prefix + ".eva.norm")
        p = "model.vision3d.merger"
        embeddings = self.linear(
            self.gelu(self.linear(self.norm(features, p + ".norm", 1e-6), p + ".linear_fc1")),
            p + ".linear_fc2",
        )
        mx.eval(features, embeddings)
        return features, embeddings

    def rotary(self, x: Array, positions: Array) -> Array:
        """Apply multimodal rotary embedding to ``x`` of shape ``(B, heads, T, 256)``.

        ``positions`` is ``(3, B, T)``, one MRoPE index row per visual grid axis (see
        ``VolumePrompt.position_ids``). Only the first 64 channels of each head are
        rotated; the rest pass through.
        """
        return _rotary_fp32(x, positions, self.text_inv_freq)

    @staticmethod
    def _projection_input(x: Array, minimum: int) -> Array:
        """Keep MLX 0.32.5's full-prompt reduction for narrow BF16 projections.

        With a 2,560-wide input, the 32-column gates need more than 2,560
        rows and the 1,024-column keys and values need more than 1,024.
        Padding is confined to the product and never enters attention.
        """
        extra = minimum - x.shape[1]
        if extra <= 0:
            return x
        return mx.pad(x.astype(mx.bfloat16), [(0, 0), (0, extra), (0, 0)])

    def full_attention(
        self,
        x: Array,
        p: str,
        positions: Array,
        state: dict[str, Array],
        *,
        cache_offset: int | None = None,
        chunk_size: int = 0,
        exact_prefix: bool = False,
    ) -> Array:
        """Gated causal attention (16 query heads, 4 KV heads, head dim 256).

        ``x`` is ``(B, T, 2560)``; ``positions`` is ``(3, B, T)``. ``state`` holds
        the layer's ``k``/``v`` cache and is extended in place with this call's keys
        and values. The attention output is multiplied by the sigmoid of a per-channel
        gate produced alongside the queries.
        """
        batch, length, _ = x.shape
        store_bf16_kv = self.accumulate_float32 and self.kv_cache_dtype == mx.bfloat16
        if (
            length > 1
            and self.accumulate_float32
            and (p + ".q_proj.bias") not in self.weights
        ):
            # Materialize the BF16 q/gate projection (half the FP32 footprint) and
            # finish Q before projecting K/V so transient prompt activations stay bounded.
            q_gate_bf16 = mx.reshape(
                self._project_bf16(x, p + ".q_proj"),
                (batch, length, 16, 512),
            )
            mx.eval(q_gate_bf16)
            q_raw, gate_bf16 = mx.split(q_gate_bf16, 2, axis=-1)
            gate = mx.contiguous(gate_bf16)
            q = self.rotary(
                mx.transpose(self.rms(q_raw.astype(mx.float32), p + ".q_norm"), (0, 2, 1, 3)),
                positions,
            )
            mx.eval(q, gate)
            del q_gate_bf16, q_raw, gate_bf16
        else:
            q, gate = mx.split(
                mx.reshape(self.linear(x, p + ".q_proj"), (batch, length, 16, 512)), 2, axis=-1
            )
            q = mx.transpose(self.rms(q, p + ".q_norm"), (0, 2, 1, 3))
            q = self.rotary(q, positions)
            if length > 1:
                gate = mx.contiguous(gate)
                mx.eval(q, gate)
        kv = self._projection_input(x, 1025) if exact_prefix else x
        k = mx.transpose(
            self.rms(
                mx.reshape(self.linear(kv, p + ".k_proj")[:, :length], (batch, length, 4, 256)),
                p + ".k_norm",
            ),
            (0, 2, 1, 3),
        )
        v = mx.transpose(
            mx.reshape(self.linear(kv, p + ".v_proj")[:, :length], (batch, length, 4, 256)),
            (0, 2, 1, 3),
        )
        k = self.rotary(k, positions)
        if store_bf16_kv:
            k, v = k.astype(mx.bfloat16), v.astype(mx.bfloat16)
        if exact_prefix and not store_bf16_kv and cache_offset:
            state["v"] = state["v"].astype(v.dtype)
        if length > 1:
            mx.eval(k, v)
        offset = 0
        if chunk_size:
            offset = 0 if cache_offset is None else cache_offset
            required = offset + length
            capacity = cache_capacity(required, chunk_size)
            if "k" not in state:
                state["k"] = mx.zeros((batch, 4, capacity, 256), dtype=k.dtype)
                state["v"] = mx.zeros((batch, 4, capacity, 256), dtype=v.dtype)
            elif required > state["k"].shape[2]:
                extra = capacity - state["k"].shape[2]
                for name in ("k", "v"):
                    state[name] = mx.concatenate(
                        [state[name], mx.zeros((batch, 4, extra, 256), dtype=state[name].dtype)],
                        axis=2,
                    )
            state["k"][:, :, offset:required] = k
            state["v"][:, :, offset:required] = v
            k, v = state["k"][:, :, :required], state["v"][:, :, :required]
        elif "k" in state:
            offset = state["k"].shape[2]
            k, v = mx.concatenate([state["k"], k], axis=2), mx.concatenate([state["v"], v], axis=2)
        if not chunk_size:
            state.update(k=k, v=v)
        attn_out = (
            self._attention_fast_bf16(q, k, v, causal=True, offset=offset)
            if store_bf16_kv
            else self.attention(q, k, v.astype(q.dtype), causal=True, offset=offset)
        )
        h = mx.reshape(mx.transpose(attn_out, (0, 2, 1, 3)), (batch, length, -1))
        if length > 1:
            # Only an unbiased V is a directly widened BF16 product. K has
            # already gone through FP32 normalization and rotary encoding.
            if (
                exact_prefix
                and not store_bf16_kv
                and not cache_offset
                and p + ".v_proj.bias" not in self.weights
            ):
                state["v"] = state["v"].astype(mx.bfloat16)
            mx.eval(h, state["k"], state["v"])
        del q, k, v
        gate_flat = mx.reshape(gate, (batch, length, -1))
        if gate_flat.dtype == mx.bfloat16 and self.accumulate_float32:
            gate_flat = gate_flat.astype(mx.float32)
        return self.linear(h * self.sigmoid(gate_flat), p + ".o_proj")

    def linear_attention(
        self, x: Array, p: str, state: dict[str, Array], *, prior_tokens: int = 0,
        exact_prefix: bool = False,
    ) -> Array:
        """Gated-delta linear attention (16 Q/K heads, 32 value heads, head dim 128).

        ``x`` is ``(B, T, 2560)``. ``state`` holds the layer's ``conv`` and
        ``recurrent`` entries (see ``DecoderCache``) and is updated in place. A
        sequence of more than one token uses the chunked prefill; a single token
        uses the one-step recurrence kernel. ``prior_tokens`` is the number of
        tokens already in ``state``; see ``chunk_delta``.
        """
        batch, length, _ = x.shape
        source_bf16 = self.precision == "source_bfloat16"
        exponential = source_arithmetic.exp if source_bf16 else mx.exp

        def unit(value: Array) -> Array:
            squared = value * value
            # ATen sums BF16 squares in FP32 opmath, then returns BF16. MLX's
            # BF16 reduction accumulates differently; preserve both cast points.
            if self.precision == "source_bfloat16":
                squared = squared.astype(mx.float32)
            norm = (
                source_arithmetic.sum_square(squared)
                if source_bf16
                else mx.sum(squared, axis=-1, keepdims=True)
            ).astype(value.dtype)
            return (value * mx.rsqrt(norm + 1e-6)).astype(mx.float32)

        if (
            length > 1
            and self.accumulate_float32
            and (p + ".in_proj_qkv.bias") not in self.weights
        ):
            # Depthwise conv1d has independent channels, so evaluate Q, K, and V slices
            # sequentially from the BF16 projection instead of holding 8192 FP32 channels.
            qkv_bf16 = self._project_bf16(x, p + ".in_proj_qkv")
            mx.eval(qkv_bf16)
            previous = state.get("conv", mx.zeros((batch, 3, 8192), dtype=mx.float32))
            if length >= 3:
                state["conv"] = mx.contiguous(qkv_bf16[:, -3:].astype(mx.float32))
            else:
                state["conv"] = mx.contiguous(
                    mx.concatenate([previous, qkv_bf16.astype(mx.float32)], axis=1)[:, -3:]
                )
            w_conv = mx.transpose(self.weights[p + ".conv1d.weight"].astype(mx.float32), (0, 2, 1))
            q_in = mx.concatenate(
                [previous[:, :, :2048], qkv_bf16[:, :, :2048].astype(mx.float32)], axis=1
            )
            q = (
                unit(
                    mx.reshape(
                        self.silu(mx.conv1d(q_in, w_conv[:2048], groups=2048)),
                        (batch, length, 16, 128),
                    )
                )
                * (128**-0.5)
            )
            mx.eval(q, state["conv"])
            del q_in
            k_in = mx.concatenate(
                [previous[:, :, 2048:4096], qkv_bf16[:, :, 2048:4096].astype(mx.float32)], axis=1
            )
            k = unit(
                mx.reshape(
                    self.silu(mx.conv1d(k_in, w_conv[2048:4096], groups=2048)),
                    (batch, length, 16, 128),
                )
            )
            mx.eval(k)
            del k_in
            v_in = mx.concatenate(
                [previous[:, :, 4096:8192], qkv_bf16[:, :, 4096:8192].astype(mx.float32)], axis=1
            )
            v_conv = mx.conv1d(v_in, w_conv[4096:8192], groups=4096)
            mx.eval(v_conv)
            del v_in, qkv_bf16, previous, w_conv
            v = mx.reshape(self.silu(v_conv), (batch, length, 32, 128))
            mx.eval(v)
            del v_conv
        else:
            qkv = self.linear(x, p + ".in_proj_qkv")
            previous = state.get("conv", mx.zeros((batch, 3, 8192), dtype=qkv.dtype))
            conv_input = mx.concatenate([previous, qkv], axis=1)
            state["conv"] = mx.contiguous(conv_input[:, -3:])
            qkv = self.silu(
                mx.conv1d(
                    conv_input,
                    mx.transpose(self.weights[p + ".conv1d.weight"].astype(qkv.dtype), (0, 2, 1)),
                    groups=8192,
                )
            )
            del conv_input
            q, k, v = mx.split(qkv, [2048, 4096], axis=-1)
            q, k = mx.reshape(q, (batch, length, 16, 128)), mx.reshape(k, (batch, length, 16, 128))
            v = mx.reshape(v, (batch, length, 32, 128))
            if length > 1:
                mx.eval(qkv, state["conv"])
                v = mx.contiguous(v)
            del qkv
            if self.accumulate_float32:
                q, k = q.astype(mx.float32), k.astype(mx.float32)
            # Normalize inside a function so no reference keeps the squares alive.
            q, k = unit(q) * (128**-0.5), unit(k)
        gates = self._projection_input(x, 2561) if exact_prefix else x
        a = self.linear(gates, p + ".in_proj_a")[:, :length].astype(mx.float32)
        beta = self.sigmoid(self.linear(gates, p + ".in_proj_b")[:, :length]).astype(mx.float32)
        a = a + self.weights[p + ".dt_bias"].astype(mx.float32)
        # ATen Softplus uses log1p(exp(x)) below its explicit threshold of 20.
        logarithm = source_arithmetic.log1p if source_bf16 else mx.log1p
        softplus = mx.where(a > 20, a, logarithm(exponential(a)))
        log_decay = -exponential(self.weights[p + ".A_log"].astype(mx.float32)) * softplus
        recurrent = state.get("recurrent")
        if recurrent is None:
            recurrent = mx.zeros((batch, 32, 128, 128), dtype=mx.float32)
        recurrent = recurrent.astype(mx.float32)
        # Both prefill and single-token recurrence execute on Metal.
        if length > 1:
            h, recurrent = chunk_delta(
                q,
                k,
                v,
                log_decay,
                beta,
                recurrent,
                source_bfloat16=source_bf16,
                prior_tokens=prior_tokens,
            )
        else:
            recurrence = (
                source_arithmetic.gated_delta if source_bf16 else self.delta.gated_delta_kernel
            )
            h, recurrent = recurrence(
                q,
                k,
                v.astype(mx.float32),
                exponential(log_decay),
                beta,
                recurrent,
            )
        # The pinned cache inherits convolution dtype when storing FP32 recurrence.
        state["recurrent"] = (
            recurrent.astype(self.dtype) if self.precision == "source_bfloat16" else recurrent
        )
        if (
            length > 1
            and self.accumulate_float32
            and (p + ".in_proj_z.bias") not in self.weights
        ):
            z_bf16 = mx.reshape(
                self._project_bf16(x, p + ".in_proj_z"),
                (batch, length, 32, 128),
            )
            h_gated = _compiled_linear_gate(h, self.weights[p + ".norm.weight"], z_bf16)
            mx.eval(h_gated, state["recurrent"])
            del h, z_bf16
            return self.linear(mx.reshape(h_gated, (batch, length, -1)), p + ".out_proj")
        h = h.astype(x.dtype)
        fp = h.astype(mx.float32)
        inverse = (
            source_arithmetic.rsqrt(source_arithmetic.mean_square(fp * fp) + 1e-6)
            if source_bf16
            else mx.rsqrt(mx.mean(fp * fp, axis=-1, keepdims=True) + 1e-6)
        )
        h = (fp * inverse).astype(x.dtype)
        h = h * self.weights[p + ".norm.weight"]
        z = mx.reshape(self.linear(x, p + ".in_proj_z"), (batch, length, 32, 128))
        activation = source_arithmetic.silu if source_bf16 else self.silu
        h = (h.astype(mx.float32) * activation(z.astype(mx.float32))).astype(x.dtype)
        return self.linear(mx.reshape(h, (batch, length, -1)), p + ".out_proj")

    def embed(self, ids: Array) -> Array:
        """Look up token embeddings for integer ``ids``."""
        qe = self.quantized_embeddings.get(_EMBED_PREFIX)
        if qe is not None:
            value = qe(ids[None])[0] if ids.ndim == 0 else qe(ids)
        else:
            value = self.weights[_EMBED_WEIGHT_NAME][ids]
        return value if self.precision == "source_bfloat16" else value.astype(mx.float32)

    def _has_quantized_compile_layers(self) -> bool:
        bits = self.quantize_bits
        group_size = self.quantize_group_size
        # 4-bit decoding stays eager: the compiled step fuses elementwise rounding
        # differently and changed the HCC_063 report from token 41, while the 8-bit
        # report kept all 433 tokens.
        if bits != 8:
            return False
        qlayers = self.quantized_layers
        for i in range(32):
            p = f"model.language_model.layers.{i}"
            if (i + 1) % 4:
                proj_names = (
                    f"{p}.linear_attn.in_proj_qkv",
                    f"{p}.linear_attn.in_proj_z",
                    f"{p}.linear_attn.out_proj",
                )
                if f"{p}.linear_attn.in_proj_a.weight" not in self.weights:
                    return False
                if f"{p}.linear_attn.in_proj_b.weight" not in self.weights:
                    return False
            else:
                proj_names = (
                    f"{p}.self_attn.q_proj",
                    f"{p}.self_attn.k_proj",
                    f"{p}.self_attn.v_proj",
                    f"{p}.self_attn.o_proj",
                )
            for name in (
                *proj_names,
                f"{p}.mlp.gate_proj",
                f"{p}.mlp.up_proj",
                f"{p}.mlp.down_proj",
            ):
                ql = qlayers.get(name)
                if (
                    ql is None
                    or ql.biases is None
                    or ql.bits != bits
                    or ql.group_size != group_size
                ):
                    return False
        return True

    def _can_compile_decode(self) -> bool:
        ready = cast(bool | None, getattr(self, "_compile_ready", None))
        if ready is None:
            dense_valid = (
                not self.quantized_layers
                and "model.language_model.layers.0.linear_attn.in_proj_qkv.weight" in self.weights
            )
            quantized_valid = bool(self.quantized_layers) and self._has_quantized_compile_layers()
            ready = (
                self.accumulate_float32
                and (dense_valid or quantized_valid)
                and all(
                    w.dtype == mx.bfloat16
                    for k, w in self.weights.items()
                    if k.startswith("model.language_model.layers.")
                    and k.endswith(".weight")
                    and w.ndim == 2
                )
                and not any(
                    k.startswith("model.language_model.layers.") and k.endswith(".bias")
                    for k in self.weights
                )
            )
            self._compile_ready = ready
        return ready

    def _decode_compiled_step(
        self, x: Array, positions: Array, cache: DecoderCache
    ) -> tuple[Array, DecoderCache]:
        """Run a compiled single-token fast-bf16 or quantized decode step across all 32 layers."""
        w = self.weights
        q_fns: (
            tuple[
                Callable[..., tuple[Array, Array, Array]],
                Callable[..., tuple[Array, Array, Array, Array]],
                Callable[..., Array],
                dict[str, _QuantizedLinear],
            ]
            | None
        ) = None
        if self.quantized_layers:
            assert self.quantize_bits is not None
            q_fns = (
                _compiled_quantized_linear_layer(self.quantize_bits, self.quantize_group_size),
                _compiled_quantized_full_qkv(self.quantize_bits, self.quantize_group_size),
                _compiled_quantized_full_post(self.quantize_bits, self.quantize_group_size),
                self.quantized_layers,
            )

        def qargs(qlayers: dict[str, _QuantizedLinear], name: str) -> _QWeight:
            layer = qlayers[name]
            assert layer.biases is not None
            return layer.weight, layer.scales, layer.biases

        chunk_size = cache.kv_chunk_size
        offset = cache.offset
        required = offset + 1
        offset_arr = mx.array(offset, dtype=mx.int32)
        store_bf16_kv = self.kv_cache_dtype == mx.bfloat16
        kv_dtype = mx.bfloat16 if store_bf16_kv else mx.float32
        kv_sdpa = _compiled_full_kv_sdpa_bf16 if store_bf16_kv else _compiled_full_kv_sdpa
        for i in range(32):
            p = f"model.language_model.layers.{i}"
            st = cache.layers[i]
            if (i + 1) % 4:
                conv = st.get("conv")
                if conv is None:
                    conv = mx.zeros((1, 3, 8192), dtype=mx.float32)
                recurrent = st.get("recurrent")
                if recurrent is None:
                    recurrent = mx.zeros((1, 32, 128, 128), dtype=mx.float32)
                else:
                    recurrent = recurrent.astype(mx.float32)
                if q_fns is not None:
                    q_linear_step, _, _, qlayers = q_fns
                    x, st["conv"], st["recurrent"] = q_linear_step(
                        x,
                        conv,
                        recurrent,
                        w[p + ".input_layernorm.weight"],
                        qargs(qlayers, p + ".linear_attn.in_proj_qkv"),
                        w[p + ".linear_attn.conv1d.weight"],
                        w[p + ".linear_attn.in_proj_a.weight"],
                        w[p + ".linear_attn.in_proj_b.weight"],
                        w[p + ".linear_attn.dt_bias"],
                        w[p + ".linear_attn.A_log"],
                        w[p + ".linear_attn.norm.weight"],
                        qargs(qlayers, p + ".linear_attn.in_proj_z"),
                        qargs(qlayers, p + ".linear_attn.out_proj"),
                        w[p + ".post_attention_layernorm.weight"],
                        qargs(qlayers, p + ".mlp.gate_proj"),
                        qargs(qlayers, p + ".mlp.up_proj"),
                        qargs(qlayers, p + ".mlp.down_proj"),
                    )
                else:
                    x, st["conv"], st["recurrent"] = _compiled_linear_layer(
                        x,
                        conv,
                        recurrent,
                        w[p + ".input_layernorm.weight"],
                        w[p + ".linear_attn.in_proj_qkv.weight"],
                        w[p + ".linear_attn.conv1d.weight"],
                        w[p + ".linear_attn.in_proj_a.weight"],
                        w[p + ".linear_attn.in_proj_b.weight"],
                        w[p + ".linear_attn.dt_bias"],
                        w[p + ".linear_attn.A_log"],
                        w[p + ".linear_attn.norm.weight"],
                        w[p + ".linear_attn.in_proj_z.weight"],
                        w[p + ".linear_attn.out_proj.weight"],
                        w[p + ".post_attention_layernorm.weight"],
                        w[p + ".mlp.gate_proj.weight"],
                        w[p + ".mlp.up_proj.weight"],
                        w[p + ".mlp.down_proj.weight"],
                    )
            else:
                if q_fns is not None:
                    _, q_full_qkv, _, qlayers = q_fns
                    q, k, v, gate = q_full_qkv(
                        x,
                        positions,
                        self.text_inv_freq,
                        w[p + ".input_layernorm.weight"],
                        qargs(qlayers, p + ".self_attn.q_proj"),
                        w[p + ".self_attn.q_norm.weight"],
                        qargs(qlayers, p + ".self_attn.k_proj"),
                        w[p + ".self_attn.k_norm.weight"],
                        qargs(qlayers, p + ".self_attn.v_proj"),
                    )
                else:
                    q, k, v, gate = _compiled_full_qkv(
                        x,
                        positions,
                        self.text_inv_freq,
                        w[p + ".input_layernorm.weight"],
                        w[p + ".self_attn.q_proj.weight"],
                        w[p + ".self_attn.q_norm.weight"],
                        w[p + ".self_attn.k_proj.weight"],
                        w[p + ".self_attn.k_norm.weight"],
                        w[p + ".self_attn.v_proj.weight"],
                    )
                if chunk_size:
                    capacity = cache_capacity(required, chunk_size)
                    if "k" not in st:
                        st["k"] = mx.zeros((1, 4, capacity, 256), dtype=kv_dtype)
                        st["v"] = mx.zeros((1, 4, capacity, 256), dtype=kv_dtype)
                    elif required > st["k"].shape[2]:
                        extra = capacity - st["k"].shape[2]
                        for name in ("k", "v"):
                            st[name] = mx.concatenate(
                                [st[name], mx.zeros((1, 4, extra, 256), dtype=st[name].dtype)],
                                axis=2,
                            )
                    attn, st["k"], st["v"] = kv_sdpa(
                        q, k, v, st["k"], st["v"], offset_arr
                    )
                else:
                    layer_offset = 0
                    k_step = k.astype(mx.bfloat16) if store_bf16_kv else k
                    v_step = v.astype(mx.bfloat16) if store_bf16_kv else v
                    if "k" in st:
                        layer_offset = st["k"].shape[2]
                        k_step = mx.concatenate([st["k"], k_step], axis=2)
                        v_step = mx.concatenate([st["v"], v_step], axis=2)
                    st.update(k=k_step, v=v_step)
                    attn = (
                        self._attention_fast_bf16(
                            q, k_step, v_step, causal=True, offset=layer_offset
                        )
                        if store_bf16_kv
                        else self.attention(
                            q, k_step, v_step.astype(q.dtype), causal=True, offset=layer_offset
                        )
                    )
                if q_fns is not None:
                    _, _, q_full_post, qlayers = q_fns
                    x = q_full_post(
                        x,
                        attn,
                        gate,
                        qargs(qlayers, p + ".self_attn.o_proj"),
                        w[p + ".post_attention_layernorm.weight"],
                        qargs(qlayers, p + ".mlp.gate_proj"),
                        qargs(qlayers, p + ".mlp.up_proj"),
                        qargs(qlayers, p + ".mlp.down_proj"),
                    )
                else:
                    x = _compiled_full_post(
                        x,
                        attn,
                        gate,
                        w[p + ".self_attn.o_proj.weight"],
                        w[p + ".post_attention_layernorm.weight"],
                        w[p + ".mlp.gate_proj.weight"],
                        w[p + ".mlp.up_proj.weight"],
                        w[p + ".mlp.down_proj.weight"],
                    )
        cache.offset += 1
        return _compiled_final_rms(x, w["model.language_model.norm.weight"]), cache

    def decode(
        self, embeddings: Array, positions: Array, cache: DecoderCache | None = None,
        *, exact_prefix: bool = False,
    ) -> tuple[Array, DecoderCache]:
        """Return all final hidden states; callers project only consumed tokens.

        ``embeddings`` is ``(B, T, 2560)`` and ``positions`` the matching ``(3, B, T)``
        MRoPE indices. A new cache is created when none is given; otherwise the
        given cache is extended in place and returned with its ``offset`` advanced
        by ``T``. Set ``exact_prefix`` on both parts of a split fast-BF16 prompt
        to reproduce the full prompt's matrix products and chunk boundaries.
        """
        if cache is None:
            cache = DecoderCache()
        # Prefill materializes per layer and FFN chunk to bound workspace. A
        # one-token step stays lazy so the caller can pipeline whole steps;
        # evaluation boundaries do not change which kernels run.
        step = embeddings.shape[1] == 1
        x = embeddings.astype(mx.float32 if self.accumulate_float32 else self.dtype)
        if step and x.shape == (1, 1, 2560) and self._can_compile_decode():
            return self._decode_compiled_step(x, positions, cache)
        for i in range(32):
            p = f"model.language_model.layers.{i}"
            h = self.rms(x, p + ".input_layernorm")
            # Every fourth layer uses full attention; the others use gated-delta
            # linear attention.
            if (i + 1) % 4:
                h = self.linear_attention(
                    h, p + ".linear_attn", cache.layers[i], prior_tokens=cache.offset,
                    exact_prefix=exact_prefix,
                )
            else:
                h = self.full_attention(
                    h,
                    p + ".self_attn",
                    positions,
                    cache.layers[i],
                    cache_offset=cache.offset,
                    chunk_size=cache.kv_chunk_size,
                    exact_prefix=exact_prefix,
                )
            x = x + h
            if not step:
                mx.eval(x, *cache.layers[i].values())
            h = self.rms(x, p + ".post_attention_layernorm")
            # Feed-forward rows are evaluated in chunks to bound peak workspace memory:
            # 2048 rows for bfloat16_matmul, 256 for source BF16.
            rows = 256 if self.precision == "source_bfloat16" else 2048
            source_length = h.shape[1]

            def language_ffn(
                part: Array, prefix: str = p, seq_len: int = source_length
            ) -> Array:
                return self.linear(
                    self.silu(
                        self.linear(
                            part,
                            prefix + ".mlp.gate_proj",
                            source_length=seq_len,
                        )
                    )
                    * self.linear(part, prefix + ".mlp.up_proj", source_length=seq_len),
                    prefix + ".mlp.down_proj",
                    source_length=seq_len,
                )

            x = self._ffn_residual(
                x, h, rows, language_ffn, offset=cache.offset if exact_prefix else 0
            )
            if not step:
                mx.eval(x, *cache.layers[i].values())
        cache.offset += embeddings.shape[1]
        x = self.rms(x, "model.language_model.norm")
        if not step:
            mx.eval(x)
        return x, cache

    def logits(self, hidden: Array) -> Array:
        """Project hidden states to vocabulary logits with the tied embedding matrix."""
        qe = self.quantized_embeddings.get(_EMBED_PREFIX)
        if qe is not None:
            product = qe.as_linear(hidden)
            return product if product.dtype == mx.float32 else product.astype(mx.float32)
        weight = self.weights[_EMBED_WEIGHT_NAME]
        if hidden.dtype == mx.float32 and weight.dtype == mx.bfloat16:
            if math.prod(hidden.shape[:-1]) == 1:
                return mx.reshape(gemv(mx.reshape(hidden, (-1,)), weight), (*hidden.shape[:-1], -1))
            weight = weight.astype(mx.float32)
        return hidden @ weight.T
