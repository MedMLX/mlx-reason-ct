"""Metal implementation of Transformers 5.10.4's 64-token gated-delta prefill.

The chunk algebra and FP32 accumulation boundaries follow torch_chunk_gated_delta_rule.
Sequential recurrence can produce materially different hidden states over
long CT token sequences.
"""

from __future__ import annotations

import json
import math
from functools import cache
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from mlx_reason_ct._native_types import Array

from medmlx_core.typing import MetalKernel, MlxRuntime

from mlx_reason_ct._payloads import KernelSpec
from mlx_reason_ct.errors import InvalidInputError
from mlx_reason_ct.runtime import import_mlx

mx: MlxRuntime = import_mlx()


@cache
def _triangle_kernel() -> MetalKernel:
    """Build the FP32 64-row solve with MLX 0.32.5's column reduction order."""
    return mx.fast.metal_kernel(
        name="reason_ct_triangle_fp32",
        input_names=["input"],
        output_names=["output"],
        source="""
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint group = simdgroup_index_in_threadgroup;
        uint base = threadgroup_position_in_grid.x * 4096;
        threadgroup float a[4096];
        threadgroup float updated[64];
        for (uint j = tid; j < 4096; j += 256) a[j] = input[base + j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 1; i < 64; ++i) {
            for (uint c = group; c < 64; c += 8) {
                float total = 0.0f;
                if (i == 1) {
                    // MLX treats the one-element reduction as an identity.
                    if (c == 0) total = a[64] * a[0];
                } else if (i < 32) {
                    uint stripes = min(i, 8u);
                    if (lane < stripes && c < i) {
                        for (uint r = lane; r < i; r += stripes) {
                            volatile float product = a[i * 64 + r] * a[r * 64 + c];
                            total = product + total;
                        }
                    }
                    float combined = simd_shuffle(total, 0);
                    for (uint r = 1; r < stripes; ++r) {
                        combined = simd_shuffle(total, r) + combined;
                    }
                    total = combined;
                } else {
                    if (c < i) {
                        for (uint r = lane; r < i; r += 32) {
                            volatile float product = a[i * 64 + r] * a[r * 64 + c];
                            total = product + total;
                        }
                    }
                    total = simd_sum(total);
                }
                if (lane == 0 && c < i) updated[c] = a[i * 64 + c] + total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < i) a[i * 64 + tid] = updated[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint j = tid; j < 4096; j += 256) output[base + j] = a[j];
        """,
    )


def _validate_triangle(attn: Array) -> None:
    if attn.ndim < 2 or attn.shape[-2:] != (64, 64) or not attn.size or attn.dtype != mx.float32:
        raise InvalidInputError("Triangle solve requires nonempty FP32 (..., 64, 64) matrices")


def triangle_fp32(attn: Array) -> Array:
    """Resolve strictly lower FP32 ``(..., 64, 64)`` attention in one dispatch.

    Reject incompatible buffers before the fixed-size FP32 kernel dispatch.
    """
    _validate_triangle(attn)
    return _triangle_kernel()(
        inputs=[attn],
        grid=(attn.size // 4096 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[attn.shape],
        output_dtypes=[mx.float32],
    )[0]


@cache
def _triangle_source_bf16_kernel() -> MetalKernel:
    """Build the source-BF16 64-row solve with ``triangle_sum``'s ``gradual_add`` order."""
    from mlx_reason_ct import source_arithmetic

    specs = cast(
        dict[str, KernelSpec], json.loads((source_arithmetic.ASSETS / "kernels.json").read_text())
    )
    return mx.fast.metal_kernel(
        name="reason_ct_triangle_source_bf16",
        input_names=["input"],
        output_names=["output"],
        header=specs["triangle_sum"]["header"],
        source="""
        uint tid = thread_position_in_threadgroup.x;
        uint base = threadgroup_position_in_grid.x * 4096;
        threadgroup float a[4096];
        for (uint j = tid; j < 4096; j += 64) a[j] = input[base + j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 1; i < 64; ++i) {
            float updated_val = 0.0f;
            if (tid < i) {
                volatile float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                for (uint r = 0; r < i; r += 4) {
                    volatile float prod0 = a[i * 64 + r] * a[r * 64 + tid];
                    p0 = gradual_add(p0, prod0);
                    if (r + 1 < i) {
                        volatile float prod1 = a[i * 64 + r + 1] * a[(r + 1) * 64 + tid];
                        p1 = gradual_add(p1, prod1);
                    }
                    if (r + 2 < i) {
                        volatile float prod2 = a[i * 64 + r + 2] * a[(r + 2) * 64 + tid];
                        p2 = gradual_add(p2, prod2);
                    }
                    if (r + 3 < i) {
                        volatile float prod3 = a[i * 64 + r + 3] * a[(r + 3) * 64 + tid];
                        p3 = gradual_add(p3, prod3);
                    }
                }
                volatile float combined = gradual_add(p0, p1);
                combined = gradual_add(combined, p2);
                combined = gradual_add(combined, p3);
                updated_val = a[i * 64 + tid] + combined;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < i) a[i * 64 + tid] = updated_val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint j = tid; j < 4096; j += 64) output[base + j] = a[j];
        """,
    )


def triangle_source_bf16(attn: Array) -> Array:
    """Resolve strictly lower FP32 ``(..., 64, 64)`` attention in source-BF16 order."""
    _validate_triangle(attn)
    return _triangle_source_bf16_kernel()(
        inputs=[attn],
        grid=(attn.size // 4096 * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[attn.shape],
        output_dtypes=[mx.float32],
    )[0]


@mx.compile
def _recur_group(
    values: Array,
    keys: Array,
    q_exp: Array,
    k_exp: Array,
    g_end: Array,
    attn_qk: Array,
    prior: Array,
) -> tuple[Array, Array]:
    """Advance the chunk-to-chunk gated-delta recurrence across one group."""
    parts: list[Array] = []
    for i in range(values.shape[2]):
        new = values[:, :, i] - keys[:, :, i] @ prior
        part = q_exp[:, :, i] @ prior + attn_qk[:, :, i] @ new
        prior = prior * g_end[:, :, i] + k_exp[:, :, i] @ new
        parts.append(part)
    return mx.concatenate(parts, axis=2), prior


@cache
def _source_cumsum_kernel() -> MetalKernel:
    """Single-dispatch Sklansky cumsum along axis -1 of length 64 matching ATen order."""
    return mx.fast.metal_kernel(
        name="reason_ct_source_cumsum_fp32",
        input_names=["g"],
        output_names=["out"],
        source="""
        const uint row = threadgroup_position_in_grid.x;
        const uint t = thread_position_in_threadgroup.x;
        threadgroup float buf[64];
        const ulong base = ulong(row) * 64;
        buf[t] = g[base + t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint start = 0; start < 64; start += BLOCK) {
            if (start > 0 && t == start) {
                buf[start] = buf[start] + buf[start - 1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint step = 1; step < BLOCK; step *= 2) {
                float updated = 0.0f;
                const bool in_block = t >= start && t < start + BLOCK;
                const uint local_i = t - start;
                const bool active = in_block && ((local_i % (2 * step)) >= step);
                if (active) {
                    const uint src = start + (local_i / (2 * step)) * (2 * step) + step - 1;
                    updated = buf[t] + buf[src];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active) {
                    buf[t] = updated;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        out[base + t] = buf[t];
        """,
        compile_options={"math_mode": "safe"},
    )


def source_cumsum(g: Array, *, source_rows: int | None = None) -> Array:
    """ATen CUDA's Sklansky order, including its row-count-dependent block size.

    The input is a nonempty array of FP32 rows with last-axis length 64; these
    preconditions are supplied by the chunked recurrence and are not checked.
    Decay uses differences of these sums inside exp; reassociation at long CT
    contexts measurably changes decoder states. ``source_rows`` preserves the
    original full-context partition when evaluating a bounded row group. No casts.
    """
    rows = math.prod(g.shape[:-1]) if source_rows is None else source_rows
    threads_log = min(9, max(4, (9 + 6 - (rows - 1).bit_length()) // 2))
    block_size = min(64, 2 << threads_log)
    total_rows = math.prod(g.shape[:-1])
    if total_rows == 0:
        return g
    return _source_cumsum_kernel()(
        inputs=[mx.contiguous(g)],
        template=[("BLOCK", block_size)],
        grid=(total_rows * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[g.shape],
        output_dtypes=[mx.float32],
    )[0]


def chunk_delta(
    q: Array,
    k: Array,
    v: Array,
    g: Array,
    beta: Array,
    state: Array,
    *,
    source_bfloat16: bool = False,
    prior_tokens: int = 0,
) -> tuple[Array, Array]:
    """Run the chunked gated-delta recurrence over ``T`` tokens in 64-token chunks.

    Args:
        q: normalized and scaled queries, ``(B, T, Hk, 128)``.
        k: normalized keys, ``(B, T, Hk, 128)``. Repeated to ``Hv`` heads.
        v: values, ``(B, T, Hv, 128)``.
        g: log decay (non-positive), ``(B, T, Hv)``.
        beta: write strength, ``(B, T, Hv)``.
        state: recurrent state ``(B, Hv, V, K)`` (MLX-LM's V, K order).
        source_bfloat16: use the source-BF16 exponential and reduction kernels.
        prior_tokens: tokens already folded into ``state`` by earlier calls. It only
            selects the cumulative-sum partition, which the source derives from the
            whole sequence's chunk count, so a continuation partitions as one call
            over the whole sequence does.

    Returns:
        ``(output, state)``: float32 ``(B, T, Hv, 128)`` and the updated state in
        the same layout as the input.

    Callers must supply a nonempty sequence, positive head counts with ``Hv`` a
    multiple of ``Hk``, and mutually compatible shapes. This helper does not
    validate those preconditions.
    """
    from mlx_reason_ct import source_arithmetic

    exponential = source_arithmetic.exp if source_bfloat16 else mx.exp
    batch, length, heads, _ = v.shape
    count = (length + 63) // 64
    logical_count = (prior_tokens + length + 63) // 64
    repeat = heads // q.shape[2]
    lower = mx.arange(64)[:, None] >= mx.arange(64)[None, :]

    def run_group(begin: int, end: int, prior: Array) -> tuple[Array, Array]:
        """Prepare only this group's independent blocks, then advance its recurrence."""
        valid_end = min(end * 64, length)
        group_padding = end * 64 - valid_end

        def chunks(x: Array) -> Array:
            x = x[:, begin * 64 : valid_end]
            x = mx.transpose(x, (0, 2, 1, 3)).astype(mx.float32)
            x = mx.pad(x, [(0, 0), (0, 0), (0, group_padding), (0, 0)])
            return mx.reshape(x, (batch, x.shape[1], end - begin, 64, x.shape[-1]))

        q_base, k_base = chunks(q), chunks(k)
        qg = q_base if repeat == 1 else mx.repeat(q_base, repeat, axis=1)
        kg = k_base if repeat == 1 else mx.repeat(k_base, repeat, axis=1)
        vg = chunks(v)
        bg = chunks(beta[..., None])
        # ATen chooses its scan partition using all logical rows, including the
        # tail group's rows. Keep that choice while materializing one group.
        gg = source_cumsum(
            chunks(g[..., None])[..., 0], source_rows=batch * heads * logical_count
        )
        decay = mx.where(lower, exponential(mx.minimum(gg[..., :, None] - gg[..., None, :], 0)), 0)
        kb, vb = kg * bg, vg * bg
        attn = mx.where(
            mx.eye(64, dtype=mx.bool_) | ~lower, 0, -(kb @ kg.swapaxes(-1, -2)) * decay
        )
        attn = (triangle_source_bf16 if source_bfloat16 else triangle_fp32)(attn)
        attn = attn + mx.eye(64)
        exp_gg = exponential(gg)
        values = attn @ vb
        keys = attn @ (kb * exp_gg[..., None])
        q_exp = qg * exp_gg[..., None]
        k_exp = (kg * exponential(gg[..., -1, None] - gg)[..., None]).swapaxes(-1, -2)
        g_end = exponential(gg[..., -1, None, None])
        qk_base = q_base @ k_base.swapaxes(-1, -2)
        qk = qk_base if repeat == 1 else mx.repeat(qk_base, repeat, axis=1)
        attn_qk = qk * decay
        return _recur_group(values, keys, q_exp, k_exp, g_end, attn_qk, prior)

    state = state.swapaxes(-1, -2)
    group_parts: list[Array] = []
    # Sixteen 64-token blocks retain the existing evaluation cadence while
    # bounding repeated heads, transformed keys/values and decay workspaces.
    for begin in range(0, count, 16):
        end = min(begin + 16, count)
        part, state = run_group(begin, end, state)
        mx.eval(part, state)
        group_parts.append(part)
    output = group_parts[0] if len(group_parts) == 1 else mx.concatenate(group_parts, axis=2)
    result = mx.transpose(output[:, :, :length], (0, 2, 1, 3))
    return result, mx.contiguous(state.swapaxes(-1, -2))
