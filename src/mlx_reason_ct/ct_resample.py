"""MONAI 1.6 / PyTorch 2.13 float32 CT resampling on MLX Metal GPU, without Torch.

Keep normalized affine-grid rounding and border-clamped trilinear corner order.
Direct interpolation in float64 voxel coordinates changes BF16 input rounding.
Source operations are recorded in docs/development.md; licenses in THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from medmlx_core.typing import MetalKernel, MlxRuntime

from mlx_reason_ct.runtime import import_mlx

_RESAMPLE_SOURCE = """
#pragma clang fp contract(off)
uint idx = thread_position_in_grid.x;
uint out_x = dims[3], out_y = dims[4], out_z = dims[5];
uint total = out_x * out_y * out_z;
if (idx >= total) return;
uint iz = idx % out_z;
uint iy = (idx / out_z) % out_y;
uint ix = idx / (out_y * out_z);
float ax0 = axis0[ix];
float ax1 = axis1[iy];
float ax2 = axis2[iz];
bool small_grid = dims[6] != 0;
uint in_dims[3] = {dims[0], dims[1], dims[2]};
int lo[3], hi[3];
float frac[3];
for (int a = 0; a < 3; ++a) {
    float t0 = theta[a * 4 + 0];
    float t1 = theta[a * 4 + 1];
    float t2 = theta[a * 4 + 2];
    float t3 = theta[a * 4 + 3];
    float g;
    if (small_grid) {
        g = ((ax2 * t2 + ax1 * t1) + ax0 * t0) + t3;
    } else {
        float carry = ax2 * t2;
        float p = ax0 * t0;
        float pe = fma(ax0, t0, -p);
        float s = p + carry;
        float v = s - p;
        float se = ((p - (s - v)) + (carry - v)) + pe;
        float even = s + se;
        float odd = ax1 * t1 + t3;
        g = even + odd;
    }
    float size_f = float(in_dims[a]);
    float c = clamp(((g + 1.0f) * size_f - 1.0f) * 0.5f, 0.0f, float(in_dims[a] - 1));
    float fl = floor(c);
    int l = int(fl);
    lo[a] = l;
    hi[a] = min(l + 1, int(in_dims[a] - 1));
    frac[a] = c - fl;
}
size_t stride_y = size_t(in_dims[2]);
size_t stride_x = size_t(in_dims[1]) * stride_y;
float res = 0.0f;
for (int sx = 0; sx < 2; ++sx) {
    int vx = sx ? hi[0] : lo[0];
    float wx = sx ? frac[0] : (1.0f - frac[0]);
    for (int sy = 0; sy < 2; ++sy) {
        int vy = sy ? hi[1] : lo[1];
        float wy = sy ? frac[1] : (1.0f - frac[1]);
        for (int sz = 0; sz < 2; ++sz) {
            int vz = sz ? hi[2] : lo[2];
            float wz = sz ? frac[2] : (1.0f - frac[2]);
            float w = (wz * wy) * wx;
            res += values[size_t(vx) * stride_x + size_t(vy) * stride_y + size_t(vz)] * w;
        }
    }
}
out[idx] = res;
"""


@cache
def _resample_kernel() -> tuple[MlxRuntime, MetalKernel]:
    mx = import_mlx()
    kernel = mx.fast.metal_kernel(
        name="reason_ct_resample_fp32",
        input_names=["values", "axis0", "axis1", "axis2", "theta", "dims"],
        output_names=["out"],
        source=_RESAMPLE_SOURCE,
    )
    return mx, kernel


def _multiply4(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Keep the four-term FP32 stores of the source's small affine products."""
    result = np.zeros((4, 4), dtype=np.float32)
    for k in range(4):
        result = result + left[:, k, None] * right[k]
    return result


def _normalize(shape: tuple[int, ...]) -> np.ndarray:
    """4x4 FP32 map from voxel-center indices to normalized [-1, 1] (align_corners=False)."""

    sizes = np.asarray(shape, dtype=np.float64)
    result = np.diag(np.concatenate((2 / sizes, [1])))
    result[:3, 3] = 1 / sizes - 1
    return result.astype(np.float32)


def _axis(length: int) -> np.ndarray:
    """Normalized FP32 grid coordinates of one output axis, rounded as ``affine_grid`` does."""

    if length == 1:
        return np.zeros(1, dtype=np.float32)
    # ATen linspace uses a rounded FP32 step and fused endpoint arithmetic,
    # starting from each end. affine_grid then multiplies and divides separately.
    step = float(np.float32(2 / (length - 1)))
    indices = np.arange(length, dtype=np.float64)
    values = np.where(
        indices < length // 2, -1 + indices * step, 1 - (length - indices - 1) * step
    ).astype(np.float32)
    return (values * np.float32(length - 1)) / np.float32(length)


def resample_ct(values: np.ndarray, mapping: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sample a finite XYZ FP32 HU volume using the source output-to-input map.

    ``mapping`` is a 4x4 matrix mapping output voxel-center indices to input
    voxel-center indices. ``shape`` is the output ``(X, Y, Z)`` shape; the result is
    a float32 array of that shape. Normalization uses align_corners=False;
    out-of-bounds locations clamp to the input border.
    """
    if len(shape) != 3 or values.ndim != 3:
        raise ValueError("resample_ct requires a 3D volume and 3D output shape")
    if 0 in shape or values.size == 0:
        return np.empty(shape, dtype=np.float32)
    theta = _multiply4(
        _multiply4(_normalize(values.shape), mapping.astype(np.float32)),
        np.linalg.inv(_normalize(shape)),
    )[:3]
    axes = [_axis(n) for n in shape]
    small_grid = int(int(np.prod(shape)) * 12 < 400)
    mx, kernel = _resample_kernel()
    dims = mx.array(
        [*values.shape, *shape, small_grid],
        dtype=mx.uint32,
    )
    result = kernel(
        inputs=[
            mx.array(np.ascontiguousarray(values, dtype=np.float32)),
            mx.array(axes[0]),
            mx.array(axes[1]),
            mx.array(axes[2]),
            mx.array(np.ascontiguousarray(theta, dtype=np.float32).reshape(-1)),
            dims,
        ],
        grid=(int(np.prod(shape)), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shape],
        output_dtypes=[mx.float32],
        stream=mx.gpu,
    )[0]
    return np.array(result, dtype=np.float32)
