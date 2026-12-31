"""Physical CT resampling (Metal) and enclosed-air anatomy crops.

The crop policy follows NVIDIA NV-Reason-CT revision 386b93e (OpenMDW-1.1).
Spacing/extent arithmetic follows MONAI 1.6.0 (Apache-2.0).
See THIRD_PARTY_NOTICES.md. Affines map voxel indices to NIfTI RAS millimeters;
LPS names array axis directions, not the affine world coordinate convention.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import cast

import numpy as np
from medmlx_core.transforms import spacing_grid as _core_spacing_grid

from mlx_reason_ct._host_types import Ndimage, Nibabel
from mlx_reason_ct.ct_resample import resample_ct
from mlx_reason_ct.nifti import LoadedCT, load_ct


@dataclass(frozen=True)
class CTCrop:
    """HU crop with explicit source and resampled/padded voxel geometry.

    Array axes are ``(X, Y, Z)`` and oriented LPS (index increases toward patient
    left, posterior, superior). All affines map voxel indices to NIfTI RAS
    millimeters.

    Attributes:
        values: float32 HU crop, shape equal to the requested ROI.
        affine: voxel-to-RAS affine of ``values``.
        source_affine: affine of the input file as read.
        resampled_affine: affine of the LPS-oriented, resampled volume before padding.
        resampled_shape: shape of that resampled volume.
        padding: per-axis ``(before, after)`` voxel counts of -1000 HU air padding
            added to reach the ROI size.
        start: crop origin within the padded array, per axis.
        bounds: ``(low, high)`` inclusive z indices of the selected region in the
            padded array, or ``None`` when no region was requested or the
            heuristic fell back to the superior-edge crop.
    """

    values: np.ndarray
    affine: np.ndarray
    source_affine: np.ndarray
    resampled_affine: np.ndarray
    resampled_shape: tuple[int, ...]
    padding: tuple[tuple[int, int], ...]
    start: tuple[int, ...]
    bounds: tuple[int, int] | None

    def geometry(self) -> dict[str, object]:
        """Return the JSON-serializable geometry record stored in ``run.json``.

        ``anatomy_fallback`` means region bounds are absent. It is also true for
        an intentional centered crop, so interpret it with the requested region.
        """
        return {
            "source_affine_ras_mm": self.source_affine.tolist(),
            "resampled_affine_ras_mm": self.resampled_affine.tolist(),
            "crop_affine_ras_mm": self.affine.tolist(),
            "resampled_shape_xyz": list(self.resampled_shape),
            "padding_xyz": [list(p) for p in self.padding],
            "crop_start_padded_xyz": list(self.start),
            "region_bounds_padded_z": None if self.bounds is None else list(self.bounds),
            "anatomy_fallback": self.bounds is None,
            "array_orientation": "LPS",
            "array_axes": "xyz",
            "units": "HU",
        }


def spacing_grid(
    shape: tuple[int, ...],
    affine: np.ndarray,
    spacing: tuple[float, float, float],
    *,
    keep_fraction: float = 0.1,
) -> tuple[tuple[int, ...], np.ndarray]:
    """Compute the output grid MONAI uses for non-diagonal resampling to ``spacing``.

    Args:
        shape: input voxel counts per axis.
        affine: 4x4 voxel-to-world affine of the input, in millimeters.
        spacing: target voxel size in millimeters per axis.
        keep_fraction: an axis whose current spacing is within this fraction of
            the target (plus 1e-3 mm) keeps its current spacing instead of the
            target.

    Returns:
        ``(size, destination_affine)``: output voxel counts and the 4x4 affine
        of the output grid. Counts follow MONAI's rounded voxel-center extent;
        rounding can leave the last input center beyond the last output center.
    """
    original = np.linalg.norm(affine[:3, :3], axis=0)
    target = np.asarray(spacing, dtype=np.float64)
    target = np.where(
        (original >= target * (1 - keep_fraction) - 1e-3)
        & (original <= target * (1 + keep_fraction) + 1e-3),
        original,
        target,
    )
    destination, size = _core_spacing_grid(affine, shape, [float(v) for v in target])
    return size, destination


def lung_air_bounds(
    values: np.ndarray, *, spacing: tuple[float, float, float]
) -> tuple[int, int, int] | None:
    """Return body base and superior enclosed-air cluster bounds in LPS axes.

    This intensity heuristic is a crop selector, never a segmentation or diagnosis.
    Thresholds and connectivity are the pinned NVIDIA processor's policy.

    Args:
        values: ``(X, Y, Z)`` HU array oriented LPS, so z increases superiorly.
        spacing: voxel size in millimeters per axis.

    Returns:
        ``(body_low_z, air_low_z, air_high_z)`` voxel indices: the lowest slice
        with HU above -500, and the inclusive z range of the selected air
        clusters. ``None`` if there is no body, no enclosed air, or the selected
        air totals under 250 mL.
    """
    ndimage = cast(Ndimage, import_module("scipy.ndimage"))
    # Enclosed air is what a per-axial-slice hole fill adds to the body mask.
    body = values > -500
    body_z = np.flatnonzero(body.any(axis=(0, 1)))
    if not len(body_z):
        return None
    # With the default 4-connectivity, a hole is exactly a background
    # component that touches none of the four edges of its axial slice.
    air = np.zeros(body.shape, dtype=bool)
    for z in body_z:
        islands, n = ndimage.label(~body[:, :, z])
        enclosed = np.ones(n + 1, dtype=bool)
        enclosed[0] = False
        enclosed[islands[0]] = enclosed[islands[-1]] = False
        enclosed[islands[:, 0]] = enclosed[islands[:, -1]] = False
        air[:, :, z] = enclosed[islands]

    # Crop to occupied voxels before allocating integer component labels.
    # Keep the original axis order so equal-size ties resolve identically.
    zs = np.flatnonzero(air.any(axis=(0, 1)))
    if not len(zs):
        return None
    xs = np.flatnonzero(air.any(axis=(1, 2)))
    ys = np.flatnonzero(air.any(axis=(0, 2)))
    offset = int(zs[0])
    labels, count = ndimage.label(
        air[xs[0] : xs[-1] + 1, ys[0] : ys[-1] + 1, offset : zs[-1] + 1]
    )
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    # Keep air clusters at least a tenth the size of the largest, start from the most
    # superior one (ties broken by size), and join others whose gap is at most 40 mm
    # and whose combined z extent stays within 500 mm.
    candidates = np.flatnonzero(sizes >= 0.1 * sizes.max())
    boxes = ndimage.find_objects(labels, count)
    summaries: list[tuple[int, int, int, int]] = []
    for component in candidates[candidates != 0]:
        box = boxes[int(component) - 1]
        if box is None:
            continue
        z_slice = box[2]
        summaries.append(
            (int(component), int(sizes[component]), int(z_slice.start), int(z_slice.stop) - 1)
        )
    summaries.sort(key=lambda item: (item[3], item[1]), reverse=True)
    if not summaries:
        return None
    first = summaries[0]
    selected, z_min, z_max = [first[0]], first[2], first[3]
    for component, _size, low, high in summaries[1:]:
        if max(0, z_min - high - 1) * spacing[2] > 40:
            continue
        next_low = min(z_min, low)
        if (z_max - next_low + 1) * spacing[2] > 500:
            continue
        selected.append(component)
        z_min, z_max = next_low, max(z_max, high)
    # Drop air more than 500 mm below the superior edge.
    low = max(z_min, z_max - max(1, int(np.ceil(500 / spacing[2]))) + 1)
    if low <= z_min:
        total_voxels = sum(int(sizes[component]) for component in selected)
        air_low, air_high = z_min, z_max
    else:
        keep = np.zeros(count + 1, dtype=bool)
        keep[selected] = True
        sub = keep[labels[:, :, low : z_max + 1]]
        zs = np.flatnonzero(sub.any(axis=(0, 1)))
        if not len(zs):
            return None
        total_voxels = int(sub.sum())
        air_low, air_high = low + int(zs.min()), low + int(zs.max())
    if float(total_voxels) * float(np.prod(spacing)) / 1000 < 250:
        return None
    return int(body_z.min()), air_low + offset, air_high + offset


def anatomy_crop(
    values: np.ndarray,
    region: str | None,
    roi: tuple[int, int, int],
    *,
    spacing: tuple[float, float, float],
) -> tuple[tuple[int, ...], tuple[int, int] | None]:
    """Choose the pinned chest/abdomen crop, or a plain centered crop, in an
    already padded LPS HU array.

    Returns ``(start, bounds)``: the crop origin per ``(X, Y, Z)`` axis and the
    selected inclusive z range (``None`` for ``region=None`` or on fallback).
    Raises ``ValueError`` for an unknown region or an array smaller than ``roi``.
    If a chest or abdomen region cannot be located, a ``RuntimeWarning`` is
    issued and the z origin is set so the crop ends at the superior edge.

    ``region=None`` matches the pinned processor's own fallback when no
    anatomy region is requested: a centered crop on every axis, with no lung
    detection and no fallback warning (``AnatomySpatialCropd`` defers to plain
    ``CenterSpatialCropd`` in that case).
    """
    if region is not None and region not in {"chest", "abdomen"}:
        raise ValueError("anatomy_region must be None, 'chest', or 'abdomen'")
    if any(n < r for n, r in zip(values.shape, roi, strict=True)):
        raise ValueError("Anatomy crop requires padding to at least the ROI size")
    if region is None:
        # MONAI CenterSpatialCrop uses integer voxel centers on the padded grid.
        return tuple(n // 2 - r // 2 for n, r in zip(values.shape, roi, strict=True)), None
    centers = [(values.shape[i] - 1) / 2 for i in range(3)]
    lungs = lung_air_bounds(values, spacing=spacing)
    bounds = None
    if lungs is not None:
        body_low, lung_low, lung_high = lungs
        if region == "chest":
            bounds = (lung_low, lung_high)
        else:
            # Abdomen: a window of up to 300 mm, clipped at the body base, whose top is
            # 100 mm above the lowest selected lung air.
            high = min(values.shape[2] - 1, lung_low + int(np.ceil(100 / spacing[2])))
            low = max(body_low, high - int(np.ceil(300 / spacing[2])) + 1)
            if low <= high:
                bounds = (low, high)
    if bounds is not None:
        centers[2] = (bounds[0] + bounds[1]) / 2
    start = [
        max(0, min(round(c - r / 2), n - r))
        for c, r, n in zip(centers, roi, values.shape, strict=True)
    ]
    if bounds is None:
        warnings.warn(
            f"Could not determine {region} z bounds; using the source superior-edge crop.",
            RuntimeWarning,
            stacklevel=2,
        )
        start[2] = values.shape[2] - roi[2]
    return tuple(start), bounds


def load_anatomy_ct(
    path: Path | LoadedCT,
    region: str | None,
    *,
    spacing: tuple[float, float, float] = (2.0, 2.0, 2.0),
    roi: tuple[int, int, int] = (192, 192, 192),
) -> CTCrop:
    """Read, orient, resample on Metal, air-pad and select a CT crop on CPU.

    Accept a path or the result of ``load_ct``. Reorient to LPS array axes,
    resample to ``spacing`` (mm) when the grid differs, pad with -1000 HU to
    at least ``roi``, and crop to ``roi`` voxels per ``(X, Y, Z)`` axis.

    Raises:
        InvalidInputError: the NIfTI file is unusable (see ``load_ct``).
        ValueError: ``region`` is not ``None``, ``"chest"`` or ``"abdomen"``.
    """
    nib = cast(Nibabel, import_module("nibabel"))
    values, source_affine = load_ct(path) if isinstance(path, Path) else path
    transform = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(source_affine),
        nib.orientations.axcodes2ornt("LPS"),
    )
    orientation_affine: np.ndarray = nib.orientations.inv_ornt_aff(transform, values.shape)
    affine = source_affine @ orientation_affine
    values = nib.orientations.apply_orientation(values, transform)
    shape, resampled_affine = spacing_grid(values.shape, affine, spacing)
    mapping: np.ndarray = np.asarray(np.linalg.solve(affine, resampled_affine))
    if shape != values.shape or not np.allclose(mapping, np.eye(4), atol=1e-3):
        values = resample_ct(values, mapping, shape)
    widths = tuple(
        (max(0, r - n) // 2, max(0, r - n) - max(0, r - n) // 2)
        for n, r in zip(shape, roi, strict=True)
    )
    values = np.pad(values, widths, constant_values=-1000.0)
    start, bounds = anatomy_crop(values, region, roi, spacing=spacing)
    values = values[tuple(slice(a, a + r) for a, r in zip(start, roi, strict=True))]
    crop_affine = resampled_affine.copy()
    crop_affine[:3, 3] += crop_affine[:3, :3] @ (
        np.asarray(start) - np.asarray([p[0] for p in widths])
    )
    return CTCrop(
        np.ascontiguousarray(values),
        crop_affine,
        source_affine,
        resampled_affine,
        shape,
        widths,
        start,
        bounds,
    )
