"""Reject unsupported CT data before coercion or voxel loading."""

import os
from importlib import import_module
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from mlx_reason_ct._host_types import Nibabel
from mlx_reason_ct.errors import InvalidInputError
from mlx_reason_ct.nifti import load_ct

nib = cast(Nibabel, import_module("nibabel"))


@pytest.mark.parametrize("angle", [0.001, 0.002])
def test_oblique_ct_allows_quaternion_roundoff_but_rejects_grid_drift(
    tmp_path: Path, angle: float,
) -> None:
    c, s = np.cos(angle), np.sin(angle)
    affine = np.eye(4)
    affine[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([-0.782, -0.782, 2.5])
    image = nib.Nifti1Image(np.zeros((512, 16, 2), dtype=np.int16), affine)
    image.set_qform(affine, 1)
    path = tmp_path / "oblique.nii"
    nib.save(image, path)
    _, actual = load_ct(path)
    np.testing.assert_allclose(actual, affine, rtol=0, atol=1e-7)

    # A small scale mismatch accumulates to half a millimeter across the scan.
    affine[0, 0] -= 0.001
    image.set_qform(affine, 1)
    nib.save(image, path)
    with pytest.raises(InvalidInputError, match="different spatial grids"):
        load_ct(path)


def _save_forms(path: Path, qform_angle: float, sform_angle: float, spacing: float) -> None:
    """Save a CT whose coded forms differ only by a rotation about the slice axis."""
    def affine(angle: float) -> np.ndarray:
        c, s = np.cos(angle), np.sin(angle)
        result = np.eye(4)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        result[:3, :3] = rotation @ np.diag([-spacing, -spacing, 2.5])
        return result

    image = nib.Nifti1Image(np.zeros((512, 512, 2), dtype=np.int16), affine(sform_angle))
    image.set_qform(affine(qform_angle), 1)
    nib.save(image, path)


@pytest.mark.parametrize("angle", [0.0012, -0.0012])
def test_rotations_that_decode_alike_are_still_compared(tmp_path: Path, angle: float) -> None:
    # Nibabel decodes both quaternions to the same matrix, 0.68 mm off at a corner.
    path = tmp_path / "conflict.nii"
    _save_forms(path, 0.0, angle, 0.782)
    with pytest.raises(InvalidInputError, match="different spatial grids"):
        load_ct(path)


def test_opposite_small_rotations_conflict(tmp_path: Path) -> None:
    path = tmp_path / "opposite.nii"
    _save_forms(path, -0.0012, 0.0012, 0.782)
    with pytest.raises(InvalidInputError, match="different spatial grids"):
        load_ct(path)


def test_matching_rotation_at_the_decoding_threshold_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "threshold.nii"
    _save_forms(path, 0.0012918707418145283, 0.0012918707418145283, 0.6)
    values, _ = load_ct(path)
    assert values.shape == (512, 512, 2)


def test_qform_cannot_represent_a_sheared_sform(tmp_path: Path) -> None:
    affine = np.eye(4)
    affine[1, 0] = 0.01
    image = nib.Nifti1Image(np.zeros((64, 64, 2), dtype=np.int16), affine)
    image.set_qform(affine, 1)  # Nibabel removes shear from the quaternion.
    path = tmp_path / "shear.nii"
    nib.save(image, path)
    with pytest.raises(InvalidInputError, match="different spatial grids"):
        load_ct(path)


def test_complex_voxels_are_not_silently_converted_to_hu(tmp_path: Path) -> None:
    path = tmp_path / "complex.nii"
    source = Path(
        os.environ.get("MEDMLX_TEST_CT", Path.home() / ".cache/medmlx/test-data/hcc_063_ct.nii.gz")
    )
    if not source.is_file():
        pytest.skip("sourced test CT volume is not available")
    ct = np.asarray(nib.load(str(source)).dataobj, dtype=np.float32)
    values = ct[100:102, 210:212, 55:57].astype(np.complex64)
    image = nib.Nifti1Image(values + np.complex64(99j), np.eye(4))
    nib.save(image, path)
    with pytest.raises(InvalidInputError):
        load_ct(path)
