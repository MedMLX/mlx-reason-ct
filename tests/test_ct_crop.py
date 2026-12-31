"""Recorded MONAI resampling and oblique geometry on HCC-TACE CT."""

from __future__ import annotations

import os
from importlib import import_module
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from mlx_reason_ct._host_types import Nibabel
from mlx_reason_ct.ct_crop import anatomy_crop, load_anatomy_ct
from mlx_reason_ct.ct_resample import resample_ct

nib = cast(Nibabel, import_module("nibabel"))


def test_centered_crop_follows_monai_integer_centers() -> None:
    """MONAI centers a 192-voxel crop at index 97 on a 194-voxel axis."""
    values = np.empty((194, 195, 198), dtype=np.int8)
    assert anatomy_crop(values, None, (192, 192, 192), spacing=(2, 2, 2)) == ((1, 1, 3), None)


def real_reference(filename: str) -> Path:
    """Locate a local recording, or name the command that makes it."""
    default = Path(__file__).resolve().parents[1] / "work/real-reference"
    path = Path(os.environ.get("MEDMLX_TEST_REFERENCES", str(default))) / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Record it with scripts/record_ct_resampling_reference.py"
        )
    return path


@pytest.mark.parametrize("case", [0, 1, 2, 3])
def test_resampling_matches_original_float32_processor_grid(case: int) -> None:
    fixture = Path(__file__).parent / "fixtures/nv_reason_ct" / f"ct_resampling-{case}.npz"
    with np.load(fixture) as config, np.load(real_reference(fixture.name)) as data:
        expected = cast(np.ndarray, data["expected"])
        actual = resample_ct(
            cast(np.ndarray, data["values"]), cast(np.ndarray, config["mapping"]), expected.shape
        )
    # CPU affine-grid rounding differs between the Linux reference and macOS.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.0012)


def test_oblique_anisotropic_resampling_obeys_geometry(tmp_path: Path) -> None:
    with np.load(real_reference("ct_resampling-0.npz")) as data:
        values = cast(np.ndarray, data["values"])
    angle = 0.17
    rotation = np.array(
        [[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]]
    )
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag([-3.0, -2.4, 4.0])
    affine[:3, 3] = (12.0, -30.0, 4.0)
    image = nib.Nifti1Image(values, affine)
    image.header.set_xyzt_units("mm")
    path = tmp_path / "oblique.nii.gz"
    nib.save(image, path)
    with pytest.warns(RuntimeWarning, match="superior-edge"):
        result = load_anatomy_ct(path, "abdomen", roi=(13, 8, 21))
    assert result.resampled_shape == (13, 8, 21)
    assert result.start == (0, 0, 0)
    np.testing.assert_allclose(
        result.affine[:3, :3], rotation @ np.diag([-2.0, -2.0, 2.0]), atol=1e-6, rtol=0
    )
    # Output index (4, 3, 8) samples input (8/3, 6/2.4, 4).
    expected = values[2, 2, 4] / 6 + values[3, 2, 4] / 3 + values[2, 3, 4] / 6 + values[3, 3, 4] / 3
    assert float(result.values[4, 3, 8]) == pytest.approx(float(expected), abs=0.001)
    np.testing.assert_allclose(result.affine[:3, 3], [12.0, -30.0, 4.0], atol=1e-6, rtol=0)
