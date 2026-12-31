"""Read scalar HU voxels with an unambiguous coded NIfTI transform."""

from itertools import product
from pathlib import Path

import numpy as np
from medmlx_core.volumes import Volume, read_volume

from mlx_reason_ct._host_types import Affine, FloatArray
from mlx_reason_ct.errors import InvalidInputError

type LoadedCT = tuple[FloatArray, Affine]

# Spacing of float32 values just below 1. Rounding the sform and the quaternion
# moves a stored quaternion component by at most this much.
_QUATERNION_STEP = 2.0**-24


def _forms_agree(volume: Volume[np.float32]) -> bool:
    """Compare physical grid corners, allowing for NIfTI quaternion encoding."""
    corners = np.array(list(product(*[(-0.5, n - 0.5) for n in volume.data.shape])))

    def matches(affine: Affine) -> bool:
        delta = volume.qform[:3] - affine[:3]
        offsets = corners @ delta[:, :3].T + delta[:, 3]
        return bool(np.all(np.linalg.norm(offsets, axis=1) <= 0.1))

    if matches(volume.sform):
        return True
    # Near a half turn, float32 quaternion rounding can move a distant corner
    # by more than 0.1 mm. Compare the sform in the same encoding, but only
    # for orthogonal axes because set_qform silently removes shear. Compare the
    # stored quaternions: decoding maps different small angles to one rotation.
    axes = volume.sform[:3, :3]
    directions = axes / np.linalg.norm(axes, axis=0)
    if not np.allclose(directions.T @ directions, np.eye(3), rtol=0, atol=1e-6):
        return False
    encoded = volume.header.copy()
    encoded.set_qform(volume.sform, code=1)
    for name in ("quatern_b", "quatern_c", "quatern_d"):
        stored = volume.header[name]
        if abs(float(stored) - float(encoded[name])) > _QUATERNION_STEP:
            return False
        encoded[name] = stored
    # The rotations agree, so this compares spacing, handedness and origin.
    return matches(encoded.get_qform())


def load_ct(path: Path) -> LoadedCT:
    """Load one scalar 3D CT volume and its voxel-to-world affine.

    Args:
        path: NIfTI file (``.nii`` or ``.nii.gz``) holding Hounsfield-unit values.

    Returns:
        ``(values, affine)``. ``values`` is a finite float32 array in the file's
        storage axis order ``(i, j, k)``, with the header's slope/intercept scaling
        applied and no reorientation. ``affine`` is a float64 4x4 matrix mapping
        voxel indices to NIfTI RAS world coordinates in millimeters. The sform is
        used when coded, otherwise the qform. Meter and micron headers are converted to
        millimeters and unspecified units are taken as millimeters. The contents are
        expected to be HU but cannot be verified as such from the NIfTI metadata.

    Raises:
        MissingDependencyError: nibabel is not installed.
        InvalidInputError: the file is unreadable, has no coded qform or sform,
            has conflicting coded transforms after accounting for quaternion rounding,
            has a non-finite, non-affine or singular transform or a spatial unit
            other than unspecified, meter, millimeter or micron, or is not a
            finite nonempty 3D volume with real numeric voxels.
    """
    volume = read_volume(path, role="CT input")
    if not volume.qform_code and not volume.sform_code:
        raise InvalidInputError("NIfTI image has no coded qform or sform spatial transform")
    if volume.qform_code and volume.sform_code and not _forms_agree(volume):
        raise InvalidInputError("NIfTI qform and sform encode different spatial grids")
    return volume.data, volume.affine
