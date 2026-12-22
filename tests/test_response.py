"""Report output paths must not redirect patient-derived text."""

from pathlib import Path
from stat import S_IMODE
from time import perf_counter
from typing import cast

import numpy as np
import pytest

from mlx_reason_ct.api import _finish_report  # pyright: ignore[reportPrivateUsage]
from mlx_reason_ct.ct_crop import CTCrop
from mlx_reason_ct.errors import InvalidInputError
from mlx_reason_ct.processor_mlx import Processor
from mlx_reason_ct.response import ReportFiles


class _Decoder:
    def decode(self, tokens: list[int]) -> str:
        return "finding"


def _write_report(output_dir: Path, *, overwrite: bool = False, score: float = 1.0) -> None:
    """Write one completed generation as the one-shot and session calls do."""
    affine = np.eye(4)
    values = np.zeros((1, 1, 1), dtype=np.float32)
    crop = CTCrop(values, affine, affine, affine, values.shape, ((0, 0),) * 3, (0, 0, 0), None)
    _finish_report(
        "ct.nii", output_dir, ReportFiles(output_dir), cast(Processor, _Decoder()), "bfloat16",
        crop, [0], {"terminated_by_eos": True, "score": score},
        peak_mlx_memory_bytes=0, started=perf_counter(), precision="fast-bf16",
        anatomy_region=None, prior_turns=0, overwrite=overwrite, checkpoint_revision=None,
    )


@pytest.mark.parametrize("name", ["report.txt", "model_response.json", "run.json"])
def test_overwrite_replaces_output_symlink_without_writing_target(
    tmp_path: Path, name: str
) -> None:
    """An existing output symlink cannot redirect a report into another file."""
    destination = tmp_path / "destination.txt"
    destination.write_text("preserve")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / name).symlink_to(destination)

    _write_report(output_dir, overwrite=True)

    assert destination.read_text() == "preserve"
    assert not (output_dir / name).is_symlink()
    assert S_IMODE((output_dir / name).stat().st_mode) == 0o600


def test_nonfinite_metrics_leave_existing_outputs(tmp_path: Path) -> None:
    report = tmp_path / "report.txt"
    response = tmp_path / "model_response.json"
    report.write_text("old report", encoding="utf-8")
    response.write_text("old response", encoding="utf-8")

    with pytest.raises(ValueError, match="Out of range float values"):
        _write_report(tmp_path, overwrite=True, score=float("nan"))

    assert report.read_text(encoding="utf-8") == "old report"
    assert response.read_text(encoding="utf-8") == "old response"


def test_no_overwrite_conflict_on_response_keeps_report_absent(tmp_path: Path) -> None:
    response = tmp_path / "model_response.json"
    response.write_text("existing", encoding="utf-8")

    with pytest.raises(InvalidInputError, match="pass overwrite=true"):
        _write_report(tmp_path)

    assert not (tmp_path / "report.txt").exists()
    assert response.read_text(encoding="utf-8") == "existing"
