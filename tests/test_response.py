"""Report output paths must not redirect patient-derived text."""

from pathlib import Path
from stat import S_IMODE

import pytest

from mlx_reason_ct.errors import InvalidInputError, ModelExecutionError
from mlx_reason_ct.response import save_response


@pytest.mark.parametrize("name", ["report.txt", "model_response.json"])
def test_overwrite_replaces_output_symlink_without_writing_target(
    tmp_path: Path, name: str
) -> None:
    """An existing output symlink cannot redirect a report into another file."""
    destination = tmp_path / "destination.txt"
    destination.write_text("preserve")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / name).symlink_to(destination)

    save_response(output_dir, "finding", {"terminated_by_eos": True}, overwrite=True)

    assert destination.read_text() == "preserve"
    assert not (output_dir / name).is_symlink()
    assert S_IMODE((output_dir / name).stat().st_mode) == 0o600


def test_save_response_rejects_nonfinite_metrics_without_touching_outputs(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    report = output_dir / "report.txt"
    response = output_dir / "model_response.json"
    report.write_text("old report", encoding="utf-8")
    response.write_text("old response", encoding="utf-8")

    with pytest.raises(ValueError, match="Out of range float values"):
        save_response(
            output_dir,
            "new report",
            {"terminated_by_eos": True, "score": float("nan")},
            overwrite=True,
        )

    assert report.read_text(encoding="utf-8") == "old report"
    assert response.read_text(encoding="utf-8") == "old response"


def test_incomplete_generation_keeps_both_response_files(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    with pytest.raises(ModelExecutionError, match="incomplete response"):
        save_response(output_dir, "partial finding", {"terminated_by_eos": False})

    assert (output_dir / "report.txt").read_text(encoding="utf-8") == "partial finding\n"
    assert (output_dir / "model_response.json").is_file()


def test_no_overwrite_conflict_on_response_keeps_report_absent(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    response = output_dir / "model_response.json"
    response.write_text("existing", encoding="utf-8")

    with pytest.raises(InvalidInputError, match="pass overwrite=true"):
        save_response(output_dir, "finding", {"terminated_by_eos": True})

    assert not (output_dir / "report.txt").exists()
    assert response.read_text(encoding="utf-8") == "existing"
