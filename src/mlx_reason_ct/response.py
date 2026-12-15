"""Durable report text and completion contract for native MLX generation."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from medmlx_core.files import publish

from mlx_reason_ct._payloads import JsonValue
from mlx_reason_ct.errors import InvalidInputError, ModelExecutionError
from mlx_reason_ct.tool_calls import ToolCallError, parse_tool_calls

THINK_END = "</think>"


@dataclass(frozen=True, slots=True)
class ReportFiles:
    """The report and provenance files owned by one generation request."""

    directory: Path

    def outputs(self) -> dict[str, str]:
        """Return the ``report``, ``response`` and ``metadata`` paths as POSIX strings."""
        return {
            "report": (self.directory / "report.txt").as_posix(),
            "response": (self.directory / "model_response.json").as_posix(),
            "metadata": (self.directory / "run.json").as_posix(),
        }

    def require_writable(self, *, overwrite: bool) -> None:
        """Raise ``InvalidInputError`` if the directory or an output path is unusable.

        An existing output file (or symlink) is an error unless ``overwrite`` is true.
        """
        if self.directory.exists() and not self.directory.is_dir():
            raise InvalidInputError(f"output_dir is not a directory: {self.directory}")
        for value in self.outputs().values():
            path = Path(value)
            if path.is_dir():
                raise InvalidInputError(f"Output is a directory: {path}; choose another output_dir")
            if (path.exists() or path.is_symlink()) and not overwrite:
                raise InvalidInputError(f"Output exists: {path}; pass overwrite=true to replace it")


def write_private_file(path: Path, content: str) -> None:
    """Write ``content`` to a staged path with mode 0600 for :func:`medmlx_core.files.publish`."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        file.write(content)


def split_thinking(response: str) -> tuple[str | None, str]:
    """Separate template thinking-mode reasoning from the final answer.

    With thinking enabled the template opens ``<think>`` in the prompt, so the
    decoded output is ``reasoning</think>answer``. Without the closing tag the
    whole response is the answer.
    """
    if THINK_END not in response:
        return None, response
    reasoning, answer = response.split(THINK_END, 1)
    return reasoning.strip(), answer.strip()


def prepare_response(
    response: str,
    metrics: Mapping[str, object],
    *,
    literal: bool = False,
    tools: Sequence[Mapping[str, JsonValue]] = (),
) -> tuple[str, str, ModelExecutionError | None]:
    """Format ``report.txt``, ``model_response.json``, and any incomplete-response error."""
    thinking, report = (None, response) if literal else split_thinking(response)
    if not literal:
        report = re.sub(r"\s*<answer>\s*</answer>\s*$", "", report)
    record: dict[str, object] = {"schema_version": 1, "report": report}
    if thinking is not None:
        record["thinking"] = thinking
    labels = None if literal else re.search(r"<answer>([^<]*)</answer>\s*$", report)
    if labels is not None:
        record["labels"] = [label.strip() for label in labels[1].split(",") if label.strip()]
    if tools:
        try:
            record["tool_calls"] = parse_tool_calls(report, tools)[1]
        except ToolCallError as error:
            record.update(tool_calls=[], tool_call_error=str(error))
    record.update(requires_human_review=True, generation=metrics)
    response_content = json.dumps(record, indent=2, allow_nan=False) + "\n"
    complete = bool(report.strip()) and bool(metrics["terminated_by_eos"])
    incomplete = (
        None
        if complete
        else ModelExecutionError(
            "NV-Reason-CT returned an empty or incomplete response. "
            "Partial output was retained; increase max_new_tokens for a truncated response."
        )
    )
    return report + "\n", response_content, incomplete


def save_response(
    output_dir: Path,
    response: str,
    metrics: Mapping[str, object],
    *,
    overwrite: bool = False,
    literal: bool = False,
    tools: Sequence[Mapping[str, JsonValue]] = (),
) -> dict[str, str]:
    """Write ``report.txt`` and ``model_response.json`` from decoded model text.

    ``response`` is split into optional thinking text and the answer, and a
    trailing empty ``<answer></answer>`` element is removed from the answer.
    With ``literal=True``, preserve the decoded constrained choice without that
    markup cleanup.
    A report or analysis ends with the checkpoint's finding labels as
    ``<answer> label, label </answer>``; that text stays in the answer and the
    record also lists them as ``labels``.
    ``metrics`` is stored under ``generation`` and must contain
    ``terminated_by_eos``. The JSON record always sets ``requires_human_review``.
    With ``tools``, the record also holds ``tool_calls``: the answer's function
    requests checked against those declarations, empty when it answered in prose.
    Markup that does not parse or breaks a declaration leaves ``tool_calls`` empty
    and sets ``tool_call_error``; the answer text is kept either way.

    Returns:
        The ``report`` and ``response`` paths.

    Raises:
        ModelExecutionError: the answer is empty or generation did not end at an
            EOS token. Both files are written before this is raised.
    """
    files = ReportFiles(output_dir)
    files.require_writable(overwrite=overwrite)
    outputs = files.outputs()
    report_path = Path(outputs["report"])
    response_path = Path(outputs["response"])
    report_text, response_content, incomplete = prepare_response(
        response, metrics, literal=literal, tools=tools
    )
    publish(
        {
            report_path: lambda staged: write_private_file(staged, report_text),
            response_path: lambda staged: write_private_file(staged, response_content),
        }
    )
    if incomplete is not None:
        raise incomplete
    return {"report": str(report_path), "response": str(response_path)}
