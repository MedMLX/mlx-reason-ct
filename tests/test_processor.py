"""Verify image geometry and prompt expansion for the native CT model."""

import json
from pathlib import Path

import pytest

from mlx_reason_ct.errors import InvalidInputError, InvalidPromptError
from mlx_reason_ct.processor_mlx import Processor


@pytest.mark.parametrize(
    "field,value",
    [
        ("final_grid_size", [0, 24, 24]),
        ("final_grid_size", [24.0, 24, 24]),
        ("spatial_size", [192, 192, 1000000]),
        ("pixdim", [0, 2, 2]),
        ("pixdim", [float("nan"), 2, 2]),
        ("pixdim", [10**400, 2, 2]),
    ],
)
def test_processor_rejects_unsupported_geometry(tmp_path: Path, field: str, value: object) -> None:
    # A real minimal tokenizer keeps this check at model-folder admission.
    (tmp_path / "tokenizer.json").write_text(
        json.dumps({
            "model": {
                "type": "WordLevel", "vocab": {"<|image_pad|>": 0}, "unk_token": "<|image_pad|>"
            }
        })
    )
    (tmp_path / "chat_template.jinja").write_text("<|image_pad|>")
    config: dict[str, object] = {
        "final_grid_size": [24, 24, 24],
        "spatial_size": [192, 192, 192],
        "pixdim": [2.0, 2.0, 2.0],
    }
    processor_dir = tmp_path / "image_processor_3d"
    processor_dir.mkdir()
    config_path = processor_dir / "preprocessor_config.json"
    config_path.write_text(json.dumps(config))
    processor = Processor(tmp_path)
    assert processor.grid == (24, 24, 24)
    config[field] = value
    config_path.write_text(json.dumps(config))
    with pytest.raises(InvalidInputError):
        Processor(tmp_path)


def test_prompt_ids_match_the_expanded_template(tmp_path: Path) -> None:
    """Preserve text on both sides of the image and every 3D patch position."""
    marker = "<|image_pad|>"
    special = {
        "id": 2, "content": marker, "single_word": False, "lstrip": False, "rstrip": False,
        "normalized": False, "special": True,
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "added_tokens": [special],
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, marker: 2}, "merges": []},
    }))
    (tmp_path / "chat_template.jinja").write_text("aa<|image_pad|>{{messages[0].content[1].text}}")
    config = tmp_path / "image_processor_3d"
    config.mkdir()
    (config / "preprocessor_config.json").write_text(json.dumps({
        "final_grid_size": [24] * 3, "spatial_size": [192] * 3, "pixdim": [2] * 3,
    }))
    processor = Processor(tmp_path)
    prompt = processor.prompt("bbb", False)
    expanded = "aa" + marker * 24**3 + "bbb"
    assert prompt.input_ids.tolist() == [processor.tokenizer.encode(
        expanded, add_special_tokens=False
    ).ids]
    assert prompt.image_start == 2
    assert prompt.position_ids[:, 0, [2, 2 + 24**3 - 1, 2 + 24**3]].tolist() == [[2, 25, 26]] * 3
    with pytest.raises(InvalidPromptError, match="one CT image marker"):
        processor.prompt(marker, False)
