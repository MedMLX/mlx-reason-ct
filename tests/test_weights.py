"""Published bundle admission checks."""

import json
import sys
from importlib import import_module
from pathlib import Path

import pytest
from huggingface_hub import DryRunFileInfo
from medmlx_core.weights import weights_revision

from mlx_reason_ct import cli
from mlx_reason_ct import mlx_weights as weights
from mlx_reason_ct.errors import InvalidInputError


def download_inventory(revision: str) -> list[DryRunFileInfo]:
    """Return a complete Hub dry-run result for a cached synthetic bundle."""
    return [
        DryRunFileInfo(
            commit_hash=revision,
            file_size=0,
            filename=name,
            is_cached=True,
            local_path=name,
            will_download=False,
        )
        for name in (
            *weights.RUNTIME_FILES,
            weights.MANIFEST,
            *(f"mlx/{s}" for s in weights.SHARDS),
        )
    ]


def shard_bytes() -> bytes:
    """Return a complete safetensors file holding one float32 value."""
    header = json.dumps(
        {
            "__metadata__": {"format": "mlx"},
            "value": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        }
    ).encode()
    return len(header).to_bytes(8, "little") + header + bytes(4)


def make_bundle(directory: Path) -> Path:
    """Create a minimal bundle for manifest and asset admission tests."""
    directory.mkdir()
    for name in weights.RUNTIME_FILES:
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("synthetic " + name)
    shard_dir = directory / "mlx"
    shard_dir.mkdir()
    for name in weights.SHARDS:
        (shard_dir / name).write_bytes(shard_bytes())
    (shard_dir / "manifest.json").write_text(
        json.dumps(
            {
                "engine": weights.ENGINE,
                "revision": weights.REVISION,
                "dtype": "float32",
                "shards": list(weights.SHARDS),
            }
        )
    )
    return directory


@pytest.mark.parametrize(
    "corruption",
    [
        "shard",
        "inventory",
        "mapping-inventory",
        "duplicate-shard",
        "nested-shard",
        "invalid-utf8",
        "revision",
        "engine",
        "dtype",
        "missing-manifest",
        "manifest-json",
        "non-object",
    ],
)
def test_bundle_rejects_corruption(tmp_path: Path, corruption: str) -> None:
    bundle = make_bundle(tmp_path / "bundle")
    manifest_path = bundle / "mlx/manifest.json"
    weights.read_manifest(bundle)  # The positive control reaches the same admission owner.
    if corruption == "shard":
        (bundle / "mlx/vision.safetensors").unlink()
    elif corruption == "missing-manifest":
        manifest_path.unlink()
    elif corruption == "manifest-json":
        manifest_path.write_text("{")
    elif corruption == "invalid-utf8":
        manifest_path.write_bytes(b"\xff")
    elif corruption == "non-object":
        manifest_path.write_text("[1, 2, 3]")
    else:
        manifest = json.loads(manifest_path.read_text())
        if corruption == "inventory":
            manifest["shards"].remove("vision.safetensors")
        elif corruption == "duplicate-shard":
            manifest["shards"].append("vision.safetensors")
        elif corruption == "nested-shard":
            manifest["shards"][0] = ["vision.safetensors"]
        elif corruption == "mapping-inventory":
            shards = dict.fromkeys(weights.SHARDS, "unused")
            manifest["shards"] = shards
            manifest_path.write_text(json.dumps(manifest))
            assert weights.read_manifest(bundle)["revision"] == weights.REVISION
            shards.pop(weights.SHARDS[0])
        elif corruption == "engine":
            manifest["engine"] = "other"
        elif corruption == "dtype":
            manifest["dtype"] = "bfloat16"
            manifest_path.write_text(json.dumps(manifest))
            assert weights.read_manifest(bundle)["dtype"] == "bfloat16"
            manifest["dtype"] = "float16"
        else:
            manifest["revision"] = "incorrect"
        manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(InvalidInputError):
        weights.read_manifest(bundle)


@pytest.mark.parametrize(
    "content",
    [
        b"",
        shard_bytes()[:4],
        shard_bytes()[:-1],
        (2**63).to_bytes(8, "little") + shard_bytes()[8:],
        (2).to_bytes(8, "little") + b"{}",
        (2).to_bytes(8, "little") + b"[]",
        (1).to_bytes(8, "little") + b"\xff",
    ],
    ids=["empty", "short-length", "short-data", "huge-length", "no-tensors", "list", "not-utf8"],
)
def test_incomplete_shard_is_rejected_before_loading(tmp_path: Path, content: bytes) -> None:
    """Name the damaged shard instead of reporting the bundle as verified."""
    bundle = make_bundle(tmp_path / "bundle")
    weights.require_runtime_assets(bundle)
    # The last shard is the one a load would reach only after reading all the others.
    (bundle / "mlx" / weights.SHARDS[-1]).write_bytes(content)
    for check in (weights.read_manifest, weights.require_runtime_assets):
        with pytest.raises(InvalidInputError, match=weights.SHARDS[-1]):
            check(bundle)


def test_download_records_the_fetched_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record the downloaded commit so runs on the folder report it as weights_revision."""
    revision = "b" * 40
    model_dir = tmp_path / "models"

    def snapshot_download(
        repo_id: str, *, revision: str, local_dir: Path, dry_run: bool = False
    ) -> str | list[DryRunFileInfo]:
        """Stand in for the Hub with a complete bundle."""
        if dry_run:
            return download_inventory(revision)
        return str(make_bundle(Path(local_dir)))

    monkeypatch.setattr(import_module("huggingface_hub"), "snapshot_download", snapshot_download)
    monkeypatch.setattr(
        sys,
        "argv",
        ["mlx-reason-ct", "download", "--revision", revision, "--model-dir", str(model_dir)],
    )
    assert cli.main() == 0
    assert weights_revision(model_dir) == revision


@pytest.mark.parametrize("fault", ["missing-remote-shard", "stale-file", "pending-download"])
def test_download_cannot_label_a_mixed_bundle_as_the_requested_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    revision = "c" * 40
    bundle = make_bundle(tmp_path / "bundle")
    (bundle / ".medmlx-revision").write_text("b" * 40 + "\n")
    inventory = download_inventory(revision)
    if fault == "missing-remote-shard":
        inventory.pop()
    elif fault == "stale-file":
        inventory[-1].commit_hash = "b" * 40
    else:
        inventory[-1].will_download = True

    def snapshot_download(
        repo_id: str, *, revision: str, local_dir: Path, dry_run: bool = False
    ) -> str | list[DryRunFileInfo]:
        # A local_dir download can leave old files in place; only Hub metadata
        # distinguishes them from a complete download of the requested commit.
        return inventory if dry_run else str(local_dir)

    monkeypatch.setattr(import_module("huggingface_hub"), "snapshot_download", snapshot_download)
    monkeypatch.setattr(
        sys,
        "argv",
        ["mlx-reason-ct", "download", "--revision", revision, "--model-dir", str(bundle)],
    )
    with pytest.raises(InvalidInputError):
        cli.main()
    assert not (bundle / ".medmlx-revision").exists()
