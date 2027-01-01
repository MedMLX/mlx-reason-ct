"""Model bundle admission for the published native safetensors shards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from mlx_reason_ct._payloads import BundleManifest
from mlx_reason_ct.errors import InvalidInputError

#: The medmlx-core entry for the BF16 bundle. Releases up to 0.10.1 read only the
#: FP32 bundle, under the "mlx-reason-ct" entry, so that entry must keep its commit.
WEIGHTS_ID = "mlx-reason-ct-bf16"
REVISION = "386b93e034983f6c1fc841a43833a1b6a0cd9c13"
ENGINE = "nv_reason_ct_mlx.fp32.v1"
#: Shard dtypes the loader accepts; both hold the same BF16 source values.
DTYPES = ("bfloat16", "float32")
MANIFEST = "mlx/manifest.json"
#: The only shard holding ``model.vision3d.*`` tensors.
VISION_SHARD = "vision.safetensors"
SHARDS = (
    VISION_SHARD,
    "embedding.safetensors",
    "norm.safetensors",
    *(f"layer_{i:02d}.safetensors" for i in range(32)),
)
MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "image_processor_3d/preprocessor_config.json",
)
RUNTIME_FILES = ("LICENSE", *MODEL_FILES)


def _require_complete_shard(path: Path) -> None:
    """Raise InvalidInputError unless ``path`` holds every byte its header declares.

    An interrupted copy or download leaves a short file. Only the safetensors
    header is read, so this takes milliseconds and no tensor memory.
    """
    size = path.stat().st_size
    with path.open("rb") as file:
        length = int.from_bytes(file.read(8), "little")
        # Bound the read by the file, since a damaged length can be any 64-bit value.
        header = file.read(length) if 0 < length <= size - 8 else b""
    try:
        tensors = cast(dict[str, dict[str, list[int]]], json.loads(header))
        end = max(
            entry["data_offsets"][1] for name, entry in tensors.items() if name != "__metadata__"
        )
        complete = size == 8 + length + end
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError) as error:
        raise InvalidInputError(f"Model shard is not a safetensors file: {path.name}") from error
    if not complete:
        raise InvalidInputError(f"Model shard is incomplete: {path.name}")


def require_runtime_assets(model_dir: Path) -> None:
    """Require actual processor files and native shards, without a conversion receipt.

    This checks that each file exists and each shard is complete. The processor
    parses its real configuration and the native loader checks shard dtypes. Source
    identity is not inferred from a sidecar, directory name, or conversion metadata.
    """
    for name in (*MODEL_FILES, *(f"mlx/{shard}" for shard in SHARDS)):
        if not (model_dir / name).is_file():
            raise InvalidInputError(f"NV-Reason-CT model asset missing: {name}")
    for shard in SHARDS:
        _require_complete_shard(model_dir / "mlx" / shard)


def read_manifest(model_dir: Path) -> BundleManifest:
    """Read and check a converted bundle's manifest against the pinned conversion.

    Checks that the runtime files exist, that every listed shard is a complete
    safetensors file, and that engine, revision and dtype match the pinned values.
    Tensor values are not hashed or read.

    Raises:
        InvalidInputError: a runtime file, the manifest or a shard is missing, a
            shard is truncated, the manifest is not valid JSON, or its provenance
            or shard inventory differs from the pinned conversion.
    """
    for name in RUNTIME_FILES:
        if not (model_dir / name).is_file():
            raise InvalidInputError(f"NV-Reason-CT runtime asset missing: {name}")
    manifest_path = model_dir / MANIFEST
    if not manifest_path.is_file():
        raise InvalidInputError(f"MLX-Reason-CT cache manifest missing: {MANIFEST}")
    try:
        payload: object = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise InvalidInputError(f"MLX-Reason-CT cache manifest is not JSON: {error}") from error
    if not isinstance(payload, dict):
        raise InvalidInputError("MLX-Reason-CT cache manifest must be an object")
    manifest = cast(BundleManifest, payload)
    if (
        manifest.get("engine") != ENGINE
        or manifest.get("revision") != REVISION
        or manifest.get("dtype") not in DTYPES
    ):
        raise InvalidInputError("MLX-Reason-CT cache provenance differs from the pinned conversion")
    inventory = cast(object, manifest.get("shards", []))
    if not isinstance(inventory, list | dict):
        raise InvalidInputError("MLX-Reason-CT cache shard inventory must be a list or mapping")
    # The published bundle maps shard names to digests, which are not read; a
    # plain list of names is also accepted. Only the names are checked.
    shards = cast(list[object] | dict[str, object], inventory)
    if len(shards) != len(SHARDS) or any(name not in shards for name in SHARDS):
        raise InvalidInputError("MLX-Reason-CT cache has an invalid shard inventory")
    for name in SHARDS:
        if not (model_dir / "mlx" / name).is_file():
            raise InvalidInputError(f"MLX-Reason-CT cache shard missing: {name}")
        _require_complete_shard(model_dir / "mlx" / name)
    return manifest
