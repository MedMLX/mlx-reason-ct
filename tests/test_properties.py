"""Property-based tests covering kernel invariants, preprocessing, constraints, and publishing."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from stat import S_IMODE
from typing import cast

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mlx_reason_ct import mlx_weights as weights
from mlx_reason_ct._host_types import FloatArray, Ndimage, Tokenizers
from mlx_reason_ct.api import validate_generation_options
from mlx_reason_ct.bf16_gemv import config as gemv_config
from mlx_reason_ct.bf16_gemv import gemv
from mlx_reason_ct.chunk_delta import chunk_delta, source_cumsum
from mlx_reason_ct.constrained import ChoiceConstraint
from mlx_reason_ct.ct_crop import lung_air_bounds, spacing_grid
from mlx_reason_ct.errors import InvalidInputError
from mlx_reason_ct.processor_mlx import chat_template
from mlx_reason_ct.response import restore_outputs_on_failure, write_private_text
from mlx_reason_ct.runtime import import_mlx

mx = import_mlx()
ndimage: Ndimage = cast(Ndimage, import_module("scipy.ndimage"))


# --- 2b647e9 & bf16_gemv non-mod-4 write-race fix ------------------------------------


@settings(max_examples=40, deadline=None)
@given(
    in_size=st.sampled_from([16, 64, 65, 128, 256, 513]),
    out_size=st.integers(min_value=2, max_value=70).filter(lambda n: n % 4 != 0)
    | st.sampled_from([5, 7, 9, 13, 33, 65]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_bf16_gemv_non_mod4_and_barrier_configs_match_float32_matvec(
    in_size: int, out_size: int, seed: int
) -> None:
    """Covers both BN>1 barrier synchronization (2b647e9) and non-mod-4 tail writes."""
    rng = np.random.default_rng(seed)
    x = mx.array(rng.standard_normal((in_size,), dtype=np.float32))
    weight = mx.array(
        (rng.standard_normal((out_size, in_size)) * 0.05).astype(np.float32)
    ).astype(mx.bfloat16)
    expected = cast(
        FloatArray, np.array(mx.reshape(x, (1, 1, in_size)) @ weight.astype(mx.float32).T)
    ).reshape(out_size)
    actual = cast(FloatArray, np.array(gemv(x, weight)))
    np.testing.assert_array_equal(actual, expected)
    bm, bn, sm, sn, tm, tn = gemv_config(in_size, out_size)
    assert bm >= 1 and bn >= 1 and sm >= 1 and sn >= 1 and tm >= 1 and tn >= 1
    assert out_size < 4 or tm == 4


@settings(max_examples=25, deadline=None)
@given(
    in_size=st.integers(min_value=16, max_value=256),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_bf16_gemv_bn8_single_row_boundary(in_size: int, seed: int) -> None:
    """BN=8 single-row projections agree within FP32 accumulation precision."""
    rng = np.random.default_rng(seed)
    x = mx.array(rng.standard_normal((in_size,), dtype=np.float32))
    weight = mx.array((rng.standard_normal((1, in_size)) * 0.05).astype(np.float32)).astype(
        mx.bfloat16
    )
    expected = cast(
        FloatArray, np.array(mx.reshape(x, (1, 1, in_size)) @ weight.astype(mx.float32).T)
    ).reshape(1)
    actual = cast(FloatArray, np.array(gemv(x, weight)))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


# --- 77c8941 (choice tokens) ----------------------------------------------------------


def _write_tag_tokenizer(directory: Path) -> Path:
    path = directory / "tokenizer.json"
    vocab = {
        "a": 0,
        "b": 1,
        "c": 2,
        "<tool_call>": 3,
        "</tool_call>": 4,
        "[EOS]": 5,
    }
    document: dict[str, object] = {
        "version": "1.0",
        "added_tokens": [
            {
                "id": vocab[tok],
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": tok == "[EOS]",
            }
            for tok in ("<tool_call>", "</tool_call>", "[EOS]")
        ],
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    path.write_text(json.dumps(document))
    return path


@settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    body_choices=st.lists(
        st.text(alphabet="abc", min_size=1, max_size=4),
        min_size=1,
        max_size=4,
        unique=True,
    ),
    scores=st.lists(st.floats(min_value=-5.0, max_value=5.0), min_size=6, max_size=6),
)
def test_choice_constraint_accepts_non_special_added_tool_tags(
    body_choices: list[str], scores: list[float]
) -> None:
    """Choices wrapping non-special added tags like <tool_call> round-trip and decode cleanly."""
    pytest.importorskip("llguidance")
    choices = [f"<tool_call>{body}</tool_call>" for body in body_choices]
    with tempfile.TemporaryDirectory() as tmp:
        tok_path = _write_tag_tokenizer(Path(tmp))
        constraint = ChoiceConstraint(tok_path, choices)
        logits = mx.array(scores, dtype=mx.float32)
        emitted: list[int] = []
        eos_ids = (5,)
        for _ in range(32):
            forced = constraint.forced(6, eos_ids)
            emitted.extend(forced)
            if emitted and emitted[-1] in eos_ids:
                break
            emitted.append(constraint.sample(logits, eos_ids))
        assert emitted[-1] == 5
        tokenizers = cast(Tokenizers, import_module("tokenizers"))
        tok = tokenizers.Tokenizer.from_file(str(tok_path))
        decoded = tok.decode(emitted, skip_special_tokens=True)
        assert decoded in choices


# --- 3e61142 (publish / restore) & ff21e4a (private outputs / validation) ---------------


@settings(max_examples=30, deadline=None)
@given(
    states=st.lists(st.sampled_from(["missing", "file", "symlink"]), min_size=3, max_size=3),
    fail_at=st.integers(min_value=0, max_value=2),
    overwrite=st.booleans(),
)
def test_restore_outputs_on_failure_preserves_prior_state(
    states: list[str], fail_at: int, overwrite: bool
) -> None:
    """If publishing fails mid-way, prior files and symlinks are restored and new files unlinked."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        outside = root / "outside.txt"
        outside.write_text("outside-secret", encoding="utf-8")
        names = ("report.txt", "model_response.json", "run.json")
        paths = [root / name for name in names]
        for idx, (path, state) in enumerate(zip(paths, states, strict=True)):
            if state == "file":
                path.write_text(f"old-{idx}", encoding="utf-8")
            elif state == "symlink":
                path.symlink_to(outside)

        with pytest.raises(OSError, match="boom"):
            with restore_outputs_on_failure(paths) as published:
                for idx, path in enumerate(paths):
                    if idx == fail_at:
                        raise OSError("boom")
                    write_private_text(path, f"new-{idx}", overwrite=True)
                    published.append(path)
                    assert S_IMODE(path.stat().st_mode) == 0o600
                    assert not path.is_symlink()

        for idx, (path, state) in enumerate(zip(paths, states, strict=True)):
            if state == "missing":
                assert not path.exists() and not path.is_symlink()
            elif state == "file":
                assert path.read_text(encoding="utf-8") == f"old-{idx}"
            else:
                assert path.is_symlink() and path.resolve() == outside.resolve()
        assert outside.read_text(encoding="utf-8") == "outside-secret"
        del overwrite


@settings(max_examples=25, deadline=None)
@given(payload=st.text(min_size=1, max_size=64))
def test_write_private_text_never_follows_target_symlink(payload: str) -> None:
    """Private output replacement swaps directory entries without opening symlink targets."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        target = root / "victim.txt"
        target.write_text("untouched", encoding="utf-8")
        link = root / "report.txt"
        link.symlink_to(target)
        write_private_text(link, payload, overwrite=True)
        assert target.read_text(encoding="utf-8") == "untouched"
        assert not link.is_symlink()
        assert S_IMODE(link.stat().st_mode) == 0o600


# --- 1c83ec5 (manifest validation) ----------------------------------------------------


def _make_synthetic_bundle(root: Path, *, mapping_inventory: bool) -> Path:
    for name in weights.RUNTIME_FILES:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("stub")
    shard_dir = root / "mlx"
    shard_dir.mkdir()
    for shard in weights.SHARDS:
        (shard_dir / shard).write_bytes(b"0")
    shards_field: object = (
        dict.fromkeys(weights.SHARDS, "unused") if mapping_inventory else list(weights.SHARDS)
    )
    (shard_dir / "manifest.json").write_text(
        json.dumps(
            {
                "engine": weights.ENGINE,
                "revision": weights.REVISION,
                "dtype": "float32",
                "shards": shards_field,
            }
        )
    )
    return root


@settings(max_examples=25, deadline=None)
@given(
    mode=st.sampled_from(
        [
            "missing-manifest",
            "bad-json",
            "non-object",
            "wrong-engine",
            "wrong-revision",
            "wrong-dtype",
            "missing-shard-entry",
            "missing-shard-file",
        ]
    ),
    mapping_inventory=st.booleans(),
    bad_text=st.sampled_from(["{", "[", "123", '"str"', "null"]),
)
def test_read_manifest_rejects_corrupt_or_missing_manifest(
    mode: str, mapping_inventory: bool, bad_text: str
) -> None:
    """Missing, malformed, non-object, or mismatched manifests always raise InvalidInputError."""
    with tempfile.TemporaryDirectory() as tmp:
        bundle = _make_synthetic_bundle(Path(tmp), mapping_inventory=mapping_inventory)
        manifest = weights.read_manifest(bundle)
        assert manifest["revision"] == weights.REVISION
        manifest_path = bundle / weights.MANIFEST
        if mode == "missing-manifest":
            manifest_path.unlink()
        elif mode == "bad-json":
            manifest_path.write_text(bad_text)
        elif mode == "non-object":
            manifest_path.write_text("[1, 2, 3]")
        elif mode == "missing-shard-file":
            (bundle / "mlx" / weights.SHARDS[-1]).unlink()
        else:
            parsed = cast(dict[str, object], json.loads(manifest_path.read_text()))
            if mode == "wrong-engine":
                parsed["engine"] = "other"
            elif mode == "wrong-revision":
                parsed["revision"] = "0" * 40
            elif mode == "wrong-dtype":
                parsed["dtype"] = "bfloat16"
            elif mode == "missing-shard-entry":
                if isinstance(parsed["shards"], list):
                    cast(list[str], parsed["shards"]).pop()
                else:
                    cast(dict[str, str], parsed["shards"]).pop(weights.SHARDS[0])
            manifest_path.write_text(json.dumps(parsed))
        with pytest.raises(InvalidInputError):
            weights.read_manifest(bundle)


# --- 0731a6b (chat template tojson) & ff21e4a (option/kernel validation) --------------


@settings(max_examples=30, deadline=None)
@given(
    keys=st.lists(
        st.text(alphabet="zyxwvutsrqponmlkjihgfedcba", min_size=1, max_size=6),
        min_size=2,
        max_size=5,
        unique=True,
    ),
    desc=st.text(alphabet="abc<>'& üöäß", min_size=1, max_size=20),
)
def test_chat_template_tojson_preserves_key_order_and_raw_chars(
    keys: list[str], desc: str
) -> None:
    """Transformers tojson filter never sorts keys or HTML-escapes <, >, &, '."""
    payload = {key: idx for idx, key in enumerate(keys)}
    payload_obj: dict[str, object] = {"desc": desc, "ordered": payload}
    rendered = chat_template("{{ obj | tojson }}").render(obj=payload_obj)
    assert rendered == json.dumps(payload_obj, ensure_ascii=False)


@settings(max_examples=20, deadline=None)
@given(
    max_tokens=st.integers().filter(lambda n: n < 1 or n > 8192),
    precision=st.text(min_size=0, max_size=12).filter(
        lambda p: p not in {"fast-bf16", "source-bf16"}
    ),
)
def test_validate_generation_options_rejects_invalid_bounds_and_conflicts(
    max_tokens: int, precision: str
) -> None:
    """Request validation rejects invalid token limits, profiles, and conflicting options."""
    with pytest.raises(InvalidInputError):
        validate_generation_options(None, "chest", False, max_tokens, False, "fast-bf16", None)
    with pytest.raises(InvalidInputError):
        validate_generation_options(None, "chest", False, 16, False, precision, None)
    with pytest.raises(InvalidInputError):
        validate_generation_options(
            None, "chest", True, 16, False, "fast-bf16", None, response_choices=["Yes", "No"]
        )


# --- Optimization parity properties (lung_air_bounds, spacing_grid, chunk_delta) ------


def _reference_lung_air_bounds(
    values: np.ndarray, *, spacing: tuple[float, float, float]
) -> tuple[int, int, int] | None:
    body = values > -500
    body_z = np.flatnonzero(body.any(axis=(0, 1)))
    if not len(body_z):
        return None
    air = np.empty(body.shape, dtype=bool)
    for z in range(body.shape[2]):
        air[:, :, z] = ndimage.binary_fill_holes(body[:, :, z]) & ~body[:, :, z]
    labels, count = ndimage.label(air)
    if not count:
        return None
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    candidates = np.flatnonzero(sizes >= 0.1 * sizes.max())
    summaries = [
        (
            int(c),
            int(sizes[c]),
            int(np.where(labels == c)[2].min()),
            int(np.where(labels == c)[2].max()),
        )
        for c in candidates[candidates != 0]
    ]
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
    lung = np.isin(labels, selected)
    zs = np.flatnonzero(lung.any(axis=(0, 1)))
    low = max(int(zs.min()), int(zs.max()) - max(1, int(np.ceil(500 / spacing[2]))) + 1)
    lung[:, :, :low] = False
    zs = np.flatnonzero(lung.any(axis=(0, 1)))
    if not len(zs) or float(lung.sum()) * float(np.prod(spacing)) / 1000 < 250:
        return None
    return int(body_z.min()), int(zs.min()), int(zs.max())


@settings(max_examples=20, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    z_spacing=st.sampled_from([2.0, 5.0, 20.0]),
)
def test_lung_air_bounds_matches_reference_scan(seed: int, z_spacing: float) -> None:
    """find_objects-accelerated lung_air_bounds matches the full-volume reference exactly."""
    rng = np.random.default_rng(seed)
    vol = np.full((24, 24, 36), -1000.0, dtype=np.float32)
    z_start = int(rng.integers(1, 5))
    z_end = int(rng.integers(26, 35))
    vol[2:22, 2:22, z_start:z_end] = 50.0
    for _ in range(int(rng.integers(1, 5))):
        z0 = int(rng.integers(z_start + 1, z_end - 4))
        z1 = int(rng.integers(z0 + 1, min(z_end, z0 + 6)))
        vol[6:18, 6:18, z0:z1] = -900.0
    spacing = (5.0, 5.0, z_spacing)
    assert lung_air_bounds(vol, spacing=spacing) == _reference_lung_air_bounds(
        vol, spacing=spacing
    )


def test_lung_air_bounds_distinguishes_open_and_diagonal_edge_contact() -> None:
    """Only a four-connected path to an axial edge makes air exterior."""
    spacing = (10.0, 10.0, 10.0)
    values = np.full((16, 16, 12), -1000.0, dtype=np.float32)
    assert lung_air_bounds(values, spacing=spacing) is None
    values[:, :, 2:] = 0
    assert lung_air_bounds(values, spacing=spacing) is None
    values[1:10, 1:10, 4:10] = -500
    values[0, 0, 4:10] = -1000
    assert lung_air_bounds(values, spacing=spacing) == (2, 4, 9)
    values[0, 1, 4:10] = -1000
    assert lung_air_bounds(values, spacing=spacing) is None


@settings(max_examples=25, deadline=None)
@given(
    shape=st.tuples(
        st.integers(min_value=8, max_value=64),
        st.integers(min_value=8, max_value=64),
        st.integers(min_value=8, max_value=64),
    ),
    pix=st.tuples(
        st.floats(min_value=0.5, max_value=4.0),
        st.floats(min_value=0.5, max_value=4.0),
        st.floats(min_value=0.5, max_value=4.0),
    ),
)
def test_spacing_grid_outputs_positive_shape_and_target_norms(
    shape: tuple[int, int, int], pix: tuple[float, float, float]
) -> None:
    """spacing_grid returns positive output counts and preserves keep_fraction tolerance."""
    affine = np.diag([-pix[0], -pix[1], pix[2], 1.0])
    out_shape, out_affine = spacing_grid(shape, affine, (2.0, 2.0, 2.0))
    assert all(n >= 1 for n in out_shape)
    norms = np.linalg.norm(out_affine[:3, :3], axis=0)
    for orig, actual in zip(pix, norms, strict=True):
        if 2.0 * 0.9 - 1e-3 <= orig <= 2.0 * 1.1 + 1e-3:
            assert float(actual) == pytest.approx(orig, abs=1e-6)
        else:
            assert float(actual) == pytest.approx(2.0, abs=1e-6)


@settings(max_examples=12, deadline=None)
@given(
    length=st.integers(min_value=2, max_value=140),
    source_bf16=st.booleans(),
    seed=st.integers(min_value=0, max_value=1_000),
)
def test_chunk_delta_continuation_split_property(
    length: int, source_bf16: bool, seed: int
) -> None:
    """Splitting a sequence into prefix+suffix with prior_tokens matches one full call."""
    rng = np.random.default_rng(seed)
    q = mx.array(rng.normal(size=(1, length, 2, 8)).astype(np.float32) * 0.1)
    k = mx.array(rng.normal(size=(1, length, 2, 8)).astype(np.float32) * 0.1)
    v = mx.array(rng.normal(size=(1, length, 4, 6)).astype(np.float32))
    g = mx.array(-rng.uniform(0.001, 0.2, size=(1, length, 4)).astype(np.float32))
    beta = mx.array(rng.uniform(0.1, 0.9, size=(1, length, 4)).astype(np.float32))
    initial = mx.zeros((1, 4, 6, 8), dtype=mx.float32)
    full_out, full_state = chunk_delta(q, k, v, g, beta, initial, source_bfloat16=source_bf16)
    split = length // 2
    p1, s1 = chunk_delta(
        q[:, :split], k[:, :split], v[:, :split], g[:, :split], beta[:, :split],
        initial, source_bfloat16=source_bf16,
    )
    p2, s2 = chunk_delta(
        q[:, split:], k[:, split:], v[:, split:], g[:, split:], beta[:, split:],
        s1, source_bfloat16=source_bf16, prior_tokens=split,
    )
    joined = mx.concatenate([p1, p2], axis=1)
    np.testing.assert_allclose(
        cast(FloatArray, np.array(joined)),
        cast(FloatArray, np.array(full_out)),
        atol=1e-5,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        cast(FloatArray, np.array(s2)),
        cast(FloatArray, np.array(full_state)),
        atol=1e-5,
        rtol=1e-5,
    )
    # Also ensure source_cumsum agrees with np.cumsum on random 64-wide rows.
    row_data = rng.normal(size=(3, 64)).astype(np.float32)
    cs = cast(FloatArray, np.array(source_cumsum(mx.array(row_data))))
    np.testing.assert_allclose(cs, np.cumsum(row_data, axis=-1), rtol=1e-5, atol=1e-5)
    assert cast(Sequence[int], full_out.shape) == (1, length, 4, 6)
