"""A loaded session must encode each CT, and never reuse one CT's state for another."""

import json
import os
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from medmlx_core.typing import MlxRuntime

from mlx_reason_ct import api
from mlx_reason_ct._host_types import Nibabel
from mlx_reason_ct._native_types import Array
from mlx_reason_ct.ct_crop import CTCrop
from mlx_reason_ct.errors import InvalidInputError, InvalidPromptError, ModelExecutionError
from mlx_reason_ct.generation_state import PromptPrefix
from mlx_reason_ct.mlx_model import DecoderCache, NativeModel
from mlx_reason_ct.mlx_weights import SHARDS
from mlx_reason_ct.nifti import load_ct
from mlx_reason_ct.processor_mlx import Processor, VolumePrompt, volume_positions
from mlx_reason_ct.runtime import import_mlx

mx = import_mlx()
nib = cast(Nibabel, import_module("nibabel"))


def write_ct(path: Path, *, changed: bool = False) -> None:
    """Write one of two real CT crops with equal shape for source-change checks."""
    source = Path(
        os.environ.get("MEDMLX_TEST_CT", Path.home() / ".cache/medmlx/test-data/hcc_063_ct.nii.gz")
    )
    if not source.is_file():
        pytest.skip("sourced test CT volume is not available")
    volume = np.asarray(nib.load(str(source)).dataobj, dtype=np.float32)
    start = 105 if changed else 100
    values = volume[start : start + 2, 210:212, 55:57]
    nib.save(nib.Nifti1Image(values, np.eye(4)), path)


class SmallProcessor:
    """Use real NIfTI input with a tiny deterministic tokenizer boundary."""

    def image(self, source: Path, region: str | None) -> tuple[np.ndarray, CTCrop]:
        values, affine = load_ct(source)
        crop = CTCrop(values, affine, affine, affine, values.shape, ((0, 0),) * 3, (0, 0, 0), None)
        return values[None, None], crop

    def prompt(
        self, question: str, enable_thinking: bool, history: Sequence[tuple[str, str]],
        **_tool_context: object,
    ) -> VolumePrompt:
        return VolumePrompt(
            question,
            np.array([[0, 0]]),
            np.zeros((3, 1, 2), dtype=np.int64),
            np.ones((1, 2), dtype=np.int64),
            np.array([[1, 0]]),
            0,
            0,
        )

    def decode(self, tokens: list[int]) -> str:
        return "finding" if 0 in tokens else ""


class SmallModel:
    """Stand in for external weights while exercising the real generation lifecycle."""

    dtype = mx.float32
    eos_ids = (1,)

    def __init__(self) -> None:
        self._steps = 0

    def vision(self, pixels: Array) -> tuple[Array, Array]:
        embeddings = mx.zeros((1, 1, 1))
        return embeddings, embeddings

    def release_vision(self) -> None:
        """Implement the prepared model's release boundary; this fixture owns no visual weights."""

    def restore_vision(self) -> None:
        """Implement the reload boundary; this fixture owns no visual weights."""

    def embed(self, ids: Array) -> Array:
        return mx.zeros((*ids.shape, 1))

    def decode(
        self, embeddings: Array, positions: Array, cache: DecoderCache | None = None,
        *, exact_prefix: bool = False,
    ) -> tuple[Array, DecoderCache]:
        if cache is None:
            cache = DecoderCache()
        if cache.offset == 0:
            self._steps = 0
        cache.offset += embeddings.shape[1]
        return embeddings, cache

    def logits(self, hidden: Array) -> Array:
        self._steps += 1
        return mx.array([[[2.0, 0.0] if self._steps == 1 else [0.0, 2.0]]])


def test_session_encodes_a_rewritten_source_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "ct.nii"
    write_ct(source)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    encoded: list[float] = []

    class EncodingModel(SmallModel):
        def vision(self, pixels: Array) -> tuple[Array, Array]:
            encoded.append(float(np.asarray(pixels).sum()))
            return super().vision(pixels)

    def load_assets(model_dir: Path) -> SmallProcessor:
        return SmallProcessor()

    def load_model(model_dir: Path, *, precision: str, **_kwargs: object) -> EncodingModel:
        return EncodingModel()

    monkeypatch.setattr(api, "_load_assets", load_assets)
    monkeypatch.setattr(api, "_load_model", load_model)
    with api.CTSession(weights_path=model_dir) as session:
        for name in ("first", "unchanged"):
            session.run(
                image_path=source, anatomy_region=None, output_dir=tmp_path / name,
                max_new_tokens=2,
            )
        assert len(encoded) == 1
        original = source.stat()
        write_ct(source, changed=True)
        os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
        changed = source.stat()
        assert (changed.st_ino, changed.st_size, changed.st_mtime_ns) == (
            original.st_ino,
            original.st_size,
            original.st_mtime_ns,
        )
        session.run(
            image_path=source, anatomy_region=None, output_dir=tmp_path / "changed",
            max_new_tokens=2,
        )
    assert len(encoded) == 2 and encoded[0] != encoded[1]


def test_session_streams_the_response_as_decoded_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "ct.nii"
    write_ct(source)

    def load_assets(model_dir: Path) -> SmallProcessor:
        return SmallProcessor()

    def load_model(model_dir: Path, *, precision: str, **_kwargs: object) -> SmallModel:
        return SmallModel()

    monkeypatch.setattr(api, "_load_assets", load_assets)
    monkeypatch.setattr(api, "_load_model", load_model)
    pieces: list[str] = []
    with api.CTSession(weights_path=tmp_path) as session:
        result = session.run(
            image_path=source, anatomy_region=None, output_dir=tmp_path / "out",
            max_new_tokens=2, on_text=pieces.append,
        )
    assert "".join(pieces) == cast(dict[str, object], result["details"])["report"] == "finding"

    # A character split across tokens is delivered once, when its last byte arrives.
    pieces.clear()

    def decode(tokens: list[int]) -> str:
        return bytes(tokens).decode(errors="replace")

    on_token = api.text_stream(decode, pieces.append)
    for byte in "né 肝".encode():
        on_token(byte)
    assert pieces == ["n", "é", " ", "肝"]


@pytest.mark.parametrize("preexisting", [False, True])
def test_session_restores_report_set_when_run_record_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preexisting: bool
) -> None:
    source = tmp_path / "ct.nii"
    write_ct(source)
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    def load_assets(model_dir: Path) -> SmallProcessor:
        return SmallProcessor()

    def load_model(model_dir: Path, *, precision: str, **_kwargs: object) -> SmallModel:
        return SmallModel()

    monkeypatch.setattr(api, "_load_assets", load_assets)
    monkeypatch.setattr(api, "_load_model", load_model)
    output_dir = tmp_path / "report"
    paths = tuple(output_dir / name for name in ("report.txt", "model_response.json", "run.json"))
    if preexisting:
        output_dir.mkdir()
        for path in paths:
            path.write_bytes(b"old output")

    real_write = api.write_private_file

    def fail_run(path: Path, content: str) -> None:
        if path.name.endswith("-run.json"):
            raise OSError("injected run record failure")
        real_write(path, content)

    monkeypatch.setattr(api, "write_private_file", fail_run)
    with (
        api.CTSession(weights_path=model_dir) as session,
        pytest.raises(OSError, match="injected run record failure"),
    ):
        session.run(
            image_path=source, anatomy_region=None, output_dir=output_dir, max_new_tokens=2,
            overwrite=True,
        )

    for path in paths:
        if preexisting:
            assert path.read_bytes() == b"old output"
        else:
            assert not path.exists()


def test_session_keeps_failed_run_records_for_incomplete_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "ct.nii"
    write_ct(source)
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    def load_assets(model_dir: Path) -> SmallProcessor:
        return SmallProcessor()

    def load_model(model_dir: Path, *, precision: str, **_kwargs: object) -> SmallModel:
        return SmallModel()

    monkeypatch.setattr(api, "_load_assets", load_assets)
    monkeypatch.setattr(api, "_load_model", load_model)
    output_dir = tmp_path / "report"
    with (
        api.CTSession(weights_path=model_dir) as session,
        pytest.raises(ModelExecutionError, match="incomplete response"),
    ):
        session.run(image_path=source, anatomy_region=None, output_dir=output_dir, max_new_tokens=1)

    assert (output_dir / "report.txt").read_text(encoding="utf-8") == "finding\n"
    assert (output_dir / "model_response.json").is_file()
    assert json.loads((output_dir / "run.json").read_text(encoding="utf-8"))["status"] == "failed"


def test_session_does_not_publish_a_report_if_source_changes_during_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "ct.nii"
    write_ct(source)
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    class MutatingModel(SmallModel):
        def logits(self, hidden: Array) -> Array:
            if self._steps == 0:
                write_ct(source, changed=True)
            return super().logits(hidden)

    def load_assets(model_dir: Path) -> SmallProcessor:
        return SmallProcessor()

    def load_model(model_dir: Path, *, precision: str, **_kwargs: object) -> MutatingModel:
        return MutatingModel()

    monkeypatch.setattr(api, "_load_assets", load_assets)
    monkeypatch.setattr(api, "_load_model", load_model)
    output_dir = tmp_path / "report"
    with (
        api.CTSession(weights_path=model_dir) as session,
        pytest.raises(InvalidInputError, match="CT file changed"),
    ):
        session.run(image_path=source, anatomy_region=None, output_dir=output_dir, max_new_tokens=2)
    assert not (output_dir / "run.json").exists()


@pytest.mark.parametrize("choice", ["a", "before</think>after", "a<answer></answer>"])
def test_constrained_report_preserves_the_literal_selected_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, choice: str
) -> None:
    """Exercise the actual tokenizer, grammar, preprocessing and report writer."""
    pytest.importorskip("llguidance")
    source = tmp_path / "ct.nii"
    write_ct(source)
    model_dir = tmp_path / "model"
    (model_dir / "mlx").mkdir(parents=True)
    for name in SHARDS:
        (model_dir / "mlx" / name).touch()
    for name in ("config.json", "generation_config.json"):
        (model_dir / name).write_text("{}")
    (model_dir / "image_processor_3d").mkdir()
    (model_dir / "image_processor_3d/preprocessor_config.json").write_text(
        json.dumps(
            {"final_grid_size": [24, 24, 24], "spatial_size": [192, 192, 192], "pixdim": [2, 2, 2]}
        )
    )
    (model_dir / "chat_template.jinja").write_text("<|image_pad|>")
    vocab = {character: index for index, character in enumerate(sorted(set(choice)))}
    vocab["[EOS]"] = len(vocab)
    vocab["<|image_pad|>"] = len(vocab)
    (model_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "added_tokens": [
                    {
                        "id": index,
                        "content": content,
                        "single_word": False,
                        "lstrip": False,
                        "rstrip": False,
                        "normalized": False,
                        "special": True,
                    }
                    for content in ("[EOS]", "<|image_pad|>")
                    for index in (vocab[content],)
                ],
                "decoder": {
                    "type": "ByteLevel",
                    "add_prefix_space": True,
                    "trim_offsets": True,
                    "use_regex": True,
                },
                "model": {"type": "BPE", "vocab": vocab, "merges": []},
            }
        )
    )

    class ChoiceModel(SmallModel):
        eos_ids = (vocab["[EOS]"],)

        def vision(self, pixels: Array) -> tuple[Array, Array]:
            embeddings = mx.zeros((1, 13824, 1))
            return embeddings, embeddings

        def logits(self, hidden: Array) -> Array:
            ids = [vocab[character] for character in choice] + list(self.eos_ids)
            target = ids[self._steps]
            self._steps += 1
            result = mx.full((1, 1, len(vocab)), -100.0)
            result[..., target] = 100.0
            return result

    def load_model(model_dir: Path, *, precision: str, **_kwargs: object) -> ChoiceModel:
        return ChoiceModel()

    monkeypatch.setattr(api, "_load_model", load_model)
    output_dir = tmp_path / "report"
    result = api.write_report(
        source,
        output_dir,
        model_dir=model_dir,
        anatomy_region=None,
        response_choices=[choice],
        max_new_tokens=len(choice) + 1,
    )
    assert result["status"] == "succeeded"
    assert (output_dir / "report.txt").read_text() == choice + "\n"
    response = json.loads((output_dir / "model_response.json").read_text())
    assert response["report"] == choice


class RunningModel:
    """A decoder stand-in whose every output depends on all earlier tokens and positions."""

    eos_ids = (0,)

    def embed(self, ids: Array) -> Array:
        return mx.array(np.asarray(ids, dtype=np.float32)[..., None])

    def decode(
        self, embeddings: Array, positions: Array, cache: DecoderCache | None = None,
        *, exact_prefix: bool = False,
    ) -> tuple[Array, DecoderCache]:
        if cache is None:
            cache = DecoderCache()
        carried = np.zeros((1, 1))
        if cache.layers[0]:
            carried = np.asarray(cache.layers[0]["sum"], dtype=np.float64)
        values = np.asarray(embeddings, dtype=np.float64)[..., 0] * (
            np.asarray(positions, dtype=np.float64)[0] + 1
        )
        running = carried + np.cumsum(values, axis=1)
        cache.layers[0]["sum"] = mx.array(running[:, -1:].astype(np.float32))
        cache.offset += embeddings.shape[1]
        return mx.array(running[..., None].astype(np.float32)), cache

    def logits(self, hidden: Array) -> Array:
        scores = np.zeros((1, 1, 8), dtype=np.float32)
        scores[0, 0, int(np.asarray(hidden)[0, -1, 0]) % 8] = 1.0
        return mx.array(scores)


def ct_prompt(before: list[int], after: list[int]) -> VolumePrompt:
    """Text tokens around one 17-cubed CT placeholder run (token 9)."""
    ids = np.array(before + [9] * 4913 + after, dtype=np.int64)
    positions, delta, start = volume_positions(ids, 9, (17, 17, 17))
    return VolumePrompt(
        "", ids[None], positions, np.ones_like(ids)[None], (ids == 9).astype(np.int64)[None],
        delta, start,
    )


@pytest.mark.parametrize(("chunk_size", "biased"), [(256, False), (0, True)])
def test_exact_prefix_preserves_attention_and_cache(
    chunk_size: int, biased: bool, bare_native_model: Callable[..., NativeModel]
) -> None:
    """A short continuation must preserve every K/V and the question's attention output."""
    model = bare_native_model()
    model.text_inv_freq = mx.array(np.linspace(1, 0.001, 32, dtype=np.float32))
    rng = np.random.default_rng(1941)

    def weight(*shape: int) -> Array:
        values = rng.standard_normal(shape, dtype=np.float32) * 0.02
        return mx.array(values).astype(mx.bfloat16)

    model.weights = {
        "a.q_proj.weight": weight(8192, 2560),
        "a.k_proj.weight": weight(1024, 2560),
        "a.v_proj.weight": weight(1024, 2560),
        "a.o_proj.weight": weight(2560, 4096),
        "a.q_norm.weight": weight(256),
        "a.k_norm.weight": weight(256),
    }
    if biased:
        model.weights["a.v_proj.bias"] = weight(1024)
    split, length = 2816, 3073
    x = mx.array(rng.standard_normal((1, length, 2560), dtype=np.float32))
    positions = mx.broadcast_to(mx.arange(length), (3, 1, length))
    whole: dict[str, Array] = {}
    expected = model.full_attention(x, "a", positions, whole, chunk_size=chunk_size)
    saved: dict[str, Array] = {}
    model.full_attention(
        x[:, :split], "a", positions[:, :, :split], saved, cache_offset=0,
        chunk_size=chunk_size, exact_prefix=True,
    )
    assert saved["v"].dtype == (mx.float32 if biased else mx.bfloat16)
    actual = model.full_attention(
        x[:, split:], "a", positions[:, :, split:], saved, cache_offset=split,
        chunk_size=chunk_size, exact_prefix=True,
    )
    for left, right in ((expected[:, split:], actual), (whole["k"], saved["k"]),
                        (whole["v"], saved["v"])):
        assert left.dtype == right.dtype == mx.float32
        np.testing.assert_array_equal(
            np.asarray(left).view(np.uint32), np.asarray(right).view(np.uint32)
        )


@pytest.mark.parametrize("fast", [False, True])
def test_kept_prefill_serves_only_prompts_that_start_with_its_tokens(fast: bool) -> None:
    """A later question must decode as if its whole prompt had been prefilled."""
    embeddings = mx.array(np.full((1, 4913, 1), 3.0, dtype=np.float32))
    prefix = PromptPrefix(fast=fast)
    prompts = [
        ct_prompt([1, 2, 3], [4, 5, 6]),
        ct_prompt([1, 2, 3], [6, 5, 4, 3]),
        # Another tool block changes the tokens before the CT.
        ct_prompt([2, 2, 3], [4, 5, 6]),
        ct_prompt([2, 2, 3], [7, 7]),
    ]
    reused: list[object] = []
    for inputs in prompts:
        whole, _ = api.generate(RunningModel(), inputs, embeddings, max_new_tokens=6)
        tokens, metrics = api.generate(
            RunningModel(), inputs, embeddings, max_new_tokens=6, prefix=prefix
        )
        assert tokens == whole
        reused.append(metrics["reused_prefix_tokens"])
    assert reused[0] == 0 and reused[2] == 0
    assert reused[1] == reused[3] and cast(int, reused[1]) > 0


def test_session_answers_each_ct_from_its_own_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every CT shares the prompt tokens, so a kept prefill must never serve another CT."""
    first, second = tmp_path / "first.nii", tmp_path / "second.nii"
    for path in (first, second):
        path.write_bytes(b"read by the stand-in processor only")
    level = {first: 3.0, second: 5.0}
    inputs = ct_prompt([1, 2, 3], [4, 5, 6])
    calls: list[str] = []

    class TwoCTProcessor(SmallProcessor):
        def image(self, source: Path, region: str | None) -> tuple[np.ndarray, CTCrop]:
            values = np.full((1, 1, 1), level[source], dtype=np.float32)
            crop = CTCrop(values, np.eye(4), np.eye(4), np.eye(4), (1, 1, 1), ((0, 0),) * 3,
                          (0, 0, 0), None)
            return values[None, None], crop

        def prompt(
            self, question: str, enable_thinking: bool, history: Sequence[tuple[str, str]],
            **_tool_context: object,
        ) -> VolumePrompt:
            return inputs

    class TwoCTModel(RunningModel):
        """Encode a CT as its level; answer from the state, then end."""

        dtype = mx.float32
        generating = False

        def vision(self, pixels: Array) -> tuple[Array, Array]:
            calls.append("vision")
            embeddings = mx.full((1, 4913, 1), float(np.asarray(pixels).reshape(-1)[0]))
            return embeddings, embeddings

        def release_vision(self) -> None:
            calls.append("release")

        def restore_vision(self) -> None:
            calls.append("restore")

        def decode(
            self, embeddings: Array, positions: Array, cache: DecoderCache | None = None,
            *, exact_prefix: bool = False,
        ) -> tuple[Array, DecoderCache]:
            self.generating = embeddings.shape[1] == 1
            return super().decode(embeddings, positions, cache, exact_prefix=exact_prefix)

        def logits(self, hidden: Array) -> Array:
            # Eleven answers: the 4,608-token kept prefill's position sum is a multiple of 7.
            scores = np.zeros((1, 1, 12), dtype=np.float32)
            scores[0, 0, 0 if self.generating else 1 + int(np.asarray(hidden)[0, -1, 0]) % 11] = 1
            return mx.array(scores)

    def one_shot(source: Path) -> list[int]:
        embeddings = mx.full((1, 4913, 1), level[source])
        return api.generate(TwoCTModel(), inputs, embeddings, max_new_tokens=4)[0]

    def load_assets(model_dir: Path) -> TwoCTProcessor:
        return TwoCTProcessor()

    def load_model(model_dir: Path, *, precision: str, **_kwargs: object) -> TwoCTModel:
        return TwoCTModel()

    monkeypatch.setattr(api, "_load_assets", load_assets)
    monkeypatch.setattr(api, "_load_model", load_model)
    assert one_shot(first) != one_shot(second)
    with api.CTSession(weights_path=tmp_path) as session:
        for index, source in enumerate((first, second, first, first)):
            details = cast(
                dict[str, object],
                session.run(
                    image_path=source, anatomy_region=None, output_dir=tmp_path / str(index),
                    max_new_tokens=4,
                )["details"],
            )
            generation = cast(dict[str, object], details["generation"])
            assert details["generated_token_ids"] == one_shot(source)
            assert (generation["reused_prefix_tokens"] == 0) == (index < 3)
    assert calls == ["vision", "release"] + ["restore", "vision", "release"] * 2


@pytest.mark.parametrize("caller_limit", [512 << 20, 4 << 30], ids=["below_2gib", "above_2gib"])
def test_generation_bounds_and_restores_caller_cache_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caller_limit: int
) -> None:
    """Respect a lower caller cache limit, cap larger caches, and restore on exit or failure."""
    source = tmp_path / "ct.nii"
    write_ct(source)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    observed_limits: list[int] = []

    class RecordingModel(SmallModel):
        def __init__(self, *, fail: bool) -> None:
            super().__init__()
            self._fail = fail

        def vision(self, pixels: Array) -> tuple[Array, Array]:
            limit = mx.set_cache_limit(caller_limit)
            mx.set_cache_limit(limit)
            observed_limits.append(limit)
            if self._fail:
                raise ModelExecutionError("injected vision failure")
            return super().vision(pixels)

    fail_flag = {"value": False}

    def load_assets(model_dir: Path) -> SmallProcessor:
        return SmallProcessor()

    def load_model(model_dir: Path, *, precision: str, **_kwargs: object) -> RecordingModel:
        return RecordingModel(fail=fail_flag["value"])

    monkeypatch.setattr(api, "_load_assets", load_assets)
    monkeypatch.setattr(api, "_load_model", load_model)
    previous = mx.set_cache_limit(caller_limit)
    try:
        api.write_report(
            source, tmp_path / "out_ok", model_dir=model_dir, anatomy_region=None, max_new_tokens=2
        )
        assert mx.set_cache_limit(caller_limit) == caller_limit
        fail_flag["value"] = True
        with (
            api.CTSession(weights_path=model_dir) as sess,
            pytest.raises(ModelExecutionError, match="injected vision failure"),
        ):
            sess.run(
                image_path=source, anatomy_region=None, output_dir=tmp_path / "out_fail",
                max_new_tokens=2,
            )
        assert mx.set_cache_limit(caller_limit) == caller_limit
        assert len(observed_limits) == 2
        expected_cap = min(caller_limit, 2 << 30)
        assert all(limit == expected_cap for limit in observed_limits)
    finally:
        mx.set_cache_limit(previous)


def test_text_stream_recovers_when_prefix_changes_and_streams_processor_tokens(
    tmp_path: Path,
) -> None:
    emitted: list[str] = []
    outputs = iter(["ab", "ac", "ac\ufffd", "acd"])
    callback = api.text_stream(lambda _tokens: next(outputs), emitted.append)
    for token in (1, 2, 3, 4):
        callback(token)
    assert emitted == ["ab", "c", "d"]

    model_dir = tmp_path / "model"
    (model_dir / "image_processor_3d").mkdir(parents=True)
    (model_dir / "image_processor_3d/preprocessor_config.json").write_text(
        json.dumps(
            {"final_grid_size": [24, 24, 24], "spatial_size": [192, 192, 192], "pixdim": [2, 2, 2]}
        )
    )
    (model_dir / "chat_template.jinja").write_text("<|image_pad|>")
    (model_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "added_tokens": [
                    {
                        "id": 2,
                        "content": "<|image_pad|>",
                        "single_word": False,
                        "lstrip": False,
                        "rstrip": False,
                        "normalized": False,
                        "special": True,
                    }
                ],
                "decoder": {
                    "type": "ByteLevel",
                    "add_prefix_space": True,
                    "trim_offsets": True,
                    "use_regex": True,
                },
                "model": {
                    "type": "BPE",
                    "vocab": {"a": 0, "b": 1, "<|image_pad|>": 2},
                    "merges": [],
                },
            }
        )
    )
    processor = Processor(model_dir)
    pieces: list[str] = []
    stream_cb = api.text_stream(processor.decode, pieces.append)
    stream_cb(0)
    stream_cb(1)
    assert "".join(pieces) == "ab"


def test_generate_stops_feeding_after_eos_and_synchronizes_on_callback_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class TrackingModel(SmallModel):
        def __init__(self) -> None:
            super().__init__()
            self.decode_shapes: list[tuple[int, ...]] = []

        def decode(
            self,
            embeddings: Array,
            positions: Array,
            cache: DecoderCache | None = None,
            *,
            exact_prefix: bool = False,
        ) -> tuple[Array, DecoderCache]:
            self.decode_shapes.append(tuple(embeddings.shape))
            return super().decode(embeddings, positions, cache, exact_prefix=exact_prefix)

    inputs = VolumePrompt(
        "q",
        np.array([[0, 0]]),
        np.zeros((3, 1, 2), dtype=np.int64),
        np.ones((1, 2), dtype=np.int64),
        np.array([[1, 0]]),
        0,
        0,
    )
    model = TrackingModel()
    tokens, _ = api.generate(model, inputs, mx.zeros((1, 1, 1)), max_new_tokens=5)
    assert tokens == [0, 1]
    assert model.decode_shapes == [(1, 2, 1), (1, 1, 1)]

    sync_calls = 0
    real_sync = mx.synchronize

    def tracked_sync() -> None:
        nonlocal sync_calls
        sync_calls += 1
        real_sync()

    monkeypatch.setattr(mx, "synchronize", tracked_sync)

    def raise_on_token(_token: int) -> None:
        raise RuntimeError("stream closed")

    with pytest.raises(RuntimeError, match="stream closed"):
        api.generate(
            SmallModel(),
            inputs,
            mx.zeros((1, 1, 1)),
            max_new_tokens=5,
            on_token=raise_on_token,
        )
    assert sync_calls >= 1


def test_validate_generation_options_rejects_image_pad_injection() -> None:
    with pytest.raises(InvalidPromptError, match="CT image marker"):
        api.validate_generation_options(
            "prefix <|image_pad|> suffix", None, False, 16, False, "fast-bf16", None
        )
    with pytest.raises(InvalidPromptError, match="CT image marker"):
        api.validate_generation_options(
            "ok",
            None,
            False,
            16,
            False,
            "fast-bf16",
            [("prior", "answer <|image_pad|>")],
        )
    sample_tools: list[dict[str, object]] = [
        {
            "type": "function",
            "function": {
                "name": "ping",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    with pytest.raises(InvalidPromptError, match="CT image marker"):
        api.validate_generation_options(
            "ok",
            None,
            False,
            16,
            False,
            "fast-bf16",
            None,
            tools=cast(Sequence[dict[str, str]], sample_tools),
            tool_history=[
                {"role": "assistant", "content": "<|image_pad|>"},
                {"role": "tool", "content": "{}"},
            ],
        )
    with pytest.raises(InvalidPromptError, match="CT image marker"):
        api.validate_generation_options(
            "ok",
            None,
            False,
            16,
            False,
            "fast-bf16",
            None,
            tools=cast(Sequence[dict[str, str]], sample_tools),
            tool_history=[
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=ping>\n</function>\n</tool_call>",
                },
                {"role": "tool", "content": "<|image_pad|>"},
            ],
        )


class _FakeCacheMx:
    """Records cache-limit calls without a GPU."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.calls: list[int] = []

    def set_cache_limit(self, value: int) -> int:
        previous, self.limit = self.limit, value
        self.calls.append(value)
        return previous


@pytest.mark.parametrize(
    ("setting", "caller", "inside"),
    [
        (None, 8 << 30, 2 << 30),
        ("256", 8 << 30, 256 << 20),
        (" 4096 ", 1 << 30, 1 << 30),
        ("0", 8 << 30, 0),
        ("OFF", 8 << 30, 8 << 30),
        ("unlimited", 1 << 30, 1 << 30),
    ],
)
def test_cache_limit_override_is_lower_only_and_restored(
    monkeypatch: pytest.MonkeyPatch, setting: str | None, caller: int, inside: int
) -> None:
    """MEDMLX_MLX_CACHE_LIMIT_MB replaces the default cap but never raises a caller limit."""
    if setting is None:
        monkeypatch.delenv("MEDMLX_MLX_CACHE_LIMIT_MB", raising=False)
    else:
        monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", setting)
    fake = _FakeCacheMx(caller)
    with api._bounded_cache_limit(cast(MlxRuntime, fake)):  # pyright: ignore[reportPrivateUsage]
        assert fake.limit == inside
    assert fake.limit == caller


@pytest.mark.parametrize("setting", ["-1", "1.5", "abc", "١٢"])
def test_cache_limit_override_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", setting)
    fake = _FakeCacheMx(1 << 30)
    with (
        pytest.raises(InvalidInputError, match="MEDMLX_MLX_CACHE_LIMIT_MB"),
        api._bounded_cache_limit(cast(MlxRuntime, fake)),  # pyright: ignore[reportPrivateUsage]
    ):
        pass
    assert fake.calls == []
