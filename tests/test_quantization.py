"""Opt-in 8-bit/4-bit decoder quantization and BF16 KV cache tests on synthetic weights."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pytest

from mlx_reason_ct._native_types import Array
from mlx_reason_ct.errors import InvalidInputError
from mlx_reason_ct.mlx_model import NativeModel, QuantizeMode
from mlx_reason_ct.mlx_weights import SHARDS
from mlx_reason_ct.runtime import import_mlx

mx = import_mlx()


def _synthetic_decoder_model(
    *,
    quantize: QuantizeMode = "none",
    kv_cache_dtype: str = "float32",
    seed: int = 2026,
    mlp_dim: int = 256,
) -> NativeModel:
    """Build a lightweight synthetic NativeModel with 1 linear + 1 full layer + vision/embed."""
    rng = np.random.default_rng(seed)

    def bf16(*shape: int, scale: float = 0.02) -> Array:
        return mx.array(rng.standard_normal(shape, dtype=np.float32) * scale).astype(mx.bfloat16)

    model = object.__new__(NativeModel)
    model.precision = "bfloat16_matmul"
    model.dtype = mx.bfloat16
    model.accumulate_float32 = True
    model.ffn_output_policy = "bounded"
    model.quantize = "none"
    model.quantize_bits = None
    model.quantize_group_size = 64
    model.kv_cache_dtype = mx.bfloat16 if kv_cache_dtype == "bfloat16" else mx.float32
    model.text_inv_freq = mx.array(np.linspace(1.0, 0.001, 32, dtype=np.float32))
    model.quantized_layers = {}
    lin = "model.language_model.layers.0"
    full = "model.language_model.layers.3"
    model.weights = {
        # Vision & embedding tensors must remain untouched by decoder quantization.
        "model.vision3d.sub_vision.eva.blocks.0.attn.q_proj.weight": bf16(128, 128),
        "model.language_model.embed_tokens.weight": bf16(128, 2560),
        "model.language_model.norm.weight": bf16(2560, scale=0.01),
        # Layer 0: gated-delta linear attention + MLP.
        f"{lin}.input_layernorm.weight": bf16(2560, scale=0.01),
        f"{lin}.post_attention_layernorm.weight": bf16(2560, scale=0.01),
        f"{lin}.linear_attn.in_proj_qkv.weight": bf16(8192, 2560),
        f"{lin}.linear_attn.in_proj_z.weight": bf16(4096, 2560),
        f"{lin}.linear_attn.in_proj_a.weight": bf16(32, 2560),
        f"{lin}.linear_attn.in_proj_b.weight": bf16(32, 2560),
        f"{lin}.linear_attn.conv1d.weight": bf16(8192, 1, 4),
        f"{lin}.linear_attn.dt_bias": bf16(32, scale=0.1),
        f"{lin}.linear_attn.A_log": bf16(32, scale=0.1),
        f"{lin}.linear_attn.norm.weight": bf16(128, scale=0.01),
        f"{lin}.linear_attn.out_proj.weight": bf16(2560, 4096),
        f"{lin}.mlp.gate_proj.weight": bf16(mlp_dim, 2560),
        f"{lin}.mlp.up_proj.weight": bf16(mlp_dim, 2560),
        f"{lin}.mlp.down_proj.weight": bf16(2560, mlp_dim),
        # Layer 3: full gated attention + MLP.
        f"{full}.input_layernorm.weight": bf16(2560, scale=0.01),
        f"{full}.post_attention_layernorm.weight": bf16(2560, scale=0.01),
        f"{full}.self_attn.q_proj.weight": bf16(8192, 2560),
        f"{full}.self_attn.k_proj.weight": bf16(1024, 2560),
        f"{full}.self_attn.v_proj.weight": bf16(1024, 2560),
        f"{full}.self_attn.o_proj.weight": bf16(2560, 4096),
        f"{full}.self_attn.q_norm.weight": bf16(256, scale=0.01),
        f"{full}.self_attn.k_norm.weight": bf16(256, scale=0.01),
        f"{full}.mlp.gate_proj.weight": bf16(mlp_dim, 2560),
        f"{full}.mlp.up_proj.weight": bf16(mlp_dim, 2560),
        f"{full}.mlp.down_proj.weight": bf16(2560, mlp_dim),
    }
    mx.eval(*model.weights.values())
    if quantize != "none":
        bits = 8 if quantize == "8bit" else 4
        converted = model.quantize_decoder_weights(bits=bits)
        assert converted == 13
    return model


def _forward_two_layers(
    model: NativeModel,
    x_prefill: Array,
    x_step: Array,
    pos_prefill: Array,
    pos_step: Array,
) -> tuple[Array, Array, dict[str, Array]]:
    """Run one prefill plus one autoregressive step across linear + full attention + MLP."""
    lin_state: dict[str, Array] = {}
    full_state: dict[str, Array] = {}
    lin = "model.language_model.layers.0"
    full = "model.language_model.layers.3"

    def run_pass(x: Array, positions: Array, *, offset: int) -> Array:
        h = model.rms(x, f"{lin}.input_layernorm")
        x = x + model.linear_attention(h, f"{lin}.linear_attn", lin_state, prior_tokens=offset)
        h = model.rms(x, f"{lin}.post_attention_layernorm")
        x = x + model.linear(
            model.silu(model.linear(h, f"{lin}.mlp.gate_proj"))
            * model.linear(h, f"{lin}.mlp.up_proj"),
            f"{lin}.mlp.down_proj",
        )
        h = model.rms(x, f"{full}.input_layernorm")
        x = x + model.full_attention(
            h,
            f"{full}.self_attn",
            positions,
            full_state,
            cache_offset=offset,
            chunk_size=256,
        )
        h = model.rms(x, f"{full}.post_attention_layernorm")
        x = x + model.linear(
            model.silu(model.linear(h, f"{full}.mlp.gate_proj"))
            * model.linear(h, f"{full}.mlp.up_proj"),
            f"{full}.mlp.down_proj",
        )
        return model.rms(x, "model.language_model.norm")

    out_pre = run_pass(x_prefill, pos_prefill, offset=0)
    out_step = run_pass(x_step, pos_step, offset=x_prefill.shape[1])
    mx.eval(out_pre, out_step, *full_state.values(), *lin_state.values())
    return out_pre, out_step, full_state


def _cosine(a: Array, b: Array) -> float:
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom else 0.0


def test_decoder_quantization_preserves_numerics_and_reduces_memory() -> None:
    """8-bit and 4-bit quantization shrink decoder weight/peak memory with finite close outputs."""
    rng = np.random.default_rng(7)
    x_prefill = mx.array(rng.standard_normal((1, 16, 2560), dtype=np.float32))
    x_step = mx.array(rng.standard_normal((1, 1, 2560), dtype=np.float32))
    pos_prefill = mx.broadcast_to(mx.arange(16), (3, 1, 16))
    pos_step = mx.full((3, 1, 1), 16, dtype=mx.int64)
    mx.eval(x_prefill, x_step, pos_prefill, pos_step)

    weight_bytes: dict[str, int] = {}
    peak_bytes: dict[str, int] = {}
    outputs: dict[str, tuple[Array, Array]] = {}

    configs: tuple[tuple[QuantizeMode, str], ...] = (
        ("none", "float32"),
        ("8bit", "bfloat16"),
        ("4bit", "bfloat16"),
    )
    for mode, kv_dtype in configs:
        gc.collect()
        mx.clear_cache()
        model = _synthetic_decoder_model(
            quantize=mode, kv_cache_dtype=kv_dtype, seed=2026
        )
        # Vision weights, embeddings, norms, conv1d, and recurrent decay gates stay unquantized.
        assert "model.vision3d.sub_vision.eva.blocks.0.attn.q_proj.weight" in model.weights
        assert "model.language_model.embed_tokens.weight" in model.weights
        assert "model.language_model.layers.0.linear_attn.in_proj_a.weight" in model.weights
        assert "model.language_model.layers.0.linear_attn.in_proj_b.weight" in model.weights
        assert "model.language_model.layers.0.linear_attn.conv1d.weight" in model.weights
        if mode != "none":
            qkv_key = "model.language_model.layers.0.linear_attn.in_proj_qkv"
            assert qkv_key in model.quantized_layers
            assert f"{qkv_key}.weight" not in model.weights
            assert "model.language_model.layers.3.self_attn.q_proj" in model.quantized_layers

        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        out_pre, out_step, full_state = _forward_two_layers(
            model, x_prefill, x_step, pos_prefill, pos_step
        )
        assert out_pre.shape == (1, 16, 2560)
        assert out_step.shape == (1, 1, 2560)
        assert bool(mx.all(mx.isfinite(out_pre)).item())
        assert bool(mx.all(mx.isfinite(out_step)).item())
        expected_kv_dtype = mx.float32 if kv_dtype == "float32" else mx.bfloat16
        assert full_state["k"].dtype == expected_kv_dtype
        assert full_state["v"].dtype == expected_kv_dtype

        weight_bytes[mode] = model.weight_nbytes()
        peak_bytes[mode] = int(mx.get_peak_memory())
        outputs[mode] = (out_pre, out_step)
        del model, full_state

    assert weight_bytes["4bit"] < weight_bytes["8bit"] < weight_bytes["none"]
    # 4-bit decoder weights should be well under 35% of BF16; 8-bit under 60%.
    assert weight_bytes["4bit"] < weight_bytes["none"] * 0.35
    assert weight_bytes["8bit"] < weight_bytes["none"] * 0.60
    assert peak_bytes["4bit"] < peak_bytes["8bit"] < peak_bytes["none"]

    # Quantized outputs should remain closely aligned with unquantized BF16 reference.
    assert _cosine(outputs["none"][0], outputs["8bit"][0]) > 0.995
    assert _cosine(outputs["none"][1], outputs["8bit"][1]) > 0.995
    assert _cosine(outputs["none"][0], outputs["4bit"][0]) > 0.95
    assert _cosine(outputs["none"][1], outputs["4bit"][1]) > 0.95


def test_bf16_kv_cache_halves_kv_bytes_and_matches_fp32_attention() -> None:
    """Under fast-bf16, kv_cache_dtype='bfloat16' halves KV memory while staying close to FP32."""
    rng = np.random.default_rng(11)
    x_prefill = mx.array(rng.standard_normal((1, 8, 2560), dtype=np.float32))
    x_step = mx.array(rng.standard_normal((1, 1, 2560), dtype=np.float32))
    pos_prefill = mx.broadcast_to(mx.arange(8), (3, 1, 8))
    pos_step = mx.full((3, 1, 1), 8, dtype=mx.int64)

    fp32_model = _synthetic_decoder_model(quantize="none", kv_cache_dtype="float32", seed=123)
    bf16_model = _synthetic_decoder_model(quantize="none", kv_cache_dtype="bfloat16", seed=123)

    fp32_pre, fp32_step, fp32_state = _forward_two_layers(
        fp32_model, x_prefill, x_step, pos_prefill, pos_step
    )
    bf16_pre, bf16_step, bf16_state = _forward_two_layers(
        bf16_model, x_prefill, x_step, pos_prefill, pos_step
    )

    assert fp32_state["k"].dtype == mx.float32
    assert bf16_state["k"].dtype == mx.bfloat16
    assert int(bf16_state["k"].nbytes) * 2 == int(fp32_state["k"].nbytes)
    assert int(bf16_state["v"].nbytes) * 2 == int(fp32_state["v"].nbytes)
    assert _cosine(fp32_pre, bf16_pre) > 0.9999
    assert _cosine(fp32_step, bf16_step) > 0.9999


def test_native_model_loads_and_quantizes_fp32_safetensors_shards(tmp_path: Path) -> None:
    """NativeModel(quantize=...) quantizes eligible decoder shards on load and sets BF16 KV."""
    shard_dir = tmp_path / "mlx"
    shard_dir.mkdir()
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [1]}))
    rng = np.random.default_rng(5)
    for shard in SHARDS:
        if shard.startswith("layer_") and int(shard[6:8]) < 4:
            idx = int(shard[6:8])
            tensors = {
                f"model.language_model.layers.{idx}.mlp.gate_proj.weight": mx.array(
                    rng.standard_normal((1024, 1024), dtype=np.float32)
                ),
                f"model.language_model.layers.{idx}.mlp.up_proj.weight": mx.array(
                    rng.standard_normal((1024, 1024), dtype=np.float32)
                ),
                f"model.language_model.layers.{idx}.input_layernorm.weight": mx.array(
                    rng.standard_normal((1024,), dtype=np.float32)
                ),
                f"model.language_model.layers.{idx}.linear_attn.in_proj_a.weight": mx.array(
                    rng.standard_normal((32, 1024), dtype=np.float32)
                ),
            }
        elif shard == "vision.safetensors":
            tensors = {
                "model.vision3d.sub_vision.eva.norm.weight": mx.array(
                    rng.standard_normal((128,), dtype=np.float32)
                ),
            }
        else:
            tensors = {f"meta.{shard}.placeholder": mx.zeros((1,), dtype=mx.float32)}
        mx.save_safetensors(str(shard_dir / shard), tensors)

    load_peaks: dict[str, int] = {}
    weight_sizes: dict[str, int] = {}
    for mode in ("none", "8bit", "4bit"):
        q_mode: QuantizeMode = mode
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        loaded = NativeModel(tmp_path, precision="bfloat16_matmul", quantize=q_mode)
        load_peaks[mode] = int(mx.get_peak_memory())
        weight_sizes[mode] = loaded.weight_nbytes()
        if mode == "none":
            assert loaded.kv_cache_dtype == mx.float32
            with pytest.raises(InvalidInputError, match="Unsupported quantization bit width"):
                loaded.quantize_decoder_weights(bits=3)
        else:
            assert loaded.kv_cache_dtype == mx.bfloat16
            assert "model.language_model.layers.0.mlp.gate_proj" in loaded.quantized_layers
            assert "model.language_model.layers.0.mlp.gate_proj.weight" not in loaded.weights
            assert "model.language_model.layers.0.input_layernorm.weight" in loaded.weights
            assert "model.language_model.layers.0.linear_attn.in_proj_a.weight" in loaded.weights
            assert "model.vision3d.sub_vision.eva.norm.weight" in loaded.weights
        del loaded

    assert weight_sizes["4bit"] < weight_sizes["8bit"] < weight_sizes["none"]
    assert load_peaks["4bit"] < load_peaks["8bit"] < load_peaks["none"]
