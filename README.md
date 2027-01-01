<div align="center">

# MLX-Reason-CT

Generate reports and answer questions about 3D chest and abdominal CT scans on Apple Silicon.

[![PyPI](https://img.shields.io/pypi/v/mlx-reason-ct)](https://pypi.org/project/mlx-reason-ct/)
[![Python](https://img.shields.io/pypi/pyversions/mlx-reason-ct)](https://pypi.org/project/mlx-reason-ct/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/mlx-reason-ct.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/mlx-reason-ct/blob/v0.11.0/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/mlx-reason-ct-bf16)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/mlx-reason-ct/"><img src="https://raw.githubusercontent.com/MedMLX/mlx-reason-ct/main/docs/example.png" alt="Axial and coronal chest CT beside the report MLX-Reason-CT generated for it" width="100%"></a>

<sub>Report generated for a [LUNA16](https://zenodo.org/records/3723295) chest CT, CC BY 4.0.</sub>

[Model guide](https://medmlx.org/models/mlx-reason-ct/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/mlx-reason-ct-bf16) · [Original model](https://huggingface.co/nvidia/NV-Reason-CT)

</div>

| Input | Output |
| :--- | :--- |
| 3D chest or abdominal CT · NIfTI | Draft report or answer, generation metrics and run record |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `mlx-reason-ct` | 8.7 GB | 11.26 GB measured, 12.5 GB declared to MedMLX | Apple M5 Max, LUNA16 chest CT, `fast-bf16` report |

## Install

Use Python 3.13 or 3.14 on a Mac with Apple Silicon and Metal. These commands use
[uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "mlx-reason-ct>=0.11.0"
```

## Run

Replace `ct.nii.gz` with a 3D chest CT in Hounsfield units (`.nii` or `.nii.gz`).
Crop whole-body scans to the region of interest first. The first run downloads and caches
[the BF16 weights](https://huggingface.co/MedMLX/mlx-reason-ct-bf16).

```python
from mlx_reason_ct import run

result = run(image_path="ct.nii.gz", output_dir="outputs")
print(result["details"]["report"])
```

Read the draft in `outputs/report.txt`. The same folder contains
[`model_response.json` and `run.json`](#inputs-and-outputs). The model is for
research. Review every generated report against the scan.

- For abdominal CT, set `anatomy_region="abdomen"`. Pass `prompt` to ask a question
  instead of requesting a structured report.
- The peak above covers MLX memory. A separate `source-bf16` run peaked at
  12.46 GB, which sets the declared value. Leave room for preprocessing, macOS and other applications. See the [measurements](https://github.com/MedMLX/mlx-reason-ct/blob/main/docs/technical.md#measurements).
- To reuse a local bundle, pass `weights_path` pointing to the folder containing
  the runtime files and the `mlx/` shards. Older FP32 bundles also work.

### Command line

For offline use, download and verify a local bundle before running `report` or
`chat`. The standalone CLI uses the directory you choose, separate from Python's
automatic cache. To share this download with Python, pass `weights_path="models"`.

```bash
mlx-reason-ct download --repo MedMLX/mlx-reason-ct-bf16 \
  --revision dbaf3dd1eb289dfe3567ba263fd1b2ba2bb4642e \
  --model-dir models
mlx-reason-ct verify --model-dir models
mlx-reason-ct report --input ct.nii.gz --model-dir models --output-dir outputs/cli-report \
  --anatomy-region chest --prompt "What imaging modality is shown? Answer briefly."
mlx-reason-ct chat --input ct.nii.gz --model-dir models --output-dir outputs/conversation
```

`verify` checks the manifest metadata and the presence of the runtime files and
all 35 shards. It does not check tensor values. The unreleased development version
also detects truncated shards.

`chat` keeps the model loaded and streams each answer. It saves each turn in a
separate folder, starting at `outputs/conversation/turn-001`. Press Enter on an empty line
to finish.

`report` prints the run record and saves the answer in `outputs/cli-report/report.txt`.
Omit `--prompt` to generate a structured report. The following options apply to
`report`.

| Option | Meaning |
| :--- | :--- |
| `--prompt` | A question; without it, `report` requests a structured report for `--anatomy-region` |
| `--anatomy-region` | `chest` (the default), `abdomen`, or `none` for the pinned processor's plain centered crop |
| `--enable-thinking` | Uses the template's thinking mode |
| `--history` | A JSON file of prior `[question, answer]` turns, oldest first, to ask a follow-up about the same CT |
| `--response-choice` | A complete permitted answer; repeat it to let the model choose among several |
| `--tools` | A JSON file of function schemas; see [Tool conversations](#tool-conversations) |
| `--tool-choice required` | Restricts the answer to one call of a tool from `--tools` |
| `--tool-history` | A JSON file of assistant and tool turns, ending in a tool result |
| `--max-new-tokens` | 1–8192 (default 1024) |
| `--precision` | A profile from [Precision](#precision) |
| `--quantize` | `none` (the default), `8bit` or `4bit`; see [Quantization](#quantization) |
| `--kv-cache-dtype` | `float32` or `bfloat16`; see [Quantization](#quantization) |
| `--overwrite` | Replaces existing outputs |

`chat` takes `--anatomy-region`, `--enable-thinking`, `--max-new-tokens`, `--precision`,
`--quantize`, `--kv-cache-dtype`, `--overwrite` and `--prefill-reuse` (see [Several questions or several CTs](#several-questions-or-several-cts)).

### Inputs and outputs

- **Input:** one finite, scalar 3D CT in NIfTI with Hounsfield units and a coded spatial
  transform. Conflicting qform and sform transforms are rejected. Spatial units are
  converted to millimeters; unknown units are assumed to be millimeters. HU cannot be
  verified from the header.
- **Unsupported:** DICOM, 2D images, video and multi-volume prompts.
- **Crop fallback:** a chest or abdomen request warns when it falls back to a
  superior-edge crop; `run.json` then sets `ct_geometry.anatomy_fallback`, which is also
  true for `anatomy_region=None`.

| Output role | File | Contents |
| --- | --- | --- |
| `report` | `report.txt` | The answer, without reasoning or a trailing empty `<answer></answer>` |
| `response` | `model_response.json` | The answer, generation metrics and, when present, `thinking`, `labels` and `tool_calls` |
| `metadata` | `run.json` | Geometry, source details, precision, runtime and completion status |

JSON records carry `schema_version=1`. `run` accepts keyword arguments only
and returns `outputs` by role as absolute paths, an `artifacts` entry for each, and the
`run.json` record as `details`, with the answer fields of `model_response.json` added:

| `details[...]` | Contents |
| :--- | :--- |
| `report` | The text of `report.txt` |
| `thinking` | The reasoning, with `enable_thinking=True` |
| `labels` | The finding labels a report or analysis ends with (`<answer> Lung nodule, Emphysema </answer>`), as a list |
| `tool_calls` | With `tools`: the requested calls as `{"name", "arguments"}`, empty for a prose answer |

Choose a new output directory for each run or pass `overwrite=True` to replace
existing files. If the model returns an empty or truncated answer, the package
keeps the partial files, records `status: failed` and raises `ModelExecutionError`.
For a truncated answer, increase `max_new_tokens` before retrying.

| Error | Raised when |
| :--- | :--- |
| `InvalidInputError` | Inputs are invalid |
| `AssetNotReadyError` | Weights are missing or mismatched |
| `MissingDependencyError` | Metal or a dependency is missing |
| `ModelExecutionError` | Generation fails |

### Precision

| `precision` | Weights and arithmetic |
| --- | --- |
| `fast-bf16` (default) | BF16 matmuls with FP32 accumulation for the CT and prompt; FP32 arithmetic for generated tokens, the LM head, norms, recurrence, attention and caches |
| `source-bf16` | NVIDIA's BF16 casts and cache boundaries, reproduced step by step; much slower |

Both profiles use NVIDIA's BF16 weights unchanged. Decoding is greedy.

### Quantization

`run` and `load_model` accept `quantize` and `kv_cache_dtype` (`--quantize` and
`--kv-cache-dtype` on the command line). Weight quantization requires
`precision="fast-bf16"`. The `source-bf16` profile always uses a BF16 cache.

Quantization stores the language decoder's linear weights as MLX affine
integers in groups of 64. `8bit` also stores the tied token embeddings this way. The
vision encoder, norms and recurrent decay gates keep their precision, as do the
embeddings under `4bit`.

| Option | Values | Effect |
| --- | --- | --- |
| `quantize` | `"none"` (default), `"8bit"`, `"4bit"` | Lowers peak memory; the logits change |
| `kv_cache_dtype` | `None` (default), `"float32"`, `"bfloat16"` | Defaults to `bfloat16` with quantized weights or `source-bf16`, and `float32` otherwise |

| `quantize` | Peak MLX memory | Greedy tokens against `none` | Largest first-step logit difference |
| --- | ---: | --- | ---: |
| `none` | 11.13 GB | Reference | 0 |
| `8bit` | 7.00 GB | Same 433 | 0.51 |
| `4bit` | 5.81 GB | Same 35 | 3.55 |

Measured on an abdominal CT (HCC_063) over the full greedy report. The token column
counts the leading tokens that match the 433-token `none` report.

### Several questions or several CTs

Use one session for a report and a follow-up question about `abdomen.nii.gz`.
The last call starts a new conversation about a different scan, `ct.nii.gz`.

```python
from mlx_reason_ct import load_model

ct = {"image_path": "abdomen.nii.gz", "anatomy_region": "abdomen"}
with load_model() as session:
    first = session.run(**ct, output_dir="outputs/first")
    question = "Describe the liver findings."
    followup = session.run(
        **ct,
        output_dir="outputs/followup",
        prompt=question,
        history=[("Write a structured abdominal CT report.", first["details"]["report"])],
    )
    print(followup["details"]["report"])
    chest = session.run(image_path="ct.nii.gz", output_dir="outputs/chest")
```

`load_model` takes `weights_path`, `precision`, `quantize`, `kv_cache_dtype`,
`cache_chunk_size` and `prefill_reuse`;
each `session.run` takes the other arguments of `run`, the CT included. The model loads on
the first call. Each CT is encoded on its first call and kept for the calls about it that
follow; a call about another CT reloads only the visual weights (0.29 GB of the 8.7 GB
bundle), so every CT runs at the one-shot peak memory. `history` is a sequence of
already-answered `(question, answer)` pairs, oldest first.

- A rewritten CT file is encoded again; another model or precision needs a new session.
- `on_text=callback` on a session's `run` streams the response: the callback receives each
  new piece of text as it is generated. The pieces are the raw response, before the
  cleanup that gives `details["report"]`, so with thinking enabled they include the
  reasoning and `</think>`.
- With `precision="fast-bf16"`, later questions about the same CT reuse the decoder
  state for earlier CT tokens. With `precision="source-bf16"`, the model processes
  the full prompt on every call.
  In `fast-bf16`, `prefill_reuse="exact"` (the default) reproduces the logits of a whole prefill.
  `prefill_reuse="fast"` decodes less again, with logits that differ at rounding level:
  use it for yes/no questions and tool calls, where it changed no answer in testing,
  rather than for free-text reports, whose wording can change. The
  [technical notes](https://github.com/MedMLX/mlx-reason-ct/blob/main/docs/technical.md#sessions)
  give the measurements. Changing `tools` between calls rebuilds that state once.
- KV caches grow in 256-token chunks (`cache_chunk_size=0` concatenates).

### Choosing among fixed answers

Install the `tools` extra for this example and the tool conversation below.

```bash
uv pip install "mlx-reason-ct[tools]>=0.11.0"
```

`response_choices` restricts the answer to one of the strings you supply.

```python
from mlx_reason_ct import run

answer = run(
    image_path="ct.nii.gz",
    output_dir="outputs/effusion",
    prompt="Is a pleural effusion present in this CT? Answer only Yes or No.",
    response_choices=["Yes", "No"],
)
print(answer["details"]["report"])
print(answer["details"]["generation"]["choice_probabilities"])
```

The generation record includes `choice_probability` for the selected token path.
It also includes `choice_probabilities` when the first decision determines the
answer, as it does for `Yes` and `No`. These scores describe how the model chose
among the permitted answers. They do not estimate disease risk.

### Tool conversations

The model can request a function call. Your application decides whether to run
it and sends the result back. This example reads the input dimensions directly
from the NIfTI header and prints them alongside the model's answer.

```python
import json

import nibabel as nib
from mlx_reason_ct import load_model

tools = [
    {
        "type": "function",
        "function": {
            "name": "scan_shape",
            "description": "Read the three dimensions of the input CT in voxels.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]
question = "What are the dimensions of the original CT in voxels?"
image_path = "ct.nii.gz"

with load_model() as session:
    request = session.run(
        image_path=image_path,
        output_dir="outputs/request",
        prompt=question,
        tools=tools,
        tool_choice="required",
    )
    details = request["details"]
    if details["tool_calls"] != [{"name": "scan_shape", "arguments": {}}]:
        raise ValueError(details.get("tool_call_error", "Unexpected tool request"))

    result = {"shape": [int(n) for n in nib.load(image_path).shape]}
    answer = session.run(
        image_path=image_path,
        output_dir="outputs/answer",
        prompt=question,
        tools=tools,
        tool_history=[
            {"role": "assistant", "content": details["report"]},
            {"role": "tool", "content": json.dumps(result)},
        ],
    )
print(result)
print(answer["details"]["report"])
```

| Argument | Meaning |
| :--- | :--- |
| `tools` | Function schemas, rendered by the checkpoint's own chat template |
| `tool_choice` | `"required"` restricts the answer to one call of a declared tool. Required parameters need an `enum` (or the boolean type); optional parameters are left out |
| `response_choices` | Complete permitted responses, for calls `tool_choice` cannot enumerate, such as one call per candidate a tool returned. `mlx_reason_ct.tool_calls.render_tool_call(name, arguments)` writes a call in the checkpoint's syntax |
| `tool_history` | Alternating assistant and tool turns, each `{"role", "content"}`, ending in a tool result; cannot be combined with `history` |

- The checkpoint answers in prose unless a call is required, so use `tool_choice` or
  `response_choices` for the turn that should request a tool. Both need the `tools` extra
  and `enable_thinking=False`.
- `details["tool_calls"]` is checked against your schemas: the tool and its parameters are
  declared, required ones are present, and values match their `type` and `enum`. Markup
  that fails leaves the list empty and sets `details["tool_call_error"]`.
- The model picks the right tool most reliably when the question names what the tool
  measures ("What is the volume of the spleen?" rather than "Is the spleen enlarged?") and
  when only one tool of a kind is declared: of two lesion detectors, the one declared first
  also takes questions meant for the other. `choice_probability` does not reliably flag a
  wrong call. The
  [technical notes](https://github.com/MedMLX/mlx-reason-ct/blob/main/docs/technical.md#answers-against-ground-truth)
  have the counts.
- Leave thinking off in the turn that reads a tool result, and show the tool's own
  numbers next to the answer: the model can restate a measurement in words, such as
  "moderate-sized", in place of the value.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `mlx-reason-ct` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `generate` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[generate,mcp]>=0.17.0"
medmlx doctor mlx-reason-ct
medmlx describe mlx-reason-ct
```

Read the generated draft in `outputs/hub-report/report.txt`. Use a chest CT in Hounsfield units for this example.

```sh
medmlx run mlx-reason-ct image_path=ct.nii.gz output_dir=outputs/hub-report
```

## License

Port contributions: [Apache-2.0](https://github.com/MedMLX/mlx-reason-ct/blob/v0.11.0/LICENSE). NVIDIA model materials and weights: OpenMDW-1.1. See [third-party notices](https://github.com/MedMLX/mlx-reason-ct/blob/v0.11.0/THIRD_PARTY_NOTICES.md).
