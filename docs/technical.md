# Technical notes

These notes cover what the precision, session and constrained-answer options
change, with the measurements behind each. The
[README](https://github.com/MedMLX/mlx-reason-ct/blob/main/README.md) covers usage.

| Section | Takeaway |
| :--- | :--- |
| [Precision profiles](#precision-profiles) | `fast-bf16` is the default; `source-bf16` reproduces NVIDIA's boundaries and is much slower |
| [Measurements](#measurements) | Chest report: 13.0 s and 11.26 GB peak on an M5 Max |
| [Sessions](#sessions) | Follow-up questions drop from 1.99 s to 0.34 s (M5 Max) |
| [Constrained answers](#constrained-answers) | `response_choices` and `tool_choice` decode 0–17 tokens per answer |
| [Answers against ground truth](#answers-against-ground-truth) | Tool selection depends on declaration order and wording |
| [Run the checks](#run-the-checks) | Test the parser and weight manifests without downloading the model |

## Precision profiles

NV-Reason-CT is a BF16 model. Both profiles hold NVIDIA's BF16 weights exactly. The published bundle stores the same values (see [Measurements](#measurements)).

| Profile | CT encoding and prompt | Generated tokens |
| :--- | :--- | :--- |
| `fast-bf16` (default) | BF16 matmuls with FP32 accumulation, product rounded to BF16 | FP32 arithmetic on BF16 weights (`bf16_gemv`), with FP32 norms, recurrence, attention and active decoder caches |
| `source-bf16` | NVIDIA's BF16 casts and cache boundaries, reproduced by custom Metal kernels | Same source BF16 boundaries |

The `float32` and `bfloat16_fp32` profiles were removed in 0.6.0. They read the same BF16 weights, and FP32 matmuls on the CT and prompt took about twice as long and produced the same report on the measured CT.

## Measurements

`fast-bf16` cuts the warm prefill from 11.89 s to 6.55 s and the full report from 17.9 s to 13.0 s against the removed `float32` profile, with a lower peak.

Setup: Apple M5 Max (128 GB), MLX 0.32.5 (the `float32` column: 0.4.x on MLX 0.32.4), LUNA16 chest CT `1.3.6.1.4.1.14519.5.2.1.6279.6001.105756658031515062000744821260`, default structured chest report (13,844 prompt tokens), greedy decoding.

| Measurement | `float32` (0.4.x) | `fast-bf16` |
| :--- | ---: | ---: |
| Prompt prefill, warm, median of 12 fresh processes | 11.89 s | 6.55 s |
| Full report, `elapsed_s` (load, encode, prefill, 208 tokens), median of 12 runs | 17.9 s | 13.0 s |
| Peak MLX memory | 12.13 GB | 11.26 GB |

Memory reduction against `e1023a4` (six alternating fresh-process rounds plus one warm-up round, reference LUNA16 chest CT). The changes were staging prefill projections, slicing linear-attention depthwise convolutions by channel group, compiling elementwise activations, and capping the MLX buffer cache at 2 GiB. Prefill logits (`max_diff = 0.0`), decoder cache and the 208-token report are bit-identical.

| Measure | Before | After | Paired ratio (96.9% interval) |
| :--- | ---: | ---: | :--- |
| Peak MLX memory | 12.19 GB | 11.26 GB | 0.924–0.924 |
| Peak process footprint | 22.13 GB | 13.76 GB | 0.621–0.622 |
| `elapsed_s` | 12.99 s | 13.33 s | 1.002–1.050, inconclusive |
| Wall time | 14.15 s | 14.41 s | 0.997–1.041, inconclusive |

Storing the bundle as BF16 (0.11.0) halves the download and about halves the load time. The chest report is identical, with the same 208 tokens. Load times are medians of six paired runs.

| Measurement | FP32 bundle | BF16 bundle |
| :--- | ---: | ---: |
| Size on disk | 17.4 GB | 8.7 GB |
| Weight loading, first call in a process | 1.62 s | 0.87 s |
| Weight loading, repeated call | 0.45 s | 0.19 s |
| Peak MLX memory, full report | 11.26 GB | 11.26 GB |

Other results:

- The two profiles generated the same 208 tokens and the same `report.txt`.
- An abdominal report (`anatomy_region="abdomen"`, whole-body CT, 321 tokens)
  peaked at 12.19 GB, matching the earlier chest measurement. Both scans reached
  the model on a 192³ grid. Host memory during preprocessing can vary with scan size.
- The source-exact `source-bf16` profile peaked at 12.46 GB; a three-token answer
  took 419 s, almost all of it in its emulated prefill.
- Generation runs at about 24 ms per token at this context in both profiles,
  which share the decode path. Each token reads about 9.5 GB (7.2 GB of BF16
  decoder weights, 1.27 GB of LM head, 0.9 GB of FP32 KV cache), about
  400 GB/s, so decoding is bound by memory bandwidth.

## Sessions

Every question about one CT repeats the whole prompt, and the tokens up to the end
of the CT (13,824 image tokens, after any tool block) are the same each time. A
`fast-bf16` session keeps the decoder state at a boundary inside those tokens
and decodes only what follows it.

| `prefill_reuse` | State kept at | Decoded again per question | Kept MLX memory |
| :--- | :--- | :--- | ---: |
| `exact` (default) | A multiple of 256 tokens, at least 256 before the end of the CT | 256–511 CT tokens and the question | 0.72 GB |
| `fast` | The last multiple of 64 tokens before the question | The question, 20–340 tokens | 0.96 GB |

The exact split preserves the 64-token recurrence blocks and the end of each
2,048-row feed-forward chunk. MLX 0.32.5 selects a matrix kernel by row count.
On a short continuation, only the key, value and gate projections need padding
to reproduce the full prompt's rounding. The decoder discards the padding
before attention. The snapshot stores the original BF16 values of the unbiased
value projection and widens them to FP32 on reuse. Keys stay in FP32.

On the reference CT, the exact session reuses 13,568 tokens (10,240 before), and the snapshot shrank from 724 to 720 MB. Each fresh process loaded the model, generated a three-token answer and repeated a five-token follow-up three times. Median wall times on MLX 0.32.5, before → after:

| Chip | Alternating pairs | First call | Follow-up | Peak MLX memory on follow-ups |
| :--- | ---: | ---: | ---: | ---: |
| M5 Max | 8 | 8.40 → 8.76 s | 1.99 → 0.34 s | 10.84 → 10.42 GB |
| M1 Max | 6 | 25.41 → 25.21 s | 6.91 → 0.97 s | 10.78 → 10.43 GB |

- **First call:** on the M5 Max it took 4.2% longer at the median. The 99% time ratio interval of 1.013–1.082 includes changes below 2%.
- **First-call peak MLX memory:** rose from 10.94 GB (M5 Max) and 10.88 GB (M1 Max) to 11.13 GB on both.
- **Identity:** on each chip, logits, decoder cache, tokens and text matched full recomputation for four distinct questions. The reference chest report also matched each chip's original output, 208 tokens on the M5 Max and 226 on the M1 Max.

### Several CTs in one session

A session keeps the decoder loaded from one CT to the next. A call about another
CT first drops the kept CT's embeddings and prefill state. The prefill state must
go: it is matched on prompt tokens alone, and every CT has the same placeholder
tokens. The call then reloads the vision shard, the 378 `model.vision3d.*` tensors
(0.29 GB), encodes the new CT and releases the shard again.

Setup: two LUNA16 chest CTs, `nodule_01_25mm` and `nodule_03_20mm`, default chest report, `fast-bf16`, M5 Max, MLX 0.32.5. One-shot runs used a fresh process per CT. Sessions ran both CTs in one process, in both orders, directly and through MedMLX's cohort worker.

| Measurement | One-shot | Session |
| :--- | ---: | ---: |
| Peak MLX memory per case | 11.26 GB | 11.13 GB |
| Peak process footprint | 13.44–13.55 GB | 13.41–13.53 GB |
| Weights read per CT | 8.7 GB | 0.29 GB |
| Weight loading, shards in the page cache (FP32 bundle) | 0.55 s | 0.03 s |

- Embeddings encoded after a vision reload were bit-identical to a fresh model's,
  in both orders.
- `report.txt` matched the one-shot report byte for byte, and the response and run
  record matched except for elapsed time, peak memory and host details: 230 and
  251 tokens.
- The session's peak is the first-call peak of the exact prefill split above.

### Exact and fast boundary measurements

These results used an exact split that repeated 2,561–4,608 CT tokens per question. The M5 Max ran MLX 0.32.5 for timings and 0.32.4 for the initial identity checks.

- **Exact boundary.** On 15 prompts over two CTs (reports, yes/no questions,
  thinking, history, and tool blocks that start the CT 277–2,377 tokens into the
  prompt; 2,601–5,122 tokens decoded after the boundary), the logits were
  bit-identical to the one-call prefill, and so was the whole decoder cache on
  the 10 prompts where it was compared. On the reference CT above, a one-shot
  run and sessions in both modes produced the same 208 tokens, the report that
  is token-identical to NVIDIA's implementation. MLX 0.32.5 gave the same
  results: bit-identical logits and decoder cache on 10 prompts over two LUNA16
  CTs, one of them the reference CT (tool blocks starting the CT 394 tokens in;
  3,603–3,996 tokens decoded after the boundary), and the same 208-token report
  one-shot and in both modes.
- **Fast boundary.** Maximum logit difference 0.04–0.19 against the one-call
  prefill. Over 303 prompts on 22 CT series, 300 gave the tokens of the exact
  mode: all 72 yes/no and left/right choices and all 176 constrained tool calls,
  33 of 34 short answers written from a tool result, and 19 of 21 free-text
  reports. In the two reports the wording diverged after a near-tie token
  ("liver masses" against "liver foci"). The first call of a fast session is
  split the same way, so its report can differ from a one-shot run.
- Peak MLX memory was 10.94 GB for an exact session and 12.2 GB for a fast one,
  against 11.26 GB one-shot.
- Time per question in a loaded session after its first report, on the
  reference CT. Each variant ran in six fresh processes, interleaved with the
  others, and timed five calls per process after two untimed ones; the values
  are the median and range over the processes.

  | Question | Whole prefill (0.7.0) | `exact` | `fast` |
  | :--- | ---: | ---: | ---: |
  | `Yes`/`No` answer | 6.3 s (6.2–6.8) | 2.2 s (2.1–2.6) | 0.20 s (0.18–0.22) |
  | Tool call chosen among ten | 7.2 s (6.9–8.2) | 2.9 s (2.8–3.1) | 0.36 s (0.35–0.39) |

  The first question after the declared tools change rebuilds the kept state
  and took 6.9–8.3 s in both modes.
- Apple M1 Max (64 GB), MLX 0.32.4: the exact boundary was also bit-identical to
  the one-call prefill, in the logits and the whole decoder cache, on 18 prompts
  over two CTs (reports, yes/no questions, thinking, history, and tool blocks
  that start the CT 260–1,891 tokens into the prompt; 3,445–4,063 tokens decoded
  after the boundary). The reference CT gave the same 208-token report one-shot
  and in an exact session. Bit-identity has not been checked on other Apple GPU
  generations, which may dispatch matmuls differently.

## Constrained answers

`response_choices` and `tool_choice` restrict greedy decoding to a finite set of
strings with LLGuidance. Each string is a literal, so the model may spell it
with any tokens; only the checkpoint's special tokens, which include the tool
tags, are fixed token rules. This matters where the tokenizer merges across a
boundary: `<function=liver_lesions>` begins `=l`, `iver` but
`<function=lung_nodules>` begins `=`, `lung`. Restricting each choice to its
canonical tokens made `=l` commit to `liver_lesions`, and with those tool names
both lung-nodule questions went to the liver tool in 34 of 34 trials; as
literals, `=l` leaves both names open and the next token decides.

The model is consulted only where the permitted strings diverge. Text they all
share is emitted in its canonical tokens from the grammar, and decoded only when
a later decision needs its state; once one string remains, the rest of it and
the end of the turn are emitted without the model.

| Answer | Tokens emitted | Tokens decoded |
| :--- | ---: | ---: |
| `Yes` / `No` | 2 | 0 |
| Tool call without arguments, among 10 permitted calls | 19 | 4–5 |
| Tool call with one `enum` argument, among 10 permitted calls | 28–30 | 16–17 |

`choice_probability` is the product, over the tokens the model chose, of the
softmax across the legal tokens. Selecting the call with the greatest
unconstrained likelihood of its whole text was tested as an alternative and
rejected: it chose the expected call in 51 of 133 cases, because every extra
argument token costs likelihood.

## Answers against ground truth

Greedy decoding, thinking off, `fast-bf16`, exact session mode. Chest: 10
LUNA16 CTs, 6 with a consensus nodule of 10–25 mm and 4 with no consensus nodule
of 3 mm or more. Abdomen: 6 HCC-TACE-Seg patients with a segmented liver tumour
(4–1,608 ml), each as a contrast-enhanced and an unenhanced series (liver
43–59 HU). These counts describe the observed outputs on a small sample.
They do not establish clinical accuracy or performance on other scans.

| Question or output | With the finding | Without it |
| :--- | ---: | ---: |
| Chest report labels include `Lung nodule` or `Lung mass` | 6 of 6 | 2 of 4 without |
| "Is a lung nodule present?" (`Yes`/`No`) | 5 of 6 Yes | 3 of 4 No |
| "Which lung contains the largest nodule?" (`Left`/`Right`) | 5 of 6 correct | |
| "Was intravenous contrast administered?" (`Yes`/`No`) | 6 of 6 Yes | 3 of 6 No |
| Abdomen report technique line | 6 of 6 "IV contrast CT" | 1 of 6 "Non-contrast CT" |
| "Is a liver lesion present?" (`Yes`/`No`), enhanced series | 6 of 6 Yes | |
| "Is a liver lesion present?" (`Yes`/`No`), unenhanced series | 5 of 6 Yes | |

**Tool selection.** Three tools were declared (`detect_lung_nodules`,
`measure_liver_lesions`, and `segment_organ` with eight organs), giving ten
permitted calls, and eight questions were asked of each of the 22 series with
`tool_choice="required"`. Unconstrained, the checkpoint requested no tool in
any prompt tried, with thinking on or off.

| Question | Expected call selected |
| :--- | ---: |
| "What is the diameter of the largest lung nodule?", "How many lung nodules are there?" | 44 of 44 |
| "What is the volume of the left lung / liver / right kidney?" | 64 of 66 |
| "Is the heart enlarged? Measure it.", "Is the spleen enlarged? Measure it." | 31 of 44 |
| "How large is the largest liver lesion?" | 10 of 22 |

Chest series: 77 of 80. Abdominal series: 72 of 96; there the liver-lesion
question went to `detect_lung_nodules` in 10 of 12 series, and the heart and
spleen questions went to `segment_organ(liver)` in 9 of 24 and to
`detect_lung_nodules` in 3.

The order of the declarations decides more than the names do. The same eight
questions on the same 22 series, with the tools renamed and with the original
names reordered:

| Tools, in declared order | Chest | Abdomen | Lung-nodule questions | Liver-lesion question |
| :--- | ---: | ---: | ---: | ---: |
| `detect_lung_nodules`, `measure_liver_lesions`, `segment_organ` | 77 of 80 | 72 of 96 | 44 of 44 | 10 of 22 |
| `lung_nodules`, `liver_lesions`, `organ_volume` | 72 of 80 | 80 of 96 | 44 of 44 | 4 of 22 |
| `measure_liver_lesions`, `segment_organ`, `detect_lung_nodules` | 59 of 80 | 74 of 96 | 28 of 44 | 22 of 22 |

A question about a lesion tends to go to whichever lesion tool is declared
first: the liver-lesion question went to the nodule tool in 12 and 18 of 22
series when that tool came first, and the nodule questions went to the liver
tool in 16 of 44 when it came first. `choice_probability` does not flag these
calls: for the first declaration its median was 0.995 when the call was the
expected one and 0.90 when it was not, with 13 of the 27 unexpected calls above
0.9, and for the second the 24 unexpected calls had a median of 0.996.

Two changes to the request improved selection:

- **Name the measurement.** With the first declaration, "What is the volume of
  the heart?" and "What is the volume of the spleen?" selected the expected call
  in 44 of 44, against 31 of 44 for the "Is the … enlarged? Measure it." forms.
- **Declare one lesion tool.** With `measure_liver_lesions` and `segment_organ`
  declared for the abdominal series, the liver-lesion question selected the
  liver tool in 12 of 12. With `detect_lung_nodules` and `segment_organ`
  declared for the chest series, 89 of 90 calls over nine questions were the
  expected ones.

The indirect heart and spleen questions stayed unreliable on the abdominal
series under the two-tool declaration (7 of 24, most going to
`segment_organ(liver)`), and the spleen-volume question selected the liver in 3
of 12 there.

**Using a tool result.** With the measured value returned as the tool result,
the answer quoted the liver volume in 12 of 12 series (once rounded to the
milliliter) and the lesion diameter in 9 of 12. For the largest lung nodule it
quoted the diameter in 2 of 6 and otherwise answered in categories
("moderate-sized"); asking it to "report the measured diameter of each lung
nodule" raised that to 5 of 6. With an empty detection result it reported no
nodule or a diameter of zero in 4 of 4. With thinking enabled it declined to
answer from a tool result in the one conversation tried, so keep thinking off
in tool turns.

## Run the checks

From the repository root on an Apple Silicon Mac, use the locked dependencies
and run the parser and bundle tests first. These use synthetic inputs and
require neither the model weights nor a CT scan.

```sh
uv sync --locked --extra tools
uv run --locked --extra tools pytest -q tests/test_tool_calls.py tests/test_weights.py
```

The full suite also exercises Metal kernels and CT resampling. Set
`MEDMLX_TEST_CT` to your local HCC_063 NIfTI scan and `MEDMLX_TEST_REFERENCES`
to the directory containing `ct_resampling-0.npz` through `ct_resampling-3.npz`.
The default reference directory is `work/real-reference`. The
[reference recorder](https://github.com/MedMLX/mlx-reason-ct/blob/main/scripts/record_ct_resampling_reference.py)
lists the required PyTorch, MONAI and NumPy versions for a separate reference
environment. Keep the scan and generated reference data out of Git.

```sh
uv run --locked --extra tools pytest -q
```
