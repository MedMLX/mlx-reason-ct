# Verified invariants

Safety, bounds, and algebraic invariants checked mechanically with Z3 (`QF_LIA`, bounded `-T:15`) and Hypothesis property tests.

## 1. BF16 GEMV disjoint writes and bounds (`tests/proofs/bf16_gemv_disjoint.smt2`)

- **Source:** `src/mlx_reason_ct/bf16_gemv.py`
- **Invariant:** Across every `config()` tile geometry (`(threadsM, TM)` in `{(8, 4), (4, 4), (1, 4), (8, 1)}`):
  - Every active writer `(tid, m, tm)` with `out_row = tid * blockM + m * TM < out_vec_size` and `out_row + tm < out_vec_size` reads and writes strictly within `[0, out_vec_size)`.
  - Distinct active writers `(tid1, m1, tm1) != (tid2, m2, tm2)` write to disjoint output indices (`idx1 != idx2`), eliminating the tail-block backward-shift write race when `out_vec_size > 4` and `out_vec_size % 4 != 0`.
  - Every `r` in `[0, out_vec_size)` is covered by an active writer when `groups * blockM >= out_vec_size`.
  - Early thread exit is restricted to `BN == 1` so `BN > 1` threadgroup barriers remain uniform across all threads in the threadgroup.

## 2. Anatomy crop bounds and padding (`tests/proofs/anatomy_crop.smt2`)

- **Source:** `src/mlx_reason_ct/ct_crop.py`
- **Invariant:**
  - Balanced air padding (`pad_before = deficit // 2`, `pad_after = deficit - pad_before`) guarantees `padded_i >= roi_i` with `|pad_after - pad_before| <= 1`.
  - Clamped crop starts `max(0, min(raw_start, n - roi))` satisfy `0 <= start` and `start + roi <= n` whenever `n >= roi >= 1`.
  - Abdominal z-windows are bounded by `[body_low, nz)` and span at most `ceil(300 / spacing[2])` slices.
  - Superior-edge fallback starts at `nz - roi` and ends at `nz`.

## 3. Sklansky cumulative sum (`tests/proofs/sklansky_cumsum.smt2`)

- **Source:** `src/mlx_reason_ct/chunk_delta.py` (`source_cumsum`)
- **Invariant:**
  - For every Sklansky stride `step in {1, 2, 4, 8, 16, 32}` and active lane `idx` (`idx mod (2 * step) >= step`), the gather source `(idx // (2 * step)) * (2 * step) + step - 1` satisfies `0 <= src < idx < 64` and `(src + 1) mod step == 0`.
  - Both single-block (`block_size = 64`) and two-block carry-propagated (`block_size = 32`) Sklansky scans are algebraically identical over integers to sequential prefix sums.

## Verification

Run the Z3 proofs and property suite from the repository root:

```bash
.venv/bin/pytest tests/proofs/test_proofs.py tests/test_properties.py
```
