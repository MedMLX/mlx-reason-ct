"""Run Z3 SMT-LIB invariant proofs under bounded timeouts."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).resolve().parent
PROOFS = (
    PROOFS_DIR / "bf16_gemv_disjoint.smt2",
    PROOFS_DIR / "anatomy_crop.smt2",
    PROOFS_DIR / "sklansky_cumsum.smt2",
)


@pytest.mark.parametrize("proof", PROOFS, ids=[p.stem for p in PROOFS])
def test_z3_proof_unsat(proof: Path) -> None:
    """Every safety and algebraic invariant proof must finish unsat within 15s."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 binary not found on PATH")
    result = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert lines, f"No Z3 check-sat output for {proof.name}"
    assert all(line == "unsat" for line in lines), f"Unexpected Z3 output in {proof.name}: {lines}"
