"""Integration tests exercising every Casiplex CLI subcommand under strict ASCII encoding."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from casiplex.io_formats import generate_synthetic_transcriptome, write_fasta_transcripts


@pytest.mark.parametrize(
    "args",
    [
        ["design", "--seed", "42", "--top-k", "4"],
        ["collateral", "--seed", "42"],
        ["screen", "--seed", "42", "--genes", "64"],
        ["epistasis", "--seed", "42", "--genes", "12"],
        ["perturbseq", "--seed", "42", "--genes", "5"],
        ["optimize", "--seed", "42", "--k", "3"],
        ["sensitivity", "--seed", "42", "--samples", "32"],
        ["benchmark", "--seed", "42"],
        ["demo", "--seed", "42"],
    ],
)
def test_cli_subcommands_ascii_clean(args: list[str]) -> None:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "ascii"
    proc = subprocess.run(
        [sys.executable, "-m", "casiplex.cli", *args],
        capture_output=True,
        text=True,
        encoding="ascii",
        env=env,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"CLI {args} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert len(proc.stdout) > 80


def test_cli_design_from_fasta_and_json_export(tmp_path: Path) -> None:
    _target, txs = generate_synthetic_transcriptome(seed=13)
    fa = tmp_path / "panel.fasta"
    out_json = tmp_path / "design.json"
    write_fasta_transcripts(fa, txs)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "ascii"
    proc = subprocess.run(
        [sys.executable, "-m", "casiplex.cli", "design", "--fasta", str(fa), "--output", str(out_json)],
        capture_output=True,
        text=True,
        encoding="ascii",
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_json.exists()
    assert out_json.stat().st_size > 100
