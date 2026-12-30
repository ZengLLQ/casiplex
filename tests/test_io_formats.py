"""Unit tests for FASTA/TSV/JSON I/O helpers and synthetic transcriptome integrity."""

from __future__ import annotations

import json
from pathlib import Path

from casiplex.io_formats import (
    generate_synthetic_transcriptome,
    read_fasta_transcripts,
    write_fasta_transcripts,
    write_json_report,
    write_table_tsv,
)
from casiplex.models import normalize_rna


def test_synthetic_transcriptome_structure() -> None:
    target, txs = generate_synthetic_transcriptome(seed=42)
    assert target.gene_id == "KRAS"
    assert len(txs) == 6
    assert len(target.exon_bounds) == 3
    iso2 = [tx for tx in txs if tx.transcript_id == "KRAS_iso2"][0]
    assert len(iso2.sequence) < len(target.sequence)
    assert "UUUU" in target.sequence or "AAAA" in target.sequence
    assert "GGGAAGGGAAGGG" in target.sequence


def test_fasta_tsv_json_roundtrip(tmp_path: Path) -> None:
    _target, txs = generate_synthetic_transcriptome(seed=7)
    fa_path = tmp_path / "txs.fasta"
    write_fasta_transcripts(fa_path, txs)
    loaded = read_fasta_transcripts(fa_path)
    assert len(loaded) == len(txs)
    for orig, back in zip(txs, loaded):
        assert orig.transcript_id == back.transcript_id
        assert orig.gene_id == back.gene_id
        assert normalize_rna(orig.sequence) == back.sequence

    tsv_path = tmp_path / "guides.tsv"
    write_table_tsv(tsv_path, ["id", "score"], [["g1", 0.91], ["g2", 0.77]])
    lines = tsv_path.read_text(encoding="ascii").strip().splitlines()
    assert len(lines) == 3
    assert lines[0] == "id\tscore"

    json_path = tmp_path / "report.json"
    write_json_report(json_path, {"ok": True, "score": 0.95})
    data = json.loads(json_path.read_text(encoding="ascii"))
    assert data["ok"] is True
