"""Data I/O utilities and synthetic multi-isoform transcriptome generator for Casiplex."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from casiplex.models import Transcript, normalize_rna


def _random_rna(length: int, rng: np.random.Generator, gc_prob: float = 0.50) -> str:
    """Sample a random RNA sequence with controlled GC content."""
    at_p = (1.0 - gc_prob) / 2.0
    gc_p = gc_prob / 2.0
    probs = [at_p, gc_p, gc_p, at_p]
    bases = np.array(list("ACGU"))
    return "".join(str(b) for b in rng.choice(bases, size=length, p=probs))


def _mutate_rna(seq: str, n_subs: int, rng: np.random.Generator) -> str:
    """Introduce ``n_subs`` point substitutions into an RNA sequence."""
    chars = list(seq)
    if not chars:
        return seq
    positions = rng.choice(len(chars), size=min(n_subs, len(chars)), replace=False)
    for pos in positions:
        alts = [b for b in "ACGU" if b != chars[int(pos)]]
        chars[int(pos)] = str(rng.choice(alts))
    return "".join(chars)


def generate_synthetic_transcriptome(seed: int = 42) -> Tuple[Transcript, List[Transcript]]:
    """Generate a realistic multi-isoform oncology mRNA target plus homolog off-targets.

    Constructs:
      - Primary target ``KRAS_iso1`` (210 nt, 3 exons including constitutive region)
      - Minor isoform ``KRAS_iso2`` (170 nt, skips exon 2 so constitutive guides score 1.0)
      - Close paralog off-target ``NRAS_iso1`` sharing a 2-mismatch near-cognate segment
      - Unrelated background transcripts ``GAPDH_iso1``, ``TP53_iso1``, ``MYC_iso1``
    """
    rng = np.random.default_rng(seed)
    exon1 = _random_rna(70, rng, gc_prob=0.48)
    exon2 = _random_rna(40, rng, gc_prob=0.55)
    # Plant a structured hairpin inside exon2 to test McCaskill accessibility contrast
    hairpin = "GGCCCUUCGGGCC"
    exon3 = _random_rna(87, rng, gc_prob=0.46) + hairpin

    # Plant one explicit UUUU terminator and one G-quad motif for penalty verification
    exon1_mod = exon1[:12] + "AAAA" + exon1[16:40] + "GGGAAGGGAAGGG" + exon1[53:]
    kras_iso1_seq = exon1_mod + exon2 + exon3
    kras_iso2_seq = exon1_mod + exon3  # skips exon2

    # Paralog NRAS shares a near-cognate 23-nt motif (2 mismatches) from exon3
    shared_site = _mutate_rna(exon3[15:38], n_subs=2, rng=rng)
    nras_seq = _random_rna(60, rng, 0.50) + shared_site + _random_rna(70, rng, 0.52)

    kras_1 = Transcript(
        transcript_id="KRAS_iso1",
        gene_id="KRAS",
        sequence=kras_iso1_seq,
        exon_bounds=((0, len(exon1_mod)), (len(exon1_mod), len(exon1_mod) + len(exon2)),
                     (len(exon1_mod) + len(exon2), len(kras_iso1_seq))),
        is_principal=True,
        tpm=48.0,
    )
    kras_2 = Transcript(
        transcript_id="KRAS_iso2",
        gene_id="KRAS",
        sequence=kras_iso2_seq,
        exon_bounds=((0, len(exon1_mod)), (len(exon1_mod), len(kras_iso2_seq))),
        is_principal=False,
        tpm=16.0,
    )
    nras = Transcript(
        transcript_id="NRAS_iso1",
        gene_id="NRAS",
        sequence=nras_seq,
        is_principal=True,
        tpm=32.0,
    )
    gapdh = Transcript(
        transcript_id="GAPDH_iso1",
        gene_id="GAPDH",
        sequence=_random_rna(160, rng, 0.54),
        is_principal=True,
        tpm=180.0,
    )
    tp53 = Transcript(
        transcript_id="TP53_iso1",
        gene_id="TP53",
        sequence=_random_rna(170, rng, 0.52),
        is_principal=True,
        tpm=24.0,
    )
    myc = Transcript(
        transcript_id="MYC_iso1",
        gene_id="MYC",
        sequence=_random_rna(165, rng, 0.56),
        is_principal=True,
        tpm=60.0,
    )
    return kras_1, [kras_1, kras_2, nras, gapdh, tp53, myc]


def read_fasta_transcripts(path: str | Path, default_gene: str | None = None) -> List[Transcript]:
    """Parse FASTA headers formatted as ``>transcript_id|gene_id|tpm`` into Transcripts."""
    records: List[Transcript] = []
    header = ""
    buf: List[str] = []

    def _flush() -> None:
        if not header or not buf:
            return
        parts = header.split("|")
        tid = parts[0].strip()
        gid = parts[1].strip() if len(parts) > 1 else (default_gene or tid.split("_")[0])
        tpm = float(parts[2]) if len(parts) > 2 else 10.0
        records.append(
            Transcript(transcript_id=tid, gene_id=gid, sequence=normalize_rna("".join(buf)), tpm=tpm)
        )

    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                _flush()
                header = s[1:]
                buf = []
            else:
                buf.append(s)
    _flush()
    return records


def write_fasta_transcripts(path: str | Path, transcripts: Sequence[Transcript]) -> None:
    """Write transcripts to a FASTA file wrapped cleanly at 70 characters."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="ascii") as fh:
        for tx in transcripts:
            fh.write(f">{tx.transcript_id}|{tx.gene_id}|{tx.tpm:.2f}\n")
            for pos in range(0, len(tx.sequence), 70):
                fh.write(tx.sequence[pos : pos + 70] + "\n")


def write_table_tsv(path: str | Path, headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    """Export tabular bioinformatics outputs cleanly as ASCII TSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="ascii", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(headers)
        for row in rows:
            writer.writerow(row)


def _json_default(obj: Any) -> Any:
    """JSON fallback converting NumPy scalars, arrays, tuples, and booleans safely."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    return str(obj)


def write_json_report(path: str | Path, payload: Dict[str, Any]) -> None:
    """Serialize a structured Casiplex analysis dictionary as ASCII JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="ascii") as fh:
        json.dump(payload, fh, indent=2, default=_json_default, ensure_ascii=True)
