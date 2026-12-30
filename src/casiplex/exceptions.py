"""Domain-specific exception hierarchy for Casiplex."""

from __future__ import annotations


class CasiplexError(Exception):
    """Base exception for all Casiplex scientific and validation errors."""


class SequenceValidationError(CasiplexError):
    """Raised when RNA/DNA sequences or guide coordinates violate biological invariants."""


class ThermodynamicsError(CasiplexError):
    """Raised when folding, partition function, or salt correction parameters are invalid."""


class NumericalConvergenceError(CasiplexError):
    """Raised when an ODE, optimization, EM, or iterative solver fails to converge."""


class ScreenDataError(CasiplexError):
    """Raised when pooled screen counts, metadata, or CNV annotations are malformed."""


class PerturbSeqError(CasiplexError):
    """Raised when single-cell Perturb-seq matrices or guide assignments are invalid."""


class LibraryDesignError(CasiplexError):
    """Raised when multiplex guide optimization or array layout constraints are infeasible."""
