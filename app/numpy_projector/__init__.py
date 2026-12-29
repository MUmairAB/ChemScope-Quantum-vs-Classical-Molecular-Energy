"""Portable ChemScope projector: NumPy and the standard library only.

Builds the selected fixed-particle determinant matrix from archived Qiskit Pauli
terms, finds its lowest eigenvalue and reports spin and exchange-parity diagnostics.
"""

from .projector import (
    FixedSectorHamiltonian,
    NumericalCheckError,
    project_selection,
    solve_selected_matrix,
)
from .sector import (
    NonHermitianError,
    ProjectorInputError,
    UnsupportedSectorError,
    determinant_outcomes,
    pauli_sum,
    sector_strings,
    validate_selection,
)
from .spin import exchange_blocks, spin_square_expectation

__all__ = [
    "FixedSectorHamiltonian",
    "NonHermitianError",
    "NumericalCheckError",
    "ProjectorInputError",
    "UnsupportedSectorError",
    "determinant_outcomes",
    "exchange_blocks",
    "pauli_sum",
    "project_selection",
    "sector_strings",
    "solve_selected_matrix",
    "spin_square_expectation",
    "validate_selection",
]
