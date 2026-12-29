"""Determinant-basis conventions and Pauli-term projection, using NumPy only.

Conventions, fixed by the frozen ChemScope source (`qubits.py`, `molecules.py`):

- outcome integer bit q is qubit q; alpha orbital p is qubit p and beta orbital p is
  qubit n + p, so an outcome is ``(beta_string << n) | alpha_string``;
- spin strings are listed in ascending integer order (PySCF address order);
- determinant (i, j) pairs alpha string i with beta string j; it has flat index
  ``i * m + j`` for m selected strings (alpha outermost, beta innermost);
- Qiskit Pauli labels: the rightmost character acts on qubit 0.
"""

from dataclasses import dataclass
from itertools import combinations
import numbers

import numpy as np

# Outcome integers must fit in int64, so 2n qubits may use at most 62 bits.
MAX_ORBITALS = 31
PAULI_CHARACTERS = frozenset("IXYZ")
# i**k for the number of Y factors k, modulo 4; multiplying by these is exact.
Y_PHASES = (1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j)
_BYTE_POPCOUNT = np.array([bin(value).count("1") for value in range(256)], np.int64)


class ProjectorInputError(ValueError):
    """An input is malformed, out of range or outside the supported sector."""


class UnsupportedSectorError(ProjectorInputError):
    """The requested sector is not the closed-shell shared-string case."""


class NonHermitianError(ProjectorInputError):
    """A matrix to be diagonalized is not Hermitian within the fixed tolerance."""


def popcount(values) -> np.ndarray:
    """Set bits of each non-negative int64, without NumPy 2's ``bitwise_count``."""
    values = np.asarray(values, dtype=np.int64)
    counts = np.zeros(values.shape, dtype=np.int64)
    for shift in range(0, 64, 8):
        counts += _BYTE_POPCOUNT[(values >> shift) & 0xFF]
    return counts


def require_integer(value, label: str) -> int:
    """Return a Python int; refuse bools, floats (even 3.0), strings and None."""
    # bool is an int subclass and NumPy has its own bool scalar; neither is an index.
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (numbers.Integral, np.integer)
    ):
        raise ProjectorInputError(
            f"{label} must be an integer, not {type(value).__name__} {value!r}"
        )
    return int(value)


def require_finite_real(value, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (numbers.Real, np.floating, np.integer)
    ):
        raise ProjectorInputError(
            f"{label} must be a real number, not {type(value).__name__}"
        )
    value = float(value)
    if not np.isfinite(value):
        raise ProjectorInputError(f"{label} must be finite, not {value}")
    return value


def validate_sector(num_orbitals, num_electrons) -> tuple[int, int]:
    """Return (n, electrons per spin) for the supported closed-shell sector."""
    num_orbitals = require_integer(num_orbitals, "num_orbitals")
    if not 1 <= num_orbitals <= MAX_ORBITALS:
        raise ProjectorInputError(
            f"num_orbitals must be between 1 and {MAX_ORBITALS}, not {num_orbitals}"
        )
    if (
        not isinstance(num_electrons, (list, tuple, np.ndarray))
        or len(num_electrons) != 2
    ):
        raise ProjectorInputError("num_electrons must be an (alpha, beta) pair")
    num_alpha = require_integer(num_electrons[0], "alpha electron count")
    num_beta = require_integer(num_electrons[1], "beta electron count")
    for count in (num_alpha, num_beta):
        if not 0 <= count <= num_orbitals:
            raise ProjectorInputError(
                f"An electron count of {count} does not fit {num_orbitals} orbitals"
            )
    if num_alpha != num_beta:
        raise UnsupportedSectorError(
            f"Only the closed-shell shared-string sector is supported; got "
            f"{num_alpha} alpha and {num_beta} beta electrons"
        )
    return num_orbitals, num_alpha


def validate_selection(spin_strings, num_orbitals, num_electrons) -> tuple:
    """Check supplied shared spin strings, then sort and deduplicate them.

    Returns (strings as an ascending int64 array, number of strings supplied).
    """
    num_orbitals, num_per_spin = validate_sector(num_orbitals, num_electrons)
    if isinstance(spin_strings, np.ndarray):
        if spin_strings.ndim != 1 or spin_strings.dtype.kind not in "iu":
            raise ProjectorInputError(
                "A spin-string array must be 1-D with an integer dtype, not "
                f"{spin_strings.dtype}{spin_strings.shape}"
            )
        supplied = spin_strings.tolist()
    elif isinstance(spin_strings, (list, tuple)):
        supplied = [
            require_integer(value, f"spin string {position}")
            for position, value in enumerate(spin_strings)
        ]
    else:
        raise ProjectorInputError(
            "Spin strings must be a list, tuple or 1-D integer array, not "
            f"{type(spin_strings).__name__}"
        )
    if not supplied:
        raise ProjectorInputError("The selection is empty")

    for string in supplied:
        if not 0 <= string < (1 << num_orbitals):
            raise ProjectorInputError(
                f"Spin string {string} has bits outside {num_orbitals} orbitals"
            )
        if string.bit_count() != num_per_spin:
            raise ProjectorInputError(
                f"Spin string {string} has {string.bit_count()} electrons, "
                f"expected {num_per_spin}"
            )
    # The frozen projector diagonalizes on sorted, unique strings.
    strings = np.array(sorted(set(supplied)), dtype=np.int64)
    return strings, len(supplied)


def sector_strings(num_orbitals, num_per_spin) -> np.ndarray:
    """Every string with num_per_spin of num_orbitals bits set, in ascending order."""
    num_orbitals, num_per_spin = validate_sector(
        num_orbitals, (num_per_spin, num_per_spin)
    )
    strings = [
        sum(1 << orbital for orbital in occupied)
        for occupied in combinations(range(num_orbitals), num_per_spin)
    ]
    return np.array(sorted(strings), dtype=np.int64)


def determinant_outcomes(strings, num_orbitals: int) -> np.ndarray:
    """Outcome integer of determinant i * m + j: alpha string i, beta string j."""
    strings = np.asarray(strings, dtype=np.int64)
    alpha = np.repeat(strings, len(strings))
    beta = np.tile(strings, len(strings))
    return (beta << num_orbitals) | alpha


def pauli_masks(label: str) -> tuple[int, int, int]:
    """Flip mask (X, Y), sign mask (Z, Y) and Y count; label[-1 - q] acts on qubit q."""
    flip_mask = sign_mask = 0
    y_count = 0
    for qubit, character in enumerate(reversed(label)):
        if character in "XY":
            flip_mask |= 1 << qubit
        if character in "ZY":
            sign_mask |= 1 << qubit
        if character == "Y":
            y_count += 1
    return flip_mask, sign_mask, y_count


@dataclass(frozen=True, eq=False)
class PauliSum:
    """Validated Pauli terms in Qiskit label order; complex128 coefficients in Ha."""

    num_qubits: int
    labels: tuple[str, ...]
    coefficients: np.ndarray
    flip_masks: np.ndarray
    sign_masks: np.ndarray
    y_counts: np.ndarray

    @property
    def max_abs_imaginary_coefficient(self) -> float:
        return float(np.max(np.abs(self.coefficients.imag)))

    def matrix_in_basis(self, basis_outcomes) -> np.ndarray:
        """Complex matrix ``M[r, c] = <b_r|H|b_c>`` on distinct basis outcomes.

        P|x> = i^(nY) (-1)^popcount(x & sign_mask) |x XOR flip_mask>. Each term adds
        at most one entry per column, and entries accumulate in archived term order.
        """
        basis = np.asarray(basis_outcomes)
        if basis.ndim != 1 or basis.size == 0 or basis.dtype.kind not in "iu":
            raise ProjectorInputError(
                "Basis outcomes must be a non-empty 1-D int array"
            )
        basis = basis.astype(np.int64)
        if np.any(basis < 0) or np.any(basis >= (1 << self.num_qubits)):
            raise ProjectorInputError(
                f"Basis outcomes must lie in [0, 2**{self.num_qubits})"
            )
        if np.unique(basis).size != basis.size:
            raise ProjectorInputError("Basis outcomes must be distinct")

        dimension = basis.size
        order = np.argsort(basis, kind="stable")
        sorted_basis = basis[order]
        columns = np.arange(dimension)
        matrix = np.zeros((dimension, dimension), dtype=np.complex128)
        for coefficient, flip_mask, sign_mask, y_count in zip(
            self.coefficients, self.flip_masks, self.sign_masks, self.y_counts
        ):
            targets = basis ^ flip_mask
            positions = np.minimum(
                np.searchsorted(sorted_basis, targets), dimension - 1
            )
            # Terms leaving the basis contribute nothing to this projected block.
            inside = sorted_basis[positions] == targets
            signs = 1 - 2 * (popcount(basis[inside] & sign_mask) & 1)
            matrix[order[positions[inside]], columns[inside]] += (
                coefficient * Y_PHASES[y_count % 4] * signs
            )
        return matrix


def pauli_sum(labels, coefficients, num_qubits) -> PauliSum:
    """Validate Qiskit Pauli labels and finite numeric coefficients."""
    num_qubits = require_integer(num_qubits, "num_qubits")
    if not 1 <= num_qubits <= 2 * MAX_ORBITALS:
        raise ProjectorInputError(f"num_qubits must be in [1, {2 * MAX_ORBITALS}]")
    if isinstance(labels, np.ndarray):
        if labels.ndim != 1 or labels.dtype.kind != "U":
            raise ProjectorInputError("A label array must be a 1-D string array")
        labels = labels.tolist()
    if not isinstance(labels, (list, tuple)) or not labels:
        raise ProjectorInputError("Pauli labels must be a non-empty list or tuple")
    for label in labels:
        if not isinstance(label, str):
            raise ProjectorInputError(
                f"Pauli label {label!r} is {type(label).__name__}, not str"
            )
        if len(label) != num_qubits or not set(label) <= PAULI_CHARACTERS:
            raise ProjectorInputError(
                f"Pauli label {label!r} needs {num_qubits} characters from IXYZ"
            )

    original_coefficients = coefficients
    coefficients = np.asarray(coefficients)
    if coefficients.dtype.kind not in "iufc" or not np.can_cast(
        coefficients.dtype, np.complex128, casting="safe"
    ):
        raise ProjectorInputError(
            f"Coefficients need a numeric dtype castable to complex128 without loss, "
            f"not {coefficients.dtype}"
        )
    if coefficients.shape != (len(labels),):
        raise ProjectorInputError(
            f"Coefficients have shape {coefficients.shape}; expected ({len(labels)},)"
        )
    if not np.all(np.isfinite(coefficients)):
        raise ProjectorInputError("Coefficients must be finite")
    # NumPy's safe dtype cast can still round an integer above float64 precision.
    coefficients = coefficients.astype(np.complex128)
    for original, converted in zip(original_coefficients, coefficients, strict=True):
        if isinstance(original, (numbers.Integral, np.integer)) and (
            int(converted.real) != int(original)
        ):
            raise ProjectorInputError(
                "An integer coefficient cannot be represented exactly as complex128"
            )
    coefficients.setflags(write=False)

    masks = np.array([pauli_masks(label) for label in labels], dtype=np.int64)
    masks.setflags(write=False)
    return PauliSum(
        num_qubits=num_qubits,
        labels=tuple(labels),
        coefficients=coefficients,
        flip_masks=masks[:, 0],
        sign_masks=masks[:, 1],
        y_counts=masks[:, 2],
    )
