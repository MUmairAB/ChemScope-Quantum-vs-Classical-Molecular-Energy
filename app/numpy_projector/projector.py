"""Lowest energy of a Pauli Hamiltonian in a selected determinant subspace (NumPy only).

The matrix is newly derived from the archived Pauli terms; no determinant matrix was
archived. The solve diagonalizes the whole selected matrix: no spin penalty, exchange
restriction or reference energy influences which state is reported.
"""

from time import perf_counter

import numpy as np

from .sector import (
    NonHermitianError,
    ProjectorInputError,
    determinant_outcomes,
    require_finite_real,
    sector_strings,
    validate_sector,
    validate_selection,
)
from .spin import (
    exchange_blocks,
    exchange_eigenvalues_in_space,
    exchange_parity_weights,
    spin_square_expectation,
    spin_square_in_space,
)

# Fixed before the first run and never tuned.
HERMITICITY_TOLERANCE = 1e-12  # Ha, largest |M - M^H| entry
NORMALIZATION_TOLERANCE = 1e-12  # dimensionless, |<v|v> - 1|
RESIDUAL_FACTOR = 1e-10  # ||M v - E v|| <= RESIDUAL_FACTOR * max(1, ||M||_2)
DEGENERACY_THRESHOLD = 1e-8  # Ha; states this close to the minimum share its eigenspace
BOUND_TOLERANCE = 1e-9  # Ha below the sector reference before the bound is violated
# Used by the parity diagnostic only.
EXCHANGE_COMMUTATOR_TOLERANCE = 1e-12  # Ha, largest |M - T M T| entry
PARITY_WEIGHT_TOLERANCE = 1e-8  # minority-parity squared norm of a labelled state

MATRIX_ORIGIN = "newly derived from the archived Pauli terms; not an archived matrix"
BASIS_ORDER = "alpha outermost, beta innermost: determinant (i, j) has index i * m + j"


class NumericalCheckError(RuntimeError):
    """An eigenpair failed its normalization or residual check."""


def check_hermitian_matrix(matrix, dimension: int) -> float:
    """Return the largest |M - M^H| entry; refuse non-finite or non-Hermitian input."""
    if not isinstance(matrix, np.ndarray) or matrix.dtype.kind not in "fc":
        raise ProjectorInputError("The matrix must be a float or complex NumPy array")
    if matrix.shape != (dimension, dimension):
        raise ProjectorInputError(
            f"The matrix has shape {matrix.shape}; the selection needs "
            f"({dimension}, {dimension})"
        )
    if not np.all(np.isfinite(matrix)):
        raise ProjectorInputError("The matrix has non-finite entries")
    residual = float(np.max(np.abs(matrix - matrix.conj().T)))
    if residual > HERMITICITY_TOLERANCE:
        # eigh would silently read one triangle; a bad matrix is refused instead.
        raise NonHermitianError(
            f"The matrix is not Hermitian: largest |M - M^H| entry {residual:.3e} Ha "
            f"exceeds {HERMITICITY_TOLERANCE:.0e} Ha"
        )
    return residual


def selected_matrix(pauli, strings, num_orbitals: int) -> np.ndarray:
    """Matrix of the Pauli sum on strings x strings, built directly (no full sector)."""
    if pauli.num_qubits != 2 * num_orbitals:
        raise ProjectorInputError(
            f"{pauli.num_qubits} Pauli qubits do not match {num_orbitals} orbitals"
        )
    return pauli.matrix_in_basis(determinant_outcomes(strings, num_orbitals))


def parity_diagnostic(matrix, ground_vectors, num_strings: int, lowest: float) -> dict:
    """Exchange parity of the lowest state, from block minima and the state itself."""
    blocks = exchange_blocks(matrix, num_strings)
    lowest_even = float(blocks["even_eigenvalues"][0])
    lowest_odd = (
        float(blocks["odd_eigenvalues"][0]) if blocks["odd_dimension"] else None
    )
    if blocks["commutator_residual"] > EXCHANGE_COMMUTATOR_TOLERANCE:
        label = "not_conserved"
    elif lowest_odd is None or lowest_even < lowest_odd - DEGENERACY_THRESHOLD:
        label = "even"
    elif lowest_odd < lowest_even - DEGENERACY_THRESHOLD:
        label = "odd"
    else:
        label = "degenerate_across_parities"
    block_minimum = lowest_even if lowest_odd is None else min(lowest_even, lowest_odd)

    diagnostic = {
        "ground_state_parity": label,
        "lowest_even_electronic": lowest_even,
        "lowest_odd_electronic": lowest_odd,
        "even_dimension": blocks["even_dimension"],
        "odd_dimension": blocks["odd_dimension"],
        "commutator_residual": blocks["commutator_residual"],
        "block_minimum_minus_lowest": block_minimum - lowest,
    }
    if ground_vectors.shape[1] == 1:
        weights = exchange_parity_weights(ground_vectors[:, 0], num_strings)
        diagnostic["ground_vector_weights"] = weights
        if label in ("even", "odd"):
            minority = weights["odd_weight" if label == "even" else "even_weight"]
            diagnostic["ground_vector_consistent"] = minority <= PARITY_WEIGHT_TOLERANCE
    else:
        exchange_values = exchange_eigenvalues_in_space(ground_vectors, num_strings)
        diagnostic["ground_space_parity"] = {
            "even_count": int(np.sum(exchange_values > 0)),
            "odd_count": int(np.sum(exchange_values < 0)),
            "max_deviation_from_plus_minus_one": float(
                np.max(np.abs(np.abs(exchange_values) - 1.0))
            ),
        }
    return diagnostic


def solve_selected_matrix(
    matrix,
    strings,
    num_orbitals,
    num_electrons,
    nuclear_repulsion,
    reference_energy=None,
) -> dict:
    """Lowest eigenpair of a whole selected matrix, with checks and diagnostics.

    ``strings`` must be sorted and unique, matching the matrix's alpha-outer order.
    ``reference_energy`` is the total fixed-sector minimum used only to score the
    result, never to select.
    """
    started = perf_counter()
    validated_strings, _ = validate_selection(strings, num_orbitals, num_electrons)
    if not np.array_equal(validated_strings, np.asarray(strings)):
        raise ProjectorInputError("Matrix strings must be sorted and unique")
    strings = validated_strings
    num_orbitals, _ = validate_sector(num_orbitals, num_electrons)
    nuclear_repulsion = require_finite_real(nuclear_repulsion, "nuclear_repulsion")
    if reference_energy is not None:
        reference_energy = require_finite_real(reference_energy, "reference_energy")
    num_strings = len(strings)
    dimension = num_strings * num_strings
    hermiticity_residual = check_hermitian_matrix(matrix, dimension)

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    lowest = float(eigenvalues[0])
    operator_norm = float(max(abs(eigenvalues[0]), abs(eigenvalues[-1])))
    residual_limit = RESIDUAL_FACTOR * max(1.0, operator_norm)
    ground_space_dimension = int(np.sum(eigenvalues - lowest <= DEGENERACY_THRESHOLD))
    ground_vectors = eigenvectors[:, :ground_space_dimension]

    # Check each returned ground vector against the unsymmetrized matrix itself.
    normalization_residual = float(
        np.max(np.abs(np.sum(np.abs(ground_vectors) ** 2, axis=0) - 1.0))
    )
    eigenpair_residual = float(
        np.max(
            np.linalg.norm(
                matrix @ ground_vectors
                - ground_vectors * eigenvalues[:ground_space_dimension],
                axis=0,
            )
        )
    )
    if normalization_residual > NORMALIZATION_TOLERANCE:
        raise NumericalCheckError(
            f"Ground vector norm residual {normalization_residual:.3e} exceeds "
            f"{NORMALIZATION_TOLERANCE:.0e}"
        )
    if eigenpair_residual > residual_limit:
        raise NumericalCheckError(
            f"Eigenpair residual {eigenpair_residual:.3e} exceeds {residual_limit:.3e}"
        )

    if ground_space_dimension == 1:
        spin_square = spin_square_expectation(
            ground_vectors[:, 0], strings, strings, num_orbitals
        )
        spin_square_range = None
    else:
        # An arbitrary vector of a degenerate space has no unique spin expectation.
        spin_square = None
        spin_values = spin_square_in_space(
            ground_vectors, strings, strings, num_orbitals
        )
        spin_square_range = [float(spin_values[0]), float(spin_values[-1])]
    parity = parity_diagnostic(matrix, ground_vectors, num_strings, lowest)

    total_energy = lowest + nuclear_repulsion
    error = None if reference_energy is None else total_energy - reference_energy
    return {
        "selected_strings": [int(string) for string in strings],
        "num_strings": num_strings,
        "dimension": dimension,
        "basis_order": BASIS_ORDER,
        "matrix_origin": MATRIX_ORIGIN,
        "electronic_energy_hartree": lowest,
        "nuclear_repulsion_hartree": nuclear_repulsion,
        "total_energy_hartree": total_energy,
        "reference_energy_hartree": reference_energy,
        "error_hartree": error,
        "bound_violation": None if error is None else bool(error < -BOUND_TOLERANCE),
        "lowest_gap_hartree": (
            float(eigenvalues[1] - eigenvalues[0]) if dimension > 1 else None
        ),
        "ground_space_dimension": ground_space_dimension,
        "degenerate_ground_state": ground_space_dimension > 1,
        "spin_square": spin_square,
        "spin_square_range_over_ground_space": spin_square_range,
        "exchange_parity": {
            **parity,
            "lowest_even_total_hartree": parity["lowest_even_electronic"]
            + nuclear_repulsion,
            "lowest_odd_total_hartree": (
                None
                if parity["lowest_odd_electronic"] is None
                else parity["lowest_odd_electronic"] + nuclear_repulsion
            ),
        },
        "checks": {
            "hermiticity_residual_hartree": hermiticity_residual,
            "max_abs_imaginary_entry_hartree": float(np.max(np.abs(matrix.imag))),
            "normalization_residual": normalization_residual,
            "eigenpair_residual": eigenpair_residual,
            "eigenpair_residual_limit": residual_limit,
            "operator_two_norm_hartree": operator_norm,
        },
        "solve_seconds": perf_counter() - started,
    }


def project_selection(
    pauli,
    spin_strings,
    num_orbitals,
    num_electrons,
    nuclear_repulsion,
    reference_energy=None,
) -> dict:
    """Validate a selection, build only its strings x strings matrix and solve it."""
    strings, supplied_count = validate_selection(
        spin_strings, num_orbitals, num_electrons
    )
    started = perf_counter()
    matrix = selected_matrix(pauli, strings, num_orbitals)
    build_seconds = perf_counter() - started
    result = solve_selected_matrix(
        matrix,
        strings,
        num_orbitals,
        num_electrons,
        nuclear_repulsion,
        reference_energy,
    )
    return {
        "supplied_string_count": supplied_count,
        **result,
        "matrix_build_seconds": build_seconds,
    }


class FixedSectorHamiltonian:
    """The full fixed-particle sector matrix, built once and sliced per selection.

    A slice equals the directly built selected matrix exactly: every entry sums the
    same terms in the same order.
    """

    def __init__(self, pauli, num_orbitals, num_electrons):
        self.num_orbitals, num_per_spin = validate_sector(num_orbitals, num_electrons)
        self.num_electrons = (num_per_spin, num_per_spin)
        self.strings = sector_strings(self.num_orbitals, num_per_spin)
        started = perf_counter()
        self.matrix = selected_matrix(pauli, self.strings, self.num_orbitals)
        self.build_seconds = perf_counter() - started
        self.hermiticity_residual = check_hermitian_matrix(
            self.matrix, self.strings.size**2
        )
        self.matrix.setflags(write=False)

    def selected_matrix(self, strings) -> np.ndarray:
        addresses = np.minimum(
            np.searchsorted(self.strings, strings), self.strings.size - 1
        )
        if not np.array_equal(self.strings[addresses], strings):
            raise ProjectorInputError("Selected strings are not in this sector")
        index = (addresses[:, None] * self.strings.size + addresses[None, :]).ravel()
        return self.matrix[np.ix_(index, index)]

    def project(self, spin_strings, nuclear_repulsion, reference_energy=None) -> dict:
        strings, supplied_count = validate_selection(
            spin_strings, self.num_orbitals, self.num_electrons
        )
        result = solve_selected_matrix(
            self.selected_matrix(strings),
            strings,
            self.num_orbitals,
            self.num_electrons,
            nuclear_repulsion,
            reference_energy,
        )
        return {"supplied_string_count": supplied_count, **result}
