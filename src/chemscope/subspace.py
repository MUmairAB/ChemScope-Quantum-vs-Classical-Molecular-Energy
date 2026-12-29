"""Projected diagonalization in a selected determinant space, with an independent dense check."""

from time import perf_counter

import numpy as np
from pyscf.fci import cistring, spin_op
from qiskit_addon_sqd.fermion import solve_sci

from chemscope.molecules import MolecularInstance

# Hartree; SQD and the dense principal-submatrix eigenvalue must agree this closely.
DENSE_AGREEMENT = 1e-8
# Hartree; a projected energy this far below the sector reference violates the variational bound.
BOUND_TOLERANCE = 1e-9


def projected_energy(
    instance: MolecularInstance,
    spin_strings: list[int],
    determinant_matrix: np.ndarray,
    reference_energy: float,
) -> dict:
    """Diagonalize H on strings × strings with qiskit-addon-sqd; verify with dense algebra."""
    strings = np.array(sorted({int(string) for string in spin_strings}), dtype=np.int64)
    num_alpha, num_beta = instance.num_electrons
    if np.any(np.bitwise_count(strings) != num_alpha) or num_alpha != num_beta:
        raise ValueError(
            "Every shared spin string must have the closed-shell electron count."
        )

    started = perf_counter()
    result = solve_sci(
        (strings, strings),
        instance.one_body,
        instance.two_body,
        instance.num_orbitals,
        instance.num_electrons,
    )
    sqd_seconds = perf_counter() - started
    if result.sci_state.amplitudes.shape != (len(strings), len(strings)):
        raise RuntimeError(
            "The SQD subspace dimension differs from the selected strings."
        )
    sqd_energy = float(result.energy) + instance.nuclear_repulsion

    # Independent check: the principal submatrix of the full determinant Hamiltonian.
    started = perf_counter()
    num_strings = len(instance.spin_strings)
    addresses = cistring.strs2addr(instance.num_orbitals, num_alpha, strings)
    determinant_index = (addresses[:, None] * num_strings + addresses[None, :]).ravel()
    eigenvalues, eigenvectors = np.linalg.eigh(
        determinant_matrix[np.ix_(determinant_index, determinant_index)]
    )
    dense_energy = float(eigenvalues[0]) + instance.nuclear_repulsion
    embedded_state = np.zeros(num_strings * num_strings)
    embedded_state[determinant_index] = eigenvectors[:, 0]
    spin_square = spin_op.spin_square0(
        embedded_state.reshape(num_strings, num_strings),
        instance.num_orbitals,
        instance.num_electrons,
    )[0]
    dense_seconds = perf_counter() - started

    agreement = abs(sqd_energy - dense_energy)
    completed = agreement <= DENSE_AGREEMENT
    error = sqd_energy - reference_energy
    return {
        "status": "completed" if completed else "failed",
        "failure": None if completed else "sqd_dense_disagreement",
        "strings": strings.tolist(),
        "num_strings": int(len(strings)),
        "dimension": int(len(strings) ** 2),
        "energy": sqd_energy if completed else None,
        "error": error if completed else None,
        "absolute_error": abs(error) if completed else None,
        "bound_violation": bool(completed and error < -BOUND_TOLERANCE),
        "dense_energy": dense_energy,
        "sqd_dense_agreement": agreement,
        "spin_square": float(spin_square),
        "lowest_gap": (
            float(eigenvalues[1] - eigenvalues[0]) if len(eigenvalues) > 1 else None
        ),
        "seconds": {"sqd": sqd_seconds, "dense_check": dense_seconds},
    }
