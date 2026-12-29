"""Spin and alpha/beta exchange diagnostics in the determinant basis, using NumPy only.

Determinants follow the Jordan–Wigner convention of the archived qubit Hamiltonian:
``|x> = prod_q (a_q^dagger)^(x_q) |vac>`` with the lowest qubit leftmost, so a creation
or annihilation operator on qubit q carries the sign (-1)^(occupied qubits below q).
Alpha orbital p is qubit p and beta orbital p is qubit n + p.
"""

import numpy as np

from .sector import ProjectorInputError, popcount

# Dimensionless; |<psi|psi> - 1| allowed before a spin expectation is evaluated.
NORMALIZATION_TOLERANCE = 1e-12


def determinant_strings(alpha_strings, beta_strings) -> tuple[np.ndarray, np.ndarray]:
    """Alpha and beta string of each flat determinant index i * len(beta) + j."""
    alpha_strings = np.asarray(alpha_strings, dtype=np.int64)
    beta_strings = np.asarray(beta_strings, dtype=np.int64)
    return (
        np.repeat(alpha_strings, len(beta_strings)),
        np.tile(beta_strings, len(alpha_strings)),
    )


def spin_raise(vectors, alpha_strings, beta_strings, num_orbitals: int) -> tuple:
    """Apply S+ = sum_p a+_(p alpha) a_(p beta) to columns of ``vectors``.

    ``vectors`` has one row per determinant, in alpha-outer order. Returns the reached
    outcomes ``(beta' << n) | alpha'`` in ascending order and their amplitudes, one row
    each. No other determinant is reached, so norms and overlaps here are exact.
    """
    vectors = np.asarray(vectors, dtype=np.complex128)
    alpha, beta = determinant_strings(alpha_strings, beta_strings)
    if vectors.shape[0] != alpha.size:
        raise ProjectorInputError(
            f"Vectors have {vectors.shape[0]} rows for {alpha.size} determinants"
        )

    target_keys, source_rows, signs = [], [], []
    alpha_counts = popcount(alpha)
    for orbital in range(num_orbitals):
        bit = 1 << orbital
        below = bit - 1
        active = np.flatnonzero(((beta & bit) != 0) & ((alpha & bit) == 0))
        # a_(p beta) passes every alpha qubit and the beta qubits below p; then
        # a+_(p alpha) passes the alpha qubits below p.
        exponent = (
            alpha_counts[active]
            + popcount(beta[active] & below)
            + popcount(alpha[active] & below)
        )
        target_keys.append(
            ((beta[active] & ~bit) << num_orbitals) | (alpha[active] | bit)
        )
        source_rows.append(active)
        signs.append(1 - 2 * (exponent & 1))

    target_keys = np.concatenate(target_keys)
    raised_shape = (0,) + vectors.shape[1:]
    if target_keys.size == 0:
        return target_keys, np.zeros(raised_shape, dtype=np.complex128)
    unique_keys, target_rows = np.unique(target_keys, return_inverse=True)
    raised = np.zeros((unique_keys.size,) + vectors.shape[1:], dtype=np.complex128)
    contributions = vectors[np.concatenate(source_rows)]
    signs = np.concatenate(signs).reshape((-1,) + (1,) * (vectors.ndim - 1))
    np.add.at(raised, target_rows, signs * contributions)
    return unique_keys, raised


def spin_projection(alpha_strings, beta_strings) -> float:
    """S_z = (N_alpha - N_beta) / 2, shared by every determinant of one sector."""
    alpha_counts = popcount(np.asarray(alpha_strings, dtype=np.int64))
    beta_counts = popcount(np.asarray(beta_strings, dtype=np.int64))
    if np.unique(alpha_counts).size != 1 or np.unique(beta_counts).size != 1:
        raise ProjectorInputError("All strings of one spin need equal electron counts")
    return (int(alpha_counts[0]) - int(beta_counts[0])) / 2


def spin_square_expectation(
    state, alpha_strings, beta_strings, num_orbitals: int
) -> float:
    """<psi|S^2|psi> for a normalized state, using S^2 = S- S+ + S_z (S_z + 1).

    ``state`` is a flat vector in alpha-outer order or a matrix C[alpha, beta].
    """
    state = np.asarray(state, dtype=np.complex128).reshape(-1)
    if not np.all(np.isfinite(state)):
        raise ProjectorInputError("The state has non-finite amplitudes")
    norm_squared = float(np.vdot(state, state).real)
    if abs(norm_squared - 1.0) > NORMALIZATION_TOLERANCE:
        raise ProjectorInputError(
            f"The state is not normalized: <psi|psi> - 1 = {norm_squared - 1.0:.3e}"
        )
    _, raised = spin_raise(state, alpha_strings, beta_strings, num_orbitals)
    spin_z = spin_projection(alpha_strings, beta_strings)
    return float(np.vdot(raised, raised).real) + spin_z * (spin_z + 1)


def spin_square_in_space(
    orthonormal_vectors, alpha_strings, beta_strings, num_orbitals: int
) -> np.ndarray:
    """Eigenvalues of S^2 restricted to the span of orthonormal columns.

    For a degenerate eigenspace these bound <S^2> over every normalized vector in it.
    """
    _, raised = spin_raise(
        orthonormal_vectors, alpha_strings, beta_strings, num_orbitals
    )
    spin_z = spin_projection(alpha_strings, beta_strings)
    restricted = raised.conj().T @ raised
    restricted += spin_z * (spin_z + 1) * np.eye(restricted.shape[0])
    return np.linalg.eigvalsh(restricted)


def exchange_permutation(num_strings: int) -> np.ndarray:
    """Index map of T: determinant (i, j) to (j, i), so (T v)[k] = v[perm[k]]."""
    rows, columns = np.divmod(np.arange(num_strings * num_strings), num_strings)
    return columns * num_strings + rows


def exchange_parity_weights(state, num_strings: int) -> dict:
    """Squared norms of the exchange-even (C = C^T) and odd (C = -C^T) parts."""
    coefficients = np.asarray(state, dtype=np.complex128).reshape(
        num_strings, num_strings
    )
    even_part = (coefficients + coefficients.T) / 2
    odd_part = (coefficients - coefficients.T) / 2
    return {
        "even_weight": float(np.vdot(even_part, even_part).real),
        "odd_weight": float(np.vdot(odd_part, odd_part).real),
    }


def exchange_eigenvalues_in_space(orthonormal_vectors, num_strings: int) -> np.ndarray:
    """Eigenvalues of T restricted to a span: +1 per even and -1 per odd direction."""
    vectors = np.asarray(orthonormal_vectors, dtype=np.complex128)
    exchanged = vectors[exchange_permutation(num_strings)]
    return np.linalg.eigvalsh(vectors.conj().T @ exchanged)


def exchange_blocks(matrix, num_strings: int) -> dict:
    """Exchange-even and exchange-odd blocks of a shared-string determinant matrix.

    Orthonormal real bases: e_ii and (e_ij + e_ji)/sqrt(2) span C = C^T, and
    (e_ij - e_ji)/sqrt(2) spans C = -C^T, for i < j. If the matrix commutes with T,
    these blocks hold every eigenvalue. This is a diagnostic, never a solve constraint.
    """
    matrix = np.asarray(matrix)
    dimension = num_strings * num_strings
    permutation = exchange_permutation(num_strings)
    commutator_residual = float(
        np.max(np.abs(matrix - matrix[np.ix_(permutation, permutation)]))
    )

    upper_rows, upper_columns = np.triu_indices(num_strings, k=1)
    pair_index = upper_rows * num_strings + upper_columns
    swapped_index = upper_columns * num_strings + upper_rows
    num_pairs = upper_rows.size
    diagonal_index = np.arange(num_strings) * (num_strings + 1)
    half_root = 1 / np.sqrt(2)

    even_basis = np.zeros((dimension, num_strings + num_pairs))
    even_basis[diagonal_index, np.arange(num_strings)] = 1.0
    even_basis[pair_index, num_strings + np.arange(num_pairs)] = half_root
    even_basis[swapped_index, num_strings + np.arange(num_pairs)] = half_root
    odd_basis = np.zeros((dimension, num_pairs))
    odd_basis[pair_index, np.arange(num_pairs)] = half_root
    odd_basis[swapped_index, np.arange(num_pairs)] = -half_root

    even_block = even_basis.T @ matrix @ even_basis
    odd_block = odd_basis.T @ matrix @ odd_basis
    return {
        "commutator_residual": commutator_residual,
        "even_dimension": int(even_block.shape[0]),
        "odd_dimension": int(odd_block.shape[0]),
        "even_eigenvalues": np.linalg.eigvalsh(even_block),
        "odd_eigenvalues": (
            np.linalg.eigvalsh(odd_block) if num_pairs else np.zeros(0)
        ),
    }
