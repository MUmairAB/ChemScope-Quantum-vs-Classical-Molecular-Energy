"""Check the spin expectation and exchange-parity helpers."""

import numpy as np
import pytest

from numpy_projector import ProjectorInputError, sector_strings
from numpy_projector.spin import (
    exchange_blocks,
    exchange_eigenvalues_in_space,
    exchange_parity_weights,
    spin_raise,
    spin_square_expectation,
    spin_square_in_space,
)
from reference_tools import embed_sector_state, spin_operators

SPIN_LIMIT = 1e-8  # dimensionless
TWO_ORBITAL_STRINGS = [1, 2]  # one electron per spin in two orbitals
ROOT_HALF = np.sqrt(0.5)


@pytest.mark.parametrize(
    "coefficients, expected",
    [
        (np.array([[1, 0], [0, 0]]), 0.0),  # closed shell in orbital 0
        (ROOT_HALF * np.array([[0, 1], [1, 0]]), 0.0),  # open-shell singlet
        (ROOT_HALF * np.array([[0, 1], [-1, 0]]), 2.0),  # triplet, M_s = 0
        (np.array([[0, np.cos(0.3)], [np.sin(0.3), 0]]), 1 - np.sin(0.6)),
        (ROOT_HALF * np.array([[0, 1], [1j, 0]]), 1.0),
        (np.exp(0.4j) * ROOT_HALF * np.array([[0, 1], [-1, 0]]), 2.0),
    ],
)
def test_analytic_two_orbital_spin(coefficients, expected):
    value = spin_square_expectation(
        coefficients, TWO_ORBITAL_STRINGS, TWO_ORBITAL_STRINGS, 2
    )
    assert abs(value - expected) <= SPIN_LIMIT


def test_random_states_match_dense_jordan_wigner_s_squared():
    num_orbitals, strings = 3, sector_strings(3, 2)
    s_squared = spin_operators(num_orbitals)["s_squared"]
    rng = np.random.default_rng(20261005)
    for _ in range(5):
        state = rng.normal(size=9) + 1j * rng.normal(size=9)
        state /= np.linalg.norm(state)
        dense_state = embed_sector_state(state, strings, num_orbitals)
        expected = float(np.vdot(dense_state, s_squared @ dense_state).real)
        value = spin_square_expectation(state, strings, strings, num_orbitals)
        assert abs(value - expected) <= SPIN_LIMIT


def test_spin_raise_matches_dense_s_plus_amplitudes():
    num_orbitals, strings = 3, sector_strings(3, 2)
    operators = spin_operators(num_orbitals)
    rng = np.random.default_rng(7)
    state = rng.normal(size=9) + 1j * rng.normal(size=9)
    dense_raised = operators["s_plus"] @ embed_sector_state(state, strings, 3)
    outcomes, raised = spin_raise(state, strings, strings, num_orbitals)

    assert np.max(np.abs(raised - dense_raised[outcomes])) <= 1e-14
    unreached = np.delete(dense_raised, outcomes)
    assert np.max(np.abs(unreached)) == 0.0


def test_unnormalized_state_is_refused():
    with pytest.raises(ProjectorInputError, match="not normalized"):
        spin_square_expectation(
            np.array([[1.0, 0], [0, 1.0]]), TWO_ORBITAL_STRINGS, TWO_ORBITAL_STRINGS, 2
        )


@pytest.mark.parametrize("amplitude", [np.nan, np.inf, complex(0, np.nan)])
def test_non_finite_state_is_refused_even_on_a_closed_shell(amplitude):
    # A closed shell contributes nothing to S+, so NaN can otherwise return spin 0.
    with pytest.raises(ProjectorInputError, match="non-finite"):
        spin_square_expectation([amplitude, 0, 0, 0], [1, 2], [1, 2], 2)


def test_spin_range_over_a_degenerate_space():
    closed_shell = np.array([1, 0, 0, 0], dtype=complex)
    triplet = ROOT_HALF * np.array([0, 1, -1, 0], dtype=complex)
    values = spin_square_in_space(
        np.column_stack([closed_shell, triplet]), [1, 2], [1, 2], 2
    )
    assert np.max(np.abs(values - [0.0, 2.0])) <= SPIN_LIMIT


def test_exchange_parity_weights_and_space_eigenvalues():
    singlet = ROOT_HALF * np.array([0, 1, 1, 0])
    triplet = ROOT_HALF * np.array([0, 1, -1, 0])
    singlet_weights = exchange_parity_weights(singlet, 2)
    assert abs(singlet_weights["even_weight"] - 1.0) <= 1e-15
    assert singlet_weights["odd_weight"] == 0.0
    mixed = exchange_parity_weights(np.array([0, 1, 0, 0]), 2)
    assert mixed == {"even_weight": 0.5, "odd_weight": 0.5}
    values = exchange_eigenvalues_in_space(np.column_stack([singlet, triplet]), 2)
    assert np.max(np.abs(values - [-1.0, 1.0])) <= 1e-15


def test_exchange_blocks_split_a_symmetric_matrix():
    rng = np.random.default_rng(3)
    num_strings = 4
    dimension = num_strings**2
    permutation = np.arange(dimension).reshape(num_strings, num_strings).T.ravel()
    raw = rng.normal(size=(dimension, dimension))
    raw = raw + raw.T
    # Averaging with T M T makes the matrix commute with exchange exactly.
    matrix = (raw + raw[np.ix_(permutation, permutation)]) / 2
    blocks = exchange_blocks(matrix, num_strings)

    assert blocks["commutator_residual"] == 0.0
    assert (blocks["even_dimension"], blocks["odd_dimension"]) == (10, 6)
    combined = np.sort(
        np.concatenate([blocks["even_eigenvalues"], blocks["odd_eigenvalues"]])
    )
    assert np.max(np.abs(combined - np.linalg.eigvalsh(matrix))) <= 1e-12


def test_exchange_blocks_report_a_broken_symmetry():
    matrix = np.diag([0.0, 1.0, 2.0, 3.0])  # (0,1) and (1,0) differ
    assert exchange_blocks(matrix, 2)["commutator_residual"] == 1.0
