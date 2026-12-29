"""Check the NumPy solver on small analytic cases and on the saved H4 molecule."""

from functools import lru_cache
from itertools import combinations

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp

from numpy_projector import (
    FixedSectorHamiltonian,
    NonHermitianError,
    ProjectorInputError,
    determinant_outcomes,
    exchange_blocks,
    pauli_sum,
    project_selection,
    sector_strings,
    solve_selected_matrix,
)
from numpy_projector.projector import selected_matrix
from reference_tools import (
    creation,
    h4_instance,
    pauli_decompose,
    spin_operators,
)

ENERGY_LIMIT = 1e-8  # Ha
GAP_LIMIT = 2e-8  # Ha
SPIN_LIMIT = 1e-8
BOUND_LIMIT = 1e-9  # Ha
SAME_OPERATOR_LIMIT = 1e-12  # Ha
H4_STRINGS = [3, 5, 6, 9, 10, 12]
H6_STRINGS = [
    7,
    11,
    13,
    14,
    19,
    21,
    22,
    25,
    26,
    28,
    35,
    37,
    38,
    41,
    42,
    44,
    49,
    50,
    52,
    56,
]


def two_orbital_hamiltonian(kind: str):
    """Pauli terms of an explicit Jordan–Wigner Hamiltonian on 2 orbitals (4 qubits)."""
    up = [creation(p, 4) for p in range(2)]
    down = [creation(2 + p, 4) for p in range(2)]
    number = [[a @ a.conj().T for a in spin] for spin in (up, down)]
    double_occupancy = sum(number[0][p] @ number[1][p] for p in range(2))
    s_squared = spin_operators(2)["s_squared"]
    if kind == "hubbard":
        hopping = sum(
            spin[0] @ spin[1].conj().T + spin[1] @ spin[0].conj().T
            for spin in (up, down)
        )
        dense = -1.0 * hopping + 4.0 * double_occupancy
    elif kind == "ferromagnetic":
        dense = -s_squared
    elif kind == "degenerate":
        dense = -s_squared - 2.0 * double_occupancy
    labels, coefficients = pauli_decompose(dense, 4)
    return pauli_sum(labels, coefficients, 4)


def test_hubbard_dimer_has_an_even_singlet_minimum():
    result = project_selection(
        two_orbital_hamiltonian("hubbard"), [1, 2], 2, (1, 1), 0.0
    )
    assert (
        abs(result["electronic_energy_hartree"] - (2 - 2 * np.sqrt(2))) <= ENERGY_LIMIT
    )
    assert result["exchange_parity"]["ground_state_parity"] == "even"
    assert result["exchange_parity"]["ground_vector_consistent"]
    assert abs(result["spin_square"]) <= SPIN_LIMIT


def test_odd_minimum_is_found_and_even_only_restriction_would_miss_it():
    pauli = two_orbital_hamiltonian("ferromagnetic")
    result = project_selection(pauli, [1, 2], 2, (1, 1), 0.0)
    parity = result["exchange_parity"]

    assert abs(result["electronic_energy_hartree"] + 2.0) <= ENERGY_LIMIT
    assert result["ground_space_dimension"] == 1
    assert parity["ground_state_parity"] == "odd"
    assert abs(result["spin_square"] - 2.0) <= SPIN_LIMIT
    # Negative control: the exchange-even block alone has minimum 0, not -2.
    even_only = exchange_blocks(selected_matrix(pauli, np.array([1, 2]), 2), 2)
    assert abs(even_only["even_eigenvalues"][0]) <= ENERGY_LIMIT
    assert abs(parity["lowest_even_electronic"]) <= ENERGY_LIMIT


def test_explicit_degeneracy_is_reported_without_a_single_state_spin():
    result = project_selection(
        two_orbital_hamiltonian("degenerate"), [1, 2], 2, (1, 1), 0.0
    )
    parity = result["exchange_parity"]

    assert abs(result["electronic_energy_hartree"] + 2.0) <= ENERGY_LIMIT
    assert result["degenerate_ground_state"] and result["ground_space_dimension"] == 3
    assert abs(result["lowest_gap_hartree"]) <= ENERGY_LIMIT
    assert result["spin_square"] is None
    low, high = result["spin_square_range_over_ground_space"]
    assert abs(low) <= SPIN_LIMIT and abs(high - 2.0) <= SPIN_LIMIT
    assert parity["ground_state_parity"] == "degenerate_across_parities"
    assert parity["ground_space_parity"]["even_count"] == 2
    assert parity["ground_space_parity"]["odd_count"] == 1


def test_nuclear_repulsion_is_added_once_and_error_uses_the_reference():
    pauli = two_orbital_hamiltonian("hubbard")
    result = project_selection(pauli, [1, 2], 2, (1, 1), 0.75, reference_energy=-0.1)
    zero_offset = project_selection(pauli, [1, 2], 2, (1, 1), 0.0)

    assert (
        result["electronic_energy_hartree"] == zero_offset["electronic_energy_hartree"]
    )
    assert result["total_energy_hartree"] == result["electronic_energy_hartree"] + 0.75
    assert result["error_hartree"] == result["total_energy_hartree"] + 0.1
    assert (
        zero_offset["error_hartree"] is None and zero_offset["bound_violation"] is None
    )


def test_single_determinant_has_no_gap_and_no_odd_block():
    result = project_selection(two_orbital_hamiltonian("hubbard"), [2], 2, (1, 1), 0.0)
    assert result["dimension"] == 1 and result["lowest_gap_hartree"] is None
    assert result["exchange_parity"]["lowest_odd_electronic"] is None
    assert result["exchange_parity"]["ground_state_parity"] == "even"
    assert abs(result["spin_square"]) <= SPIN_LIMIT


def test_random_operator_subspaces_respect_the_variational_bound():
    rng = np.random.default_rng(20261005)
    labels = sorted({"".join(rng.choice(list("IXYZ"), size=6)) for _ in range(40)})
    pauli = pauli_sum(labels, rng.normal(size=len(labels)), 6)
    strings = [1, 2, 4]
    full = project_selection(pauli, strings, 3, (1, 1), 0.0)
    for size in (1, 2):
        for subset in combinations(strings, size):
            sub = project_selection(
                pauli, list(subset), 3, (1, 1), 0.0, full["total_energy_hartree"]
            )
            assert sub["error_hartree"] >= -BOUND_LIMIT and not sub["bound_violation"]


def test_selected_matrix_equals_a_slice_of_the_full_sector_exactly():
    rng = np.random.default_rng(11)
    labels = sorted({"".join(rng.choice(list("IXYZ"), size=8)) for _ in range(60)})
    pauli = pauli_sum(labels, rng.normal(size=len(labels)), 8)
    sector = FixedSectorHamiltonian(pauli, 4, (2, 2))
    for subset in ([3], [3, 12], [5, 6, 10], H4_STRINGS):
        direct = selected_matrix(pauli, np.array(subset), 4)
        assert np.array_equal(direct, sector.selected_matrix(np.array(subset)))


@pytest.mark.parametrize(
    "matrix, strings, error, message",
    [
        (np.zeros((4, 3)), [1, 2], ProjectorInputError, "shape"),
        (np.zeros((9, 9)), [1, 2], ProjectorInputError, "shape"),
        (np.full((4, 4), np.nan), [1, 2], ProjectorInputError, "non-finite"),
        (np.eye(4, dtype=bool), [1, 2], ProjectorInputError, "float or complex"),
        ([[1.0]], [1], ProjectorInputError, "float or complex"),
        (np.eye(4), [2, 1], ProjectorInputError, "sorted and unique"),
        (np.triu(np.ones((4, 4))), [1, 2], NonHermitianError, "not Hermitian"),
        (np.diag([1j, 0, 0, 0]), [1, 2], NonHermitianError, "not Hermitian"),
    ],
)
def test_invalid_matrices_are_refused(matrix, strings, error, message):
    with pytest.raises(error, match=message):
        solve_selected_matrix(matrix, strings, 2, (1, 1), 0.0)


def test_permitted_tiny_asymmetry_is_measured_and_reported():
    matrix = np.diag([0.0, 1.0, 2.0, 3.0]).astype(complex)
    matrix[0, 1] = 5e-13  # below the 1e-12 Ha limit; never symmetrized silently
    result = solve_selected_matrix(matrix, [1, 2], 2, (1, 1), 0.0)
    assert result["checks"]["hermiticity_residual_hartree"] == 5e-13


@pytest.mark.parametrize(
    "nuclear, reference, message",
    [(np.nan, None, "finite"), (0.0, np.inf, "finite"), (True, None, "real number")],
)
def test_non_finite_offsets_are_refused(nuclear, reference, message):
    with pytest.raises(ProjectorInputError, match=message):
        solve_selected_matrix(np.eye(4), [1, 2], 2, (1, 1), nuclear, reference)


def test_anti_hermitian_operator_and_qubit_mismatch_are_refused():
    with pytest.raises(NonHermitianError):
        project_selection(pauli_sum(["IIIZ"], [1j], 4), [1, 2], 2, (1, 1), 0.0)
    with pytest.raises(ProjectorInputError, match="do not match"):
        project_selection(pauli_sum(["IIIIIZ"], [1.0], 6), [1, 2], 2, (1, 1), 0.0)


@lru_cache(maxsize=None)
def prepared_h4() -> dict:
    instance = h4_instance()
    pauli = pauli_sum(
        instance["labels"], instance["coefficients"], 2 * instance["num_orbitals"]
    )
    sector = FixedSectorHamiltonian(
        pauli, instance["num_orbitals"], instance["num_electrons"]
    )
    full = sector.project(
        sector.strings, instance["nuclear_repulsion"], instance["reference"]["energy"]
    )
    return instance | {"pauli": pauli, "sector": sector, "full": full}


H4_SUBSPACES = [
    [3],
    [3, 5],
    [3, 5, 6],
    [3, 5, 6, 9],
    [3, 5, 6, 9, 10],
    [5, 6],
    [9, 10, 12],
    [12, 3, 3, 9],
]


def test_h4_full_sector_matches_the_archived_reference():
    molecule = prepared_h4()
    full, reference = molecule["full"], molecule["reference"]
    assert full["dimension"] == reference["sector_dimension"]
    assert abs(full["error_hartree"]) <= ENERGY_LIMIT
    gap_difference = full["lowest_gap_hartree"] - reference["first_excitation_gap"]
    assert abs(gap_difference) <= GAP_LIMIT
    assert full["ground_space_dimension"] == 1
    assert abs(full["spin_square"] - reference["spin_square"]) <= SPIN_LIMIT
    assert full["exchange_parity"]["ground_state_parity"] == "even"
    assert full["checks"]["hermiticity_residual_hartree"] <= 1e-12


def test_h4_hartree_fock_determinant_energy():
    molecule = prepared_h4()
    result = molecule["sector"].project(
        [3], molecule["nuclear_repulsion"], molecule["reference"]["energy"]
    )
    hf_energy = molecule["record"]["instance"]["hf_energy"]
    assert abs(result["total_energy_hartree"] - hf_energy) <= ENERGY_LIMIT


def test_h4_subspaces_interlace_and_respect_the_bound():
    molecule = prepared_h4()
    sector_list = molecule["sector"].strings.tolist()
    prefix_energies = []
    for subset in H4_SUBSPACES:
        result = molecule["sector"].project(
            subset,
            molecule["nuclear_repulsion"],
            molecule["full"]["total_energy_hartree"],
        )
        assert result["error_hartree"] >= -BOUND_LIMIT
        assert result["exchange_parity"]["commutator_residual"] <= 1e-12
        if result["selected_strings"] == sector_list[: result["num_strings"]]:
            prefix_energies.append(
                (result["num_strings"], result["total_energy_hartree"])
            )
    # Nested ascending prefixes: Cauchy interlacing makes the minimum non-increasing.
    prefix_energies.sort()
    assert len(prefix_energies) >= 5
    for (_, larger_energy), (_, smaller_energy) in zip(
        prefix_energies[1:], prefix_energies[:-1]
    ):
        assert larger_energy <= smaller_energy + BOUND_LIMIT


def test_h4_sector_matches_qiskit_sparse_matrix():
    """The same operator built by Qiskit is used only as a check."""
    molecule = prepared_h4()
    outcomes = determinant_outcomes(
        molecule["sector"].strings, molecule["num_orbitals"]
    )
    qiskit_operator = SparsePauliOp(molecule["labels"], molecule["coefficients"])
    block = qiskit_operator.to_matrix(sparse=True)[np.ix_(outcomes, outcomes)].toarray()
    assert np.max(np.abs(block - molecule["sector"].matrix)) <= SAME_OPERATOR_LIMIT


def test_h4_direct_and_sliced_matrices_are_identical():
    molecule = prepared_h4()
    for subset in H4_SUBSPACES:
        strings = np.array(sorted(set(subset)), dtype=np.int64)
        direct = selected_matrix(
            molecule["pauli"], strings, molecule["num_orbitals"]
        )
        assert np.array_equal(direct, molecule["sector"].selected_matrix(strings))


def test_h6_sector_strings_are_the_fixed_list():
    assert sector_strings(6, 3).tolist() == H6_STRINGS
    assert sector_strings(4, 2).tolist() == H4_STRINGS
