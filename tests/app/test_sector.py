"""Check the Pauli action, determinant order and input validation."""

from itertools import product

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp

from numpy_projector import (
    ProjectorInputError,
    UnsupportedSectorError,
    determinant_outcomes,
    pauli_sum,
    sector_strings,
    validate_selection,
)
from numpy_projector.sector import popcount
from reference_tools import kron_pauli, kron_pauli_sum

SCRAMBLED_BASIS = [5, 0, 6, 3, 1, 7, 2, 4]
SAME_OPERATOR_LIMIT = 1e-12  # Ha; same operator, only summation order differs


def projected_reference(dense: np.ndarray, basis) -> np.ndarray:
    return dense[np.ix_(basis, basis)]


def test_popcount_matches_python_bit_count():
    values = np.array([0, 1, 7, 255, 256, 2**31 - 1, 2**40 + 9, 2**62 - 1, 2**63 - 1])
    assert popcount(values).tolist() == [int(v).bit_count() for v in values.tolist()]


@pytest.mark.parametrize("label", ["IIX", "IYI", "ZII", "XYZ", "YIY", "ZZX"])
def test_single_pauli_on_scrambled_basis_matches_kronecker(label):
    matrix = pauli_sum([label], [1.0], 3).matrix_in_basis(SCRAMBLED_BASIS)
    expected = projected_reference(kron_pauli(label), SCRAMBLED_BASIS)
    assert np.array_equal(matrix, expected)


@pytest.mark.parametrize(
    "label, source, target, amplitude",
    [
        ("IIY", 0b000, 0b001, 1j),  # Y|0> = i|1> on qubit 0
        ("YII", 0b100, 0b000, -1j),  # Y|1> = -i|0> on qubit 2
        ("XYZ", 0b101, 0b011, -1j),  # Z gives -1, Y gives i, X flips qubit 2
    ],
)
def test_hand_derived_pauli_elements(label, source, target, amplitude):
    basis = [source, target]
    matrix = pauli_sum([label], [1.0], 3).matrix_in_basis(basis)
    assert matrix[1, 0] == amplitude


def test_complex_hermitian_sum_on_asymmetric_basis():
    labels, coefficients = ["IIY", "IIX", "ZII", "XYZ"], [0.7, 0.2, 0.5, -0.3]
    basis = [1, 0, 5, 3]
    matrix = pauli_sum(labels, coefficients, 3).matrix_in_basis(basis)
    dense = kron_pauli_sum(labels, coefficients)
    qiskit_dense = SparsePauliOp(labels, coefficients).to_matrix()

    assert (
        np.max(np.abs(matrix - projected_reference(dense, basis)))
        <= SAME_OPERATOR_LIMIT
    )
    assert (
        np.max(np.abs(matrix - projected_reference(qiskit_dense, basis)))
        <= SAME_OPERATOR_LIMIT
    )
    assert np.max(np.abs(matrix.imag)) > 0.5  # the Y phase survives
    assert np.array_equal(matrix, matrix.conj().T)


def test_reversed_labels_and_conjugated_phases_are_detected():
    labels, coefficients = ["IIY", "IXZ", "YZI"], [0.7, 0.2, 0.4]
    basis = [1, 0, 5, 3, 6]
    expected = projected_reference(kron_pauli_sum(labels, coefficients), basis)
    reversed_labels = [label[::-1] for label in labels]
    reversed_matrix = pauli_sum(reversed_labels, coefficients, 3).matrix_in_basis(basis)
    correct = pauli_sum(labels, coefficients, 3).matrix_in_basis(basis)

    assert np.max(np.abs(reversed_matrix - expected)) > 0.1
    assert np.max(np.abs(correct.conj() - expected)) > 0.1
    assert np.max(np.abs(correct - expected)) <= SAME_OPERATOR_LIMIT


@pytest.mark.parametrize("num_qubits", [4, 6])
def test_random_hermitian_sums_match_kronecker_and_qiskit(num_qubits):
    rng = np.random.default_rng(20261005)
    labels = sorted(
        {"".join(rng.choice(list("IXYZ"), size=num_qubits)) for _ in range(30)}
    )
    coefficients = rng.normal(size=len(labels))
    basis = rng.permutation(2**num_qubits)[: 2 ** (num_qubits - 1)]
    matrix = pauli_sum(labels, coefficients, num_qubits).matrix_in_basis(basis)
    kron_reference = projected_reference(kron_pauli_sum(labels, coefficients), basis)
    qiskit_reference = projected_reference(
        SparsePauliOp(labels, coefficients).to_matrix(), basis
    )

    assert np.max(np.abs(matrix - kron_reference)) <= SAME_OPERATOR_LIMIT
    assert np.max(np.abs(matrix - qiskit_reference)) <= SAME_OPERATOR_LIMIT


@pytest.mark.parametrize("num_orbitals, num_per_spin", [(3, 1), (4, 2), (6, 3)])
def test_sector_strings_ascending_and_complete(num_orbitals, num_per_spin):
    strings = sector_strings(num_orbitals, num_per_spin)
    expected = [
        value for value in range(2**num_orbitals) if value.bit_count() == num_per_spin
    ]
    assert strings.tolist() == expected


@pytest.mark.parametrize("num_orbitals, num_per_spin", [(3, 1), (4, 2)])
def test_determinant_outcomes_are_alpha_outer(num_orbitals, num_per_spin):
    strings = sector_strings(num_orbitals, num_per_spin)
    outcomes = determinant_outcomes(strings, num_orbitals)
    expected = [
        (beta << num_orbitals) | alpha for alpha, beta in product(strings, strings)
    ]
    assert outcomes.tolist() == expected

    # Independent route: filter every outcome by per-spin popcount, then sort.
    position = {int(string): index for index, string in enumerate(strings)}
    mask = (1 << num_orbitals) - 1
    sector = [
        outcome
        for outcome in range(2 ** (2 * num_orbitals))
        if (outcome & mask).bit_count() == num_per_spin
        and (outcome >> num_orbitals).bit_count() == num_per_spin
    ]
    sector.sort(key=lambda o: (position[o & mask], position[o >> num_orbitals]))
    assert outcomes.tolist() == sector


def test_alpha_operator_acts_on_rows_and_beta_operator_on_columns():
    num_orbitals, strings = 3, sector_strings(3, 1)
    outcomes = determinant_outcomes(strings, num_orbitals)
    # Z on alpha orbital 0 (qubit 0) and on beta orbital 0 (qubit 3).
    alpha_z = pauli_sum(["IIIIIZ"], [1.0], 6).matrix_in_basis(outcomes)
    beta_z = pauli_sum(["IIZIII"], [1.0], 6).matrix_in_basis(outcomes)
    alpha_diagonal = np.diag(alpha_z).real.reshape(3, 3)
    beta_diagonal = np.diag(beta_z).real.reshape(3, 3)
    expected_sign = np.array([-1.0, 1.0, 1.0])  # string 1 occupies orbital 0

    assert np.array_equal(alpha_diagonal, np.repeat(expected_sign[:, None], 3, axis=1))
    assert np.array_equal(beta_diagonal, np.repeat(expected_sign[None, :], 3, axis=0))

    # Negative control: composing alpha into the high qubits swaps the roles.
    swapped = np.array([(a << num_orbitals) | b for a, b in product(strings, strings)])
    swapped_z = pauli_sum(["IIIIIZ"], [1.0], 6).matrix_in_basis(swapped)
    assert not np.array_equal(swapped_z, alpha_z)


def test_selection_is_sorted_deduplicated_and_counted():
    strings, supplied = validate_selection([12, 3, 3, 9], 4, (2, 2))
    assert strings.tolist() == [3, 9, 12] and supplied == 4
    array_strings, _ = validate_selection(np.array([5, 3], dtype=np.uint8), 4, (2, 2))
    assert array_strings.dtype == np.int64 and array_strings.tolist() == [3, 5]


@pytest.mark.parametrize(
    "selection, message",
    [
        ([], "empty"),
        ([True], "integer"),
        ([np.True_], "integer"),
        ([3.0], "integer"),
        ([3.5], "integer"),
        (["3"], "integer"),
        ([None], "integer"),
        (np.array([3.0]), "integer dtype"),
        (np.array([True]), "integer dtype"),
        (np.array([[3]]), "1-D"),
        ("3", "list, tuple"),
        ({3}, "list, tuple"),
        ([-3], "outside"),
        ([16 + 3], "outside"),
        ([7], "electrons"),
        ([1], "electrons"),
    ],
)
def test_invalid_selections_are_refused(selection, message):
    with pytest.raises(ProjectorInputError, match=message):
        validate_selection(selection, 4, (2, 2))


@pytest.mark.parametrize(
    "num_orbitals, num_electrons, error, message",
    [
        (4, (2, 1), UnsupportedSectorError, "closed-shell"),
        (4, (3, 3, 3), ProjectorInputError, "pair"),
        (4, 2, ProjectorInputError, "pair"),
        (4, (5, 5), ProjectorInputError, "does not fit"),
        (4, (2.0, 2.0), ProjectorInputError, "integer"),
        (0, (0, 0), ProjectorInputError, "between"),
        (True, (1, 1), ProjectorInputError, "integer"),
        (32, (1, 1), ProjectorInputError, "between"),
    ],
)
def test_invalid_sectors_are_refused(num_orbitals, num_electrons, error, message):
    with pytest.raises(error, match=message):
        validate_selection([1], num_orbitals, num_electrons)


@pytest.mark.parametrize(
    "labels, coefficients, message",
    [
        ([], [], "non-empty"),
        (["IIX"], [1.0], "4 characters"),
        (["IIXa"], [1.0], "4 characters"),
        (["iixz"], [1.0], "4 characters"),
        ([b"IIXZ"], [1.0], "not str"),
        ("IIXZ", [1.0], "list or tuple"),
        (["IIXZ"], [1.0, 2.0], "shape"),
        (["IIXZ", "ZZZZ"], [1.0], "shape"),
        (["IIXZ"], [np.nan], "finite"),
        (["IIXZ"], [np.inf], "finite"),
        (["IIXZ"], [complex(1.0, -np.inf)], "finite"),
        (["IIXZ"], np.array([True]), "numeric dtype"),
        (["IIXZ"], np.array([None], dtype=object), "numeric dtype"),
        (["IIXZ"], np.array(["1.0"]), "numeric dtype"),
        (["IIXZ"], np.array([[1.0]]), "shape"),
        (np.array([["IIXZ"]]), [1.0], "1-D string"),
    ],
)
def test_malformed_pauli_inputs_are_refused(labels, coefficients, message):
    with pytest.raises(ProjectorInputError, match=message):
        pauli_sum(labels, coefficients, 4)


@pytest.mark.parametrize(
    "coefficients",
    [
        np.array([2**53 + 1, 0], dtype=np.int64),
        np.array([2**64 - 1, 0], dtype=np.uint64),
        [2**53 + 1, 0.5],
    ],
)
def test_integer_coefficient_precision_loss_is_refused(coefficients):
    with pytest.raises(ProjectorInputError, match="represented exactly"):
        pauli_sum(["II", "ZZ"], coefficients, 2)


def test_exactly_representable_large_integer_coefficient_is_kept():
    value = 2**53 + 2
    operator = pauli_sum(["II"], [value], 2)
    assert int(operator.coefficients[0].real) == value


def test_real_coefficients_widen_to_complex_without_change():
    terms = pauli_sum(np.array(["IIXZ", "YYII"]), np.array([0.25, -1]), 4)
    assert terms.coefficients.dtype == np.complex128
    assert terms.coefficients.tolist() == [0.25 + 0j, -1 + 0j]
    assert not terms.coefficients.flags.writeable


@pytest.mark.parametrize(
    "basis, message",
    [([], "non-empty"), ([1, 1], "distinct"), ([16], r"\[0, 2\*\*4\)"), ([1.0], "int")],
)
def test_invalid_basis_outcomes_are_refused(basis, message):
    with pytest.raises(ProjectorInputError, match=message):
        pauli_sum(["IIXZ"], [1.0], 4).matrix_in_basis(np.array(basis))
