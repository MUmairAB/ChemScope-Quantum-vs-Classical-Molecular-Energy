"""Bit conventions with asymmetric strings and the qubit/determinant Hamiltonian agreement."""

import numpy as np
import pytest

from chemscope.qubits import (
    check_qubit_hamiltonian,
    compose_outcome,
    hartree_fock_string,
    sector_outcomes,
    split_outcomes,
)


def test_alpha_block_is_on_the_right_of_displayed_bitstrings():
    outcome = compose_outcome(alpha_string=0b0011, beta_string=0b0101, num_orbitals=4)
    alpha_strings, beta_strings = split_outcomes(np.array([outcome]), 4)

    assert format(outcome, "08b") == "01010011"
    assert (alpha_strings[0], beta_strings[0]) == (3, 5)


def test_hartree_fock_strings_fill_the_lowest_orbitals():
    assert hartree_fock_string(2) == 0b11
    assert hartree_fock_string(3) == 0b111


def test_sector_outcomes_follow_pyscf_row_major_alpha_beta_order(h4):
    outcomes = sector_outcomes(h4["instance"])

    assert len(outcomes) == 36
    assert format(outcomes[0], "08b") == "00110011"
    # Second entry keeps alpha at the HF string and advances the beta string.
    assert outcomes[1] == compose_outcome(3, 5, 4)


def test_qubit_hamiltonian_equals_determinant_hamiltonian_on_the_sector(h4):
    assert (
        check_qubit_hamiltonian(h4["instance"], h4["hamiltonian"], h4["matrix"])
        <= 1e-10
    )


def test_a_perturbed_determinant_hamiltonian_is_rejected(h4):
    perturbed = h4["matrix"].copy()
    perturbed[0, 0] += 1e-6

    with pytest.raises(RuntimeError):
        check_qubit_hamiltonian(h4["instance"], h4["hamiltonian"], perturbed)
