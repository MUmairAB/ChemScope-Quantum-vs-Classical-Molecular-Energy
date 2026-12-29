"""Shared H₄ instance and circuits; building them once keeps the suite fast."""

import pytest

from chemscope.circuits import build_reference_ansatz, synthesize
from chemscope.molecules import build_instance, determinant_hamiltonian, exact_reference
from chemscope.qubits import qubit_hamiltonian


@pytest.fixture(scope="session")
def h4():
    instance = build_instance(4, 1.0)
    matrix = determinant_hamiltonian(instance)
    reference_ansatz = build_reference_ansatz(instance)
    return {
        "instance": instance,
        "matrix": matrix,
        "reference": exact_reference(instance, matrix),
        "hamiltonian": qubit_hamiltonian(instance),
        "reference_ansatz": reference_ansatz,
        "synthesized": synthesize(reference_ansatz),
    }
