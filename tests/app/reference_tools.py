"""Independent dense references for the focused tests; small systems only.

Nothing here imports the projector. Dense qubit matrices index basis states by the
outcome integer, so bit q of the index is qubit q.
"""

from functools import reduce
from itertools import product
import json
from pathlib import Path

import numpy as np

APP_FOLDER = Path(__file__).resolve().parents[2] / "app"

SINGLE_QUBIT = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
RAISING = np.array([[0, 0], [1, 0]], dtype=complex)  # |1><0|


def kron_pauli(label: str) -> np.ndarray:
    """Dense Pauli string; np.kron puts the leftmost character on the top qubit."""
    return reduce(np.kron, [SINGLE_QUBIT[character] for character in label])


def kron_pauli_sum(labels, coefficients) -> np.ndarray:
    return sum(c * kron_pauli(label) for label, c in zip(labels, coefficients))


def single_qubit_operator(matrix, qubit: int, num_qubits: int) -> np.ndarray:
    factors = [np.eye(2, dtype=complex)] * num_qubits
    factors[num_qubits - 1 - qubit] = matrix
    return reduce(np.kron, factors)


def creation(qubit: int, num_qubits: int) -> np.ndarray:
    """Jordan–Wigner a+_q = Z_0 ... Z_(q-1) |1><0|_q."""
    operator = single_qubit_operator(RAISING, qubit, num_qubits)
    for lower in range(qubit):
        operator = (
            single_qubit_operator(SINGLE_QUBIT["Z"], lower, num_qubits) @ operator
        )
    return operator


def spin_operators(num_orbitals: int) -> dict:
    """Dense S+, S-, S_z and S^2 = S- S+ + S_z^2 + S_z on 2n qubits."""
    num_qubits = 2 * num_orbitals
    up = [creation(p, num_qubits) for p in range(num_orbitals)]
    down = [creation(num_orbitals + p, num_qubits) for p in range(num_orbitals)]
    s_plus = sum(up[p] @ down[p].conj().T for p in range(num_orbitals))
    s_z = 0.5 * sum(
        up[p] @ up[p].conj().T - down[p] @ down[p].conj().T for p in range(num_orbitals)
    )
    s_minus = s_plus.conj().T
    return {
        "s_plus": s_plus,
        "s_z": s_z,
        "s_squared": s_minus @ s_plus + s_z @ s_z + s_z,
        "creation_alpha": up,
        "creation_beta": down,
    }


def pauli_decompose(matrix: np.ndarray, num_qubits: int) -> tuple[list, np.ndarray]:
    """Every Pauli term with nonzero coefficient Tr(P M) / 2^N (exact zeros dropped)."""
    labels, coefficients = [], []
    for characters in product("IXYZ", repeat=num_qubits):
        label = "".join(characters)
        coefficient = np.trace(kron_pauli(label) @ matrix) / 2**num_qubits
        if coefficient != 0:
            labels.append(label)
            coefficients.append(coefficient)
    return labels, np.array(coefficients, dtype=np.complex128)


def embed_sector_state(state, strings, num_orbitals: int) -> np.ndarray:
    """Place an alpha-outer determinant vector into the dense 2^(2n) space."""
    full = np.zeros(2 ** (2 * num_orbitals), dtype=complex)
    flat = np.asarray(state).reshape(-1)
    for index, (alpha, beta) in enumerate(product(strings, strings)):
        full[(beta << num_orbitals) | alpha] = flat[index]
    return full


def h4_instance() -> dict:
    """The saved H4 record and its Pauli terms, as used by the live experiment."""
    record = json.loads((APP_FOLDER / "chemscope_lab_input.json").read_text())
    hamiltonian = record["hamiltonian"]
    return {
        "record": record,
        "labels": hamiltonian["labels"],
        "coefficients": [complex(*value) for value in hamiltonian["coefficients"]],
        "num_orbitals": record["instance"]["num_orbitals"],
        "num_electrons": tuple(record["instance"]["num_electrons"]),
        "nuclear_repulsion": record["instance"]["nuclear_repulsion"],
        "reference": record["reference"],
    }
