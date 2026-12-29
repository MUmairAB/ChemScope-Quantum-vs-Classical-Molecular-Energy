"""Jordan–Wigner conventions linking qubit outcomes, PySCF spin strings, and the Hamiltonian."""

import numpy as np
from qiskit.quantum_info import SparsePauliOp
from qiskit_nature.second_q.hamiltonians import ElectronicEnergy
from qiskit_nature.second_q.mappers import JordanWignerMapper

from chemscope.molecules import MolecularInstance

# Hartree; the qubit and determinant Hamiltonians must agree elementwise on the sector.
QUBIT_AGREEMENT = 1e-10


def qubit_hamiltonian(instance: MolecularInstance) -> SparsePauliOp:
    """Electronic Jordan–Wigner Hamiltonian; nuclear repulsion is added separately."""
    electronic_energy = ElectronicEnergy.from_raw_integrals(
        instance.one_body, instance.two_body
    )
    return JordanWignerMapper().map(electronic_energy.second_q_op())


def hartree_fock_string(num_occupied: int) -> int:
    """Lowest orbitals occupied; bit p of the integer is orbital p."""
    return (1 << num_occupied) - 1


def compose_outcome(alpha_string: int, beta_string: int, num_orbitals: int) -> int:
    """Alpha orbitals occupy qubits 0..n-1 (right half of a displayed bitstring)."""
    return (int(beta_string) << num_orbitals) | int(alpha_string)


def split_outcomes(
    outcomes: np.ndarray, num_orbitals: int
) -> tuple[np.ndarray, np.ndarray]:
    outcomes = np.asarray(outcomes, dtype=np.int64)
    return outcomes & ((1 << num_orbitals) - 1), outcomes >> num_orbitals


def sector_outcomes(instance: MolecularInstance) -> np.ndarray:
    """Outcome integers of the fixed sector in PySCF row-major (alpha, beta) order."""
    strings = instance.spin_strings
    return np.array(
        [
            compose_outcome(alpha, beta, instance.num_orbitals)
            for alpha in strings
            for beta in strings
        ],
        dtype=np.int64,
    )


def check_qubit_hamiltonian(
    instance: MolecularInstance,
    hamiltonian: SparsePauliOp,
    determinant_matrix: np.ndarray,
) -> float:
    """Return the sector discrepancy; raise if the two representations disagree."""
    indices = sector_outcomes(instance)
    sector_block = hamiltonian.to_matrix(sparse=True)[
        np.ix_(indices, indices)
    ].toarray()
    discrepancy = float(np.max(np.abs(sector_block - determinant_matrix)))
    if discrepancy > QUBIT_AGREEMENT:
        raise RuntimeError(
            "The qubit Hamiltonian disagrees with the determinant Hamiltonian."
        )
    return discrepancy
