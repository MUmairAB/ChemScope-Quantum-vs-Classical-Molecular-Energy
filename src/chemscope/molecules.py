"""Linear hydrogen chains, canonical RHF integrals, CISD weights, and exact sector references."""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from pyscf import ao2mo, ci, fci, gto, scf
from pyscf.fci import cistring, direct_spin1, spin_op

BASIS = "sto-3g"
SCF_TOLERANCE = 1e-12
CISD_TOLERANCE = 1e-10
FCI_TOLERANCE = 1e-12
# Hartree; the dense sector eigenvalue and PySCF's FCI solver must agree this closely.
REFERENCE_AGREEMENT = 1e-9
SYMMETRY_TOLERANCE = 1e-12


@dataclass
class MolecularInstance:
    """One neutral linear Hₙ geometry in canonical RHF orbitals, in Hartree units."""

    num_atoms: int
    spacing_angstrom: float
    num_orbitals: int
    num_electrons: tuple[int, int]
    nuclear_repulsion: float
    hf_energy: float
    orbital_energies: np.ndarray
    orbital_coefficients: np.ndarray
    one_body: np.ndarray
    two_body: np.ndarray  # chemists' (pq|rs), shape (n, n, n, n)
    mean_field: object = field(repr=False)
    seconds: dict = field(default_factory=dict)

    @property
    def instance_id(self) -> str:
        return f"h{self.num_atoms}-r{round(1000 * self.spacing_angstrom):04d}"

    @property
    def spin_strings(self) -> np.ndarray:
        """Every alpha (equal to beta) occupation string, in PySCF address order."""
        return cistring.make_strings(range(self.num_orbitals), self.num_electrons[0])

    def record(self) -> dict:
        return {
            "instance_id": self.instance_id,
            "num_atoms": self.num_atoms,
            "spacing_angstrom": self.spacing_angstrom,
            "geometry_angstrom": [
                [0.0, 0.0, index * self.spacing_angstrom]
                for index in range(self.num_atoms)
            ],
            "basis": BASIS,
            "num_orbitals": self.num_orbitals,
            "num_electrons": list(self.num_electrons),
            "nuclear_repulsion": self.nuclear_repulsion,
            "hf_energy": self.hf_energy,
            "orbital_energies": self.orbital_energies.tolist(),
            "seconds": self.seconds,
        }


def build_instance(num_atoms: int, spacing_angstrom: float) -> MolecularInstance:
    """Run RHF for atoms at (0, 0, i·r) Å and transform integrals to its canonical orbitals."""
    if isinstance(num_atoms, bool) or num_atoms < 2 or num_atoms % 2:
        raise ValueError(
            "Use an even number of hydrogen atoms for a closed-shell chain."
        )
    if not 0 < spacing_angstrom < 10:
        raise ValueError("Spacing must be a positive distance in Angstrom.")

    started = perf_counter()
    molecule = gto.M(
        atom=[
            ("H", (0.0, 0.0, index * spacing_angstrom)) for index in range(num_atoms)
        ],
        basis=BASIS,
        unit="Angstrom",
        charge=0,
        spin=0,
        verbose=0,
    )
    mean_field = scf.RHF(molecule)
    mean_field.conv_tol = SCF_TOLERANCE
    mean_field.kernel()
    if not mean_field.converged:
        raise RuntimeError("RHF did not converge; the instance is a recorded failure.")
    scf_seconds = perf_counter() - started

    # PySCF returns canonical orbitals in ascending energy; every method shares this basis.
    orbital_energies = np.asarray(mean_field.mo_energy, dtype=float)
    if np.any(np.diff(orbital_energies) < 0):
        raise RuntimeError("Canonical orbitals are not in ascending energy order.")
    coefficients = np.asarray(mean_field.mo_coeff, dtype=float)
    num_orbitals = coefficients.shape[1]
    one_body = coefficients.T @ mean_field.get_hcore() @ coefficients
    two_body = ao2mo.restore(1, ao2mo.full(molecule, coefficients), num_orbitals)
    if not np.allclose(one_body, one_body.T, atol=SYMMETRY_TOLERANCE, rtol=0):
        raise RuntimeError("The one-electron integrals are not symmetric.")
    if not np.allclose(
        two_body, two_body.transpose(2, 3, 0, 1), atol=SYMMETRY_TOLERANCE, rtol=0
    ):
        raise RuntimeError(
            "The two-electron integrals lack (pq|rs) = (rs|pq) symmetry."
        )

    return MolecularInstance(
        num_atoms=num_atoms,
        spacing_angstrom=float(spacing_angstrom),
        num_orbitals=num_orbitals,
        num_electrons=(num_atoms // 2, num_atoms // 2),
        nuclear_repulsion=float(molecule.energy_nuc()),
        hf_energy=float(mean_field.e_tot),
        orbital_energies=orbital_energies,
        orbital_coefficients=coefficients,
        one_body=one_body,
        two_body=two_body,
        mean_field=mean_field,
        seconds={"rhf_and_integrals": perf_counter() - started, "rhf": scf_seconds},
    )


def determinant_hamiltonian(instance: MolecularInstance) -> np.ndarray:
    """Dense electronic Hamiltonian over the full fixed sector, row-major in (alpha, beta)."""
    num_strings = len(instance.spin_strings)
    dimension = num_strings * num_strings
    # PySCF's FCI energy uses absorb_h1e with factor 0.5 before contract_2e.
    absorbed = direct_spin1.absorb_h1e(
        instance.one_body,
        instance.two_body,
        instance.num_orbitals,
        instance.num_electrons,
        0.5,
    )
    matrix = np.zeros((dimension, dimension))
    for column in range(dimension):
        unit_vector = np.zeros((num_strings, num_strings))
        unit_vector.flat[column] = 1.0
        matrix[:, column] = direct_spin1.contract_2e(
            absorbed, unit_vector, instance.num_orbitals, instance.num_electrons
        ).ravel()
    if not np.allclose(matrix, matrix.T, atol=SYMMETRY_TOLERANCE, rtol=0):
        raise RuntimeError("The determinant Hamiltonian is not symmetric.")
    return matrix


def exact_reference(
    instance: MolecularInstance, hamiltonian_matrix: np.ndarray
) -> dict:
    """Lowest sector energy from dense diagonalization, cross-checked with PySCF's FCI solver."""
    started = perf_counter()
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian_matrix)
    dense_energy = float(eigenvalues[0]) + instance.nuclear_repulsion
    dense_seconds = perf_counter() - started

    solver = fci.direct_spin1.FCI()
    solver.conv_tol = FCI_TOLERANCE
    solver_energy, _ = solver.kernel(
        instance.one_body,
        instance.two_body,
        instance.num_orbitals,
        instance.num_electrons,
        ecore=instance.nuclear_repulsion,
    )
    if not solver.converged:
        raise RuntimeError("PySCF's FCI solver did not converge.")
    if abs(dense_energy - solver_energy) > REFERENCE_AGREEMENT:
        raise RuntimeError("Dense and PySCF FCI reference energies disagree.")

    num_strings = len(instance.spin_strings)
    spin_square = spin_op.spin_square0(
        eigenvectors[:, 0].reshape(num_strings, num_strings),
        instance.num_orbitals,
        instance.num_electrons,
    )[0]
    return {
        "energy": dense_energy,
        "fci_solver_energy": float(solver_energy),
        "agreement": abs(dense_energy - float(solver_energy)),
        "spin_square": float(spin_square),
        "first_excitation_gap": float(eigenvalues[1] - eigenvalues[0]),
        "sector_dimension": int(hamiltonian_matrix.shape[0]),
        "seconds": {"dense": dense_seconds, "total": perf_counter() - started},
        "role": "scoring reference only; never used for fitting or selection",
    }


def cisd_string_weights(instance: MolecularInstance) -> dict:
    """Restricted CISD and its pooled alpha-plus-beta marginal weight for every spin string."""
    started = perf_counter()
    solver = ci.CISD(instance.mean_field)
    solver.conv_tol = CISD_TOLERANCE
    solver.verbose = 0
    solver.kernel()
    if not solver.converged:
        raise RuntimeError(
            "CISD did not converge; the CISD baseline is a recorded failure."
        )
    num_strings = len(instance.spin_strings)
    coefficients = np.asarray(
        ci.cisd.to_fcivec(solver.ci, instance.num_orbitals, sum(instance.num_electrons))
    ).reshape(num_strings, num_strings)

    # Rows index alpha strings and columns beta strings; pool both marginals per string.
    weights = coefficients**2 / np.sum(coefficients**2)
    pooled_weights = weights.sum(axis=1) + weights.sum(axis=0)
    return {
        "energy": float(solver.e_tot),
        "correlation_energy": float(solver.e_corr),
        "pooled_weights": {
            int(string): float(weight)
            for string, weight in zip(instance.spin_strings, pooled_weights)
        },
        "seconds": perf_counter() - started,
    }
