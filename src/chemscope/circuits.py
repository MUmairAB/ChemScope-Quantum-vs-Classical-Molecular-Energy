"""Hartree–Fock-referenced singles/paired-doubles circuit, its synthesis, and its classical fit."""

from collections.abc import Callable
from time import perf_counter

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_nature.second_q.circuit.library import UCC, HartreeFock
from qiskit_nature.second_q.mappers import JordanWignerMapper
from scipy.optimize import minimize

from chemscope.molecules import MolecularInstance

SYNTHESIS_BASIS = ("cx", "rz", "sx", "x")
SYNTHESIS_OPTIMIZATION_LEVEL = 1
SYNTHESIS_SEED = 0
MAX_CALLS_PER_START = 2000  # revision 1: development budget study, before evaluation
COBYLA_RHOBEG = 0.2
COBYLA_TOL = 1e-6
PERTURBATION_SEED = 901
PERTURBATION_SCALE = 0.05
FIT_TIME_LIMIT_SECONDS = 900.0
PROBABILITY_TOLERANCE = 1e-12
IMAGINARY_TOLERANCE = 1e-10


class FitTimeLimitReached(Exception):
    """The shared 15-minute preparation limit expired; the fit is a recorded failure."""


class CallBudgetExhausted(Exception):
    """A start requested more objective calls than its frozen budget."""


def excitation_list(
    num_orbitals: int, num_electrons: tuple[int, int]
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Frozen order: alpha singles, beta singles, then paired doubles, each lexicographic in (i, a)."""
    num_alpha, num_beta = num_electrons
    if num_alpha != num_beta:
        raise ValueError("Paired doubles require a closed-shell reference.")
    occupied = range(num_alpha)
    virtual = range(num_alpha, num_orbitals)
    alpha_singles = [((i,), (a,)) for i in occupied for a in virtual]
    beta_singles = [
        ((num_orbitals + i,), (num_orbitals + a,)) for i in occupied for a in virtual
    ]
    paired_doubles = [
        ((i, num_orbitals + i), (a, num_orbitals + a))
        for i in occupied
        for a in virtual
    ]
    return alpha_singles + beta_singles + paired_doubles


def build_reference_ansatz(instance: MolecularInstance) -> QuantumCircuit:
    """Unsynthesized Qiskit Nature circuit, archived and used for equivalence checks."""
    mapper = JordanWignerMapper()
    excitations = excitation_list(instance.num_orbitals, instance.num_electrons)
    return UCC(
        instance.num_orbitals,
        instance.num_electrons,
        excitations=lambda num_spatial_orbitals, num_particles: excitations,
        qubit_mapper=mapper,
        initial_state=HartreeFock(
            instance.num_orbitals, instance.num_electrons, mapper
        ),
    )


def synthesize(ansatz: QuantumCircuit) -> QuantumCircuit:
    """Frozen synthesis with symbolic parameters; this is the circuit every method uses."""
    synthesized = transpile(
        ansatz,
        basis_gates=list(SYNTHESIS_BASIS),
        optimization_level=SYNTHESIS_OPTIMIZATION_LEVEL,
        seed_transpiler=SYNTHESIS_SEED,
    )
    if [parameter.name for parameter in synthesized.parameters] != [
        parameter.name for parameter in ansatz.parameters
    ]:
        raise RuntimeError("Synthesis changed the parameter order.")
    if synthesized.num_qubits != ansatz.num_qubits:
        raise RuntimeError("Synthesis changed the number of qubits.")
    return synthesized


def circuit_state(circuit: QuantumCircuit, parameters: np.ndarray) -> Statevector:
    return Statevector(circuit.assign_parameters(np.asarray(parameters, dtype=float)))


def circuit_energy(
    circuit: QuantumCircuit,
    hamiltonian: SparsePauliOp,
    nuclear_repulsion: float,
    parameters: np.ndarray,
) -> float:
    """Ideal-statevector total energy in Hartree."""
    energy = circuit_state(circuit, parameters).expectation_value(hamiltonian)
    if not np.isfinite(energy) or abs(np.imag(energy)) > IMAGINARY_TOLERANCE:
        raise RuntimeError("The energy expectation is not a finite real number.")
    return float(np.real(energy)) + nuclear_repulsion


def fit_parameters(
    circuit: QuantumCircuit,
    hamiltonian: SparsePauliOp,
    nuclear_repulsion: float,
    *,
    checkpoint: Callable[[dict, dict], None] | None = None,
) -> tuple[dict, dict]:
    """Two COBYLA starts under per-start call budgets and one shared wall-clock limit.

    Each start's result is its lowest evaluated energy; the lower start is retained and
    ties keep the zero start. A time-limit expiry fails the whole fit without fallback.
    """
    started = perf_counter()
    num_parameters = circuit.num_parameters
    # SciPy's PRIMA COBYLA silently raises a smaller budget to n + 2 evaluations.
    if MAX_CALLS_PER_START < num_parameters + 2:
        raise ValueError("COBYLA needs at least num_parameters + 2 calls per start.")
    starts = {
        "zeros": np.zeros(num_parameters),
        "perturbed": np.random.default_rng(PERTURBATION_SEED).normal(
            0.0, PERTURBATION_SCALE, num_parameters
        ),
    }
    start_records, traces = [], {}
    fit = {
        "settings": {
            "optimizer": "scipy.optimize.minimize COBYLA (PRIMA implementation)",
            "max_calls_per_start": MAX_CALLS_PER_START,
            "rhobeg": COBYLA_RHOBEG,
            "tol": COBYLA_TOL,
            "perturbation_seed": PERTURBATION_SEED,
            "perturbation_scale": PERTURBATION_SCALE,
            "time_limit_seconds": FIT_TIME_LIMIT_SECONDS,
        },
        "starts": start_records,
    }
    for start_name, initial_parameters in starts.items():
        calls_parameters, calls_energy, calls_elapsed = [], [], []
        unexpected_error = None

        def objective(parameters: np.ndarray) -> float:
            if len(calls_energy) >= MAX_CALLS_PER_START:
                raise CallBudgetExhausted(
                    f"{start_name} exceeded {MAX_CALLS_PER_START} calls."
                )
            if perf_counter() - started > FIT_TIME_LIMIT_SECONDS:
                raise FitTimeLimitReached("The 15-minute preparation limit expired.")
            energy = circuit_energy(circuit, hamiltonian, nuclear_repulsion, parameters)
            calls_parameters.append(np.array(parameters, dtype=float))
            calls_energy.append(energy)
            calls_elapsed.append(perf_counter() - started)
            if calls_elapsed[-1] > FIT_TIME_LIMIT_SECONDS:
                raise FitTimeLimitReached(
                    "The last objective exceeded the preparation limit."
                )
            return energy

        start_record = {
            "start": start_name,
            "initial_parameters": initial_parameters.tolist(),
        }
        try:
            result = minimize(
                objective,
                initial_parameters,
                method="COBYLA",
                options={
                    "maxiter": MAX_CALLS_PER_START,
                    "rhobeg": COBYLA_RHOBEG,
                    "tol": COBYLA_TOL,
                },
            )
            start_record.update(
                status="completed", optimizer_message=str(result.message)
            )
        except FitTimeLimitReached as error:
            start_record.update(status="time_limit", optimizer_message=str(error))
        except CallBudgetExhausted as error:
            start_record.update(
                status="call_budget_exhausted", optimizer_message=str(error)
            )
        except (Exception, KeyboardInterrupt) as error:
            unexpected_error = error
            start_record.update(
                status=(
                    "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
                ),
                optimizer_message=f"{type(error).__name__}: {error}",
            )

        traces[start_name] = {
            "parameters": np.array(calls_parameters).reshape(-1, num_parameters),
            "energies": np.array(calls_energy),
            "elapsed_seconds": np.array(calls_elapsed),
        }
        if calls_energy:
            best_call = int(np.argmin(calls_energy))
            start_record.update(
                calls=len(calls_energy),
                best_call=best_call,
                best_energy=float(calls_energy[best_call]),
                best_parameters=calls_parameters[best_call].tolist(),
                first_energy=float(calls_energy[0]),
            )
        else:
            start_record.update(calls=0, best_energy=None)
        start_records.append(start_record)
        fit["seconds"] = perf_counter() - started
        if checkpoint is not None:
            checkpoint_status = (
                "running"
                if start_record["status"] == "completed"
                else start_record["status"]
            )
            checkpoint(fit | {"status": checkpoint_status, "parameters": None}, traces)
        if unexpected_error is not None:
            # Preserve completed calls before allowing cancellation or an error to propagate.
            raise unexpected_error
        if start_record["status"] == "time_limit":
            break

    fit["seconds"] = perf_counter() - started
    if any(record["status"] == "time_limit" for record in start_records):
        return (
            fit | {"status": "failed", "failure": "time_limit", "parameters": None},
            traces,
        )
    if any(record["status"] != "completed" for record in start_records):
        return (
            fit | {"status": "failed", "failure": "call_budget", "parameters": None},
            traces,
        )

    # Strict comparison keeps the zero start when the two starts tie.
    chosen = start_records[0]
    for record in start_records[1:]:
        if record["best_energy"] < chosen["best_energy"]:
            chosen = record
    return (
        fit
        | {
            "status": "completed",
            "chosen_start": chosen["start"],
            "energy": chosen["best_energy"],
            "parameters": chosen["best_parameters"],
        },
        traces,
    )


def outcome_probabilities(state: Statevector) -> np.ndarray:
    """Born probabilities indexed by outcome integer (qubit 0 is the least significant bit)."""
    probabilities = np.abs(state.data) ** 2
    total = float(np.sum(probabilities))
    if (
        not np.all(np.isfinite(probabilities))
        or abs(total - 1.0) > PROBABILITY_TOLERANCE
    ):
        raise RuntimeError("Statevector probabilities are not finite and normalized.")
    return probabilities / total


def resource_counts(circuit: QuantumCircuit) -> dict:
    operation_counts = {name: int(count) for name, count in circuit.count_ops().items()}
    return {
        "basis_gates": list(SYNTHESIS_BASIS),
        "optimization_level": SYNTHESIS_OPTIMIZATION_LEVEL,
        "seed_transpiler": SYNTHESIS_SEED,
        "num_qubits": circuit.num_qubits,
        "num_parameters": circuit.num_parameters,
        "depth": circuit.depth(),
        "size": circuit.size(),
        "operation_counts": operation_counts,
        "two_qubit_gates": operation_counts.get("cx", 0),
        "meaning": "logical gates in a Qiskit basis; not IonQ native or compiled cost",
    }
