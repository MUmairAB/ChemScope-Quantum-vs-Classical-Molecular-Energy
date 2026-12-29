"""Circuit checks against an independent PySCF fermion-operator construction."""

import warnings

import numpy as np
import pytest
from pyscf.fci import addons
from qiskit.quantum_info import Statevector
from scipy.sparse import SparseEfficiencyWarning

from chemscope import circuits
from chemscope.circuits import (
    circuit_energy,
    circuit_state,
    excitation_list,
    fit_parameters,
    outcome_probabilities,
    resource_counts,
)
from chemscope.qubits import sector_outcomes


def apply_fermion_operators(vector, operators, num_orbitals, num_electrons):
    """Apply (kind, spin_orbital) operators right to left with PySCF's string operators."""
    num_alpha, num_beta = num_electrons
    for kind, spin_orbital in reversed(operators):
        is_alpha, orbital = spin_orbital < num_orbitals, spin_orbital % num_orbitals
        if kind == "create":
            apply = addons.cre_a if is_alpha else addons.cre_b
            vector = apply(vector, num_orbitals, (num_alpha, num_beta), orbital)
            num_alpha, num_beta = (
                (num_alpha + 1, num_beta) if is_alpha else (num_alpha, num_beta + 1)
            )
        else:
            apply = addons.des_a if is_alpha else addons.des_b
            vector = apply(vector, num_orbitals, (num_alpha, num_beta), orbital)
            num_alpha, num_beta = (
                (num_alpha - 1, num_beta) if is_alpha else (num_alpha, num_beta - 1)
            )
    return vector


def fermion_route_state(instance, parameters):
    """exp(θ(D − D†)) per excitation with D = a†_occ … a_unocc …, applied in list order.

    For these generators G³ = −G, so exp(θG) = 1 + sin θ G + (1 − cos θ) G².
    """
    num_orbitals, num_electrons = instance.num_orbitals, instance.num_electrons
    num_strings = len(instance.spin_strings)
    vector = np.zeros((num_strings, num_strings))
    vector[0, 0] = 1.0  # Hartree–Fock is PySCF address 0 in both spins.

    def generator(state, excitation):
        occupied, unoccupied = excitation
        lowering = [("create", orbital) for orbital in occupied] + [
            ("annihilate", orbital) for orbital in unoccupied
        ]
        raising = [("create", orbital) for orbital in reversed(unoccupied)] + [
            ("annihilate", orbital) for orbital in reversed(occupied)
        ]
        return apply_fermion_operators(state, lowering, num_orbitals, num_electrons) - (
            apply_fermion_operators(state, raising, num_orbitals, num_electrons)
        )

    for excitation, theta in zip(
        excitation_list(num_orbitals, num_electrons), parameters
    ):
        first = generator(vector, excitation)
        second = generator(first, excitation)
        vector = vector + np.sin(theta) * first + (1 - np.cos(theta)) * second
    return vector


def test_excitation_order_is_frozen():
    assert excitation_list(4, (2, 2)) == [
        ((0,), (2,)), ((0,), (3,)), ((1,), (2,)), ((1,), (3,)),
        ((4,), (6,)), ((4,), (7,)), ((5,), (6,)), ((5,), (7,)),
        ((0, 4), (2, 6)), ((0, 4), (3, 7)), ((1, 5), (2, 6)), ((1, 5), (3, 7)),
    ]  # fmt: skip
    h6_excitations = excitation_list(6, (3, 3))
    assert len(h6_excitations) == 27
    assert h6_excitations[9] == ((6,), (9,))
    assert h6_excitations[-1] == ((2, 8), (5, 11))
    with pytest.raises(ValueError):
        excitation_list(4, (2, 1))


def test_synthesized_circuit_prepares_the_unsynthesized_ucc_state(h4):
    parameters = np.random.default_rng(11).normal(
        0.0, 0.3, h4["synthesized"].num_parameters
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SparseEfficiencyWarning)
        unsynthesized = Statevector(
            h4["reference_ansatz"].assign_parameters(parameters)
        )
    synthesized = circuit_state(h4["synthesized"], parameters)

    assert abs(np.vdot(unsynthesized.data, synthesized.data)) == pytest.approx(
        1.0, abs=1e-12
    )


def test_circuit_matches_independent_fermion_operator_construction(h4):
    instance = h4["instance"]
    parameters = np.random.default_rng(7).normal(
        0.0, 0.4, h4["synthesized"].num_parameters
    )
    amplitudes = circuit_state(h4["synthesized"], parameters).data
    num_strings = len(instance.spin_strings)
    circuit_sector = amplitudes[sector_outcomes(instance)].reshape(
        num_strings, num_strings
    )
    fermion_state = fermion_route_state(instance, parameters)
    phase = np.vdot(fermion_state.ravel(), circuit_sector.ravel())
    phase /= abs(phase)

    assert np.max(np.abs(circuit_sector - phase * fermion_state)) <= 1e-10
    fermion_energy = fermion_state.ravel() @ h4["matrix"] @ fermion_state.ravel()
    assert circuit_energy(
        h4["synthesized"], h4["hamiltonian"], instance.nuclear_repulsion, parameters
    ) == pytest.approx(fermion_energy + instance.nuclear_repulsion, abs=1e-10)


def test_circuit_conserves_alpha_and_beta_electron_numbers(h4):
    parameters = np.random.default_rng(3).normal(
        0.0, 0.5, h4["synthesized"].num_parameters
    )
    probabilities = outcome_probabilities(circuit_state(h4["synthesized"], parameters))
    outside_sector = np.delete(probabilities, sector_outcomes(h4["instance"]))

    assert outside_sector.sum() <= 1e-12


def test_zero_parameters_prepare_hartree_fock_with_the_rhf_energy(h4):
    instance = h4["instance"]
    zero = np.zeros(h4["synthesized"].num_parameters)
    probabilities = outcome_probabilities(circuit_state(h4["synthesized"], zero))

    assert probabilities[0b00110011] == pytest.approx(1.0, abs=1e-12)
    assert circuit_energy(
        h4["synthesized"], h4["hamiltonian"], instance.nuclear_repulsion, zero
    ) == pytest.approx(instance.hf_energy, abs=1e-9)


def test_fit_keeps_both_starts_within_their_call_budget(h4, monkeypatch):
    monkeypatch.setattr(circuits, "MAX_CALLS_PER_START", 15)
    instance = h4["instance"]
    fit, traces = fit_parameters(
        h4["synthesized"], h4["hamiltonian"], instance.nuclear_repulsion
    )

    assert fit["status"] == "completed"
    assert [start["start"] for start in fit["starts"]] == ["zeros", "perturbed"]
    assert all(start["calls"] <= 15 for start in fit["starts"])
    assert fit["starts"][0]["first_energy"] == pytest.approx(
        instance.hf_energy, abs=1e-9
    )
    assert fit["energy"] == min(start["best_energy"] for start in fit["starts"])
    assert fit["energy"] <= instance.hf_energy + 1e-12
    assert len(traces["zeros"]["energies"]) == fit["starts"][0]["calls"]
    assert traces["perturbed"]["parameters"].shape == (fit["starts"][1]["calls"], 12)
    assert fit["energy"] == pytest.approx(
        circuit_energy(
            h4["synthesized"],
            h4["hamiltonian"],
            instance.nuclear_repulsion,
            fit["parameters"],
        ),
        abs=1e-12,
    )


def test_fit_rejects_a_budget_that_cobyla_would_silently_raise(h4, monkeypatch):
    monkeypatch.setattr(circuits, "MAX_CALLS_PER_START", 13)

    with pytest.raises(ValueError):
        fit_parameters(
            h4["synthesized"], h4["hamiltonian"], h4["instance"].nuclear_repulsion
        )


def test_fit_time_limit_fails_without_fallback_parameters(h4, monkeypatch):
    monkeypatch.setattr(circuits, "FIT_TIME_LIMIT_SECONDS", -1.0)
    fit, _ = fit_parameters(
        h4["synthesized"], h4["hamiltonian"], h4["instance"].nuclear_repulsion
    )

    assert fit["status"] == "failed"
    assert fit["failure"] == "time_limit"
    assert fit["parameters"] is None


def test_last_objective_cannot_finish_beyond_the_time_limit(h4, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(circuits, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(circuits, "FIT_TIME_LIMIT_SECONDS", 10.0)

    def slow_energy(*args):
        clock[0] = 11.0
        return -1.0

    monkeypatch.setattr(circuits, "circuit_energy", slow_energy)
    fit, traces = fit_parameters(h4["synthesized"], h4["hamiltonian"], 0.0)

    assert fit["status"] == "failed" and fit["failure"] == "time_limit"
    assert fit["parameters"] is None
    assert traces["zeros"]["energies"].tolist() == [-1.0]


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, RuntimeError])
def test_fit_checkpoints_completed_calls_before_propagating_an_error(
    h4, monkeypatch, error_type
):
    saved = []

    def interrupted_optimizer(objective, initial_parameters, **kwargs):
        objective(initial_parameters)
        raise error_type("Injected optimizer interruption")

    monkeypatch.setattr(circuits, "minimize", interrupted_optimizer)
    with pytest.raises(error_type):
        fit_parameters(
            h4["synthesized"],
            h4["hamiltonian"],
            h4["instance"].nuclear_repulsion,
            checkpoint=lambda fit, traces: saved.append((fit, traces)),
        )

    fit, traces = saved[0]
    assert fit["status"] == (
        "interrupted" if error_type is KeyboardInterrupt else "failed"
    )
    assert fit["parameters"] is None and fit["starts"][0]["calls"] == 1
    assert len(traces["zeros"]["energies"]) == 1


def test_resources_report_logical_two_qubit_gates(h4):
    resources = resource_counts(h4["synthesized"])

    assert resources["basis_gates"] == ["cx", "rz", "sx", "x"]
    assert resources["two_qubit_gates"] == resources["operation_counts"]["cx"] > 0
    assert set(resources["operation_counts"]) <= {"cx", "rz", "sx", "x"}
