"""Configuration sources and the shared capped spin-string selection rule."""

from collections import Counter

import numpy as np

from chemscope.molecules import MolecularInstance
from chemscope.qubits import split_outcomes

METHOD_IDS = {"circuit_optimized": 0, "circuit_zero": 1, "uniform_valid": 2}
# CISD strings at or below this pooled weight are treated as unobserved, never as padding.
CISD_WEIGHT_FLOOR = 1e-14


def method_generator(
    run_seed: int, instance: MolecularInstance, method: str
) -> np.random.Generator:
    """Independent stream per run seed, geometry, and method from full SeedSequence entropy."""
    entropy = [
        int(run_seed),
        instance.num_atoms,
        round(1000 * instance.spacing_angstrom),
        METHOD_IDS[method],
    ]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def draw_circuit_outcomes(
    probabilities: np.ndarray, num_draws: int, generator: np.random.Generator
) -> np.ndarray:
    """Ordered ideal draws; smaller budgets use prefixes of this sequence."""
    return generator.choice(probabilities.size, size=num_draws, p=probabilities).astype(
        np.int64
    )


def draw_uniform_valid_outcomes(
    instance: MolecularInstance, num_draws: int, generator: np.random.Generator
) -> np.ndarray:
    """Independent uniform alpha and beta strings per draw (column 0 alpha, column 1 beta)."""
    strings = instance.spin_strings.astype(np.int64)
    string_indices = generator.integers(0, len(strings), size=(num_draws, 2))
    return (strings[string_indices[:, 1]] << instance.num_orbitals) | strings[
        string_indices[:, 0]
    ]


def valid_mask(outcomes: np.ndarray, instance: MolecularInstance) -> np.ndarray:
    alpha_strings, beta_strings = split_outcomes(outcomes, instance.num_orbitals)
    num_alpha, num_beta = instance.num_electrons
    return (np.bitwise_count(alpha_strings) == num_alpha) & (
        np.bitwise_count(beta_strings) == num_beta
    )


def pooled_string_counts(outcomes: np.ndarray, instance: MolecularInstance) -> Counter:
    """Each valid draw adds one count to its alpha string and one to its beta string."""
    valid_outcomes = np.asarray(outcomes, dtype=np.int64)[
        valid_mask(outcomes, instance)
    ]
    alpha_strings, beta_strings = split_outcomes(valid_outcomes, instance.num_orbitals)
    counts = Counter(alpha_strings.tolist())
    counts.update(beta_strings.tolist())
    return counts


def select_spin_strings(scores: dict, hartree_fock_string: int, cap: int) -> list[int]:
    """Hartree–Fock first, then descending score with ascending-integer ties; never padded."""
    if isinstance(cap, bool) or cap < 1:
        raise ValueError("The per-spin cap must be a positive integer.")
    ranked = sorted(
        (
            int(string)
            for string, score in scores.items()
            if score > 0 and string != hartree_fock_string
        ),
        key=lambda string: (-scores[string], string),
    )
    return [int(hartree_fock_string)] + ranked[: cap - 1]


def cisd_scores(pooled_weights: dict) -> dict:
    return {
        int(string): weight
        for string, weight in pooled_weights.items()
        if weight > CISD_WEIGHT_FLOOR
    }
