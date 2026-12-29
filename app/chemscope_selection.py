"""Port of the frozen ChemScope selection rule (``src/chemscope/sources.py``).

Only the existing rule is ported: a fixed alpha/beta particle-count filter, one count
to the alpha string and one to the beta string per valid shot, Hartree–Fock first,
then positive scores in descending order with ascending-integer ties, up to cap - 1
more strings and no padding. No recovery, extra postselection, new tie-break,
uniform sampling or CISD solve is added. Integer validation is strict. This module
does not import Qiskit.
"""

from collections import Counter
import math
import numbers

import numpy as np

# Frozen sources.CISD_WEIGHT_FLOOR: archived CISD weights at or below it are unobserved.
CISD_WEIGHT_FLOOR = 1e-14


def require_int(value, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (numbers.Integral, np.integer)
    ):
        raise ValueError(f"{label} must be an integer, not {type(value).__name__}")
    return int(value)


def hartree_fock_string(num_per_spin: int) -> int:
    """Lowest orbitals occupied; bit p is orbital p (frozen qubits.py rule)."""
    return (1 << num_per_spin) - 1


def split_outcome(outcome: int, num_orbitals: int) -> tuple[int, int]:
    """Alpha string from qubits 0..n-1 and beta string from qubits n..2n-1."""
    return outcome & ((1 << num_orbitals) - 1), outcome >> num_orbitals


def pool_valid_outcomes(outcome_counts: dict, num_orbitals, num_electrons) -> dict:
    """Particle-count filter and pooled string scores, with every shot accounted for."""
    num_orbitals = require_int(num_orbitals, "num_orbitals")
    if num_orbitals < 1:
        raise ValueError("num_orbitals must be positive")
    if len(num_electrons) != 2:
        raise ValueError("num_electrons must be an (alpha, beta) pair")
    num_alpha = require_int(num_electrons[0], "alpha electron count")
    num_beta = require_int(num_electrons[1], "beta electron count")
    if not isinstance(outcome_counts, dict):
        raise ValueError("Outcome counts must be a dict of outcome integer to count")

    scores = Counter()
    valid, rejected = [], []
    for outcome, count in sorted(outcome_counts.items()):
        outcome = require_int(outcome, "Outcome")
        count = require_int(count, f"Count of outcome {outcome}")
        if not 0 <= outcome < (1 << (2 * num_orbitals)):
            raise ValueError(f"Outcome {outcome} has bits outside 2n qubits")
        if count < 0:
            raise ValueError(f"Count of outcome {outcome} is negative")
        alpha, beta = split_outcome(outcome, num_orbitals)
        entry = {
            "outcome": outcome,
            "count": count,
            "alpha_string": alpha,
            "beta_string": beta,
            "alpha_electrons": alpha.bit_count(),
            "beta_electrons": beta.bit_count(),
        }
        if (
            entry["alpha_electrons"] == num_alpha
            and entry["beta_electrons"] == num_beta
        ):
            valid.append(entry)
            # One count to the alpha string and one to the beta string, per shot.
            scores[alpha] += count
            scores[beta] += count
        else:
            rejected.append(entry)
    valid_shots = sum(entry["count"] for entry in valid)
    rejected_shots = sum(entry["count"] for entry in rejected)
    return {
        "valid_outcomes": valid,
        "rejected_outcomes": rejected,
        "valid_shots": valid_shots,
        "rejected_shots": rejected_shots,
        "total_shots": valid_shots + rejected_shots,
        "pooled_scores": {string: score for string, score in scores.items() if score},
    }


def select_spin_strings(scores: dict, hartree_fock: int, cap) -> list[int]:
    """HF first, then descending score with ascending-integer ties; never padded."""
    cap = require_int(cap, "The per-spin cap")
    if cap < 1:
        raise ValueError("The per-spin cap must be a positive integer")
    for string, score in scores.items():
        require_int(string, "Scored string")
        if isinstance(score, (bool, np.bool_)) or not isinstance(
            score, (numbers.Real, np.integer, np.floating)
        ):
            raise ValueError(f"Score of string {string} is not a real number")
        if not math.isfinite(score):
            raise ValueError(f"Score of string {string} is not finite")
    ranked = sorted(
        (
            int(string)
            for string, score in scores.items()
            if score > 0 and string != hartree_fock
        ),
        key=lambda string: (-scores[string], string),
    )
    return [int(hartree_fock)] + ranked[: cap - 1]


def archived_cisd_scores(pooled_weights: dict) -> dict:
    """Archived CISD weights above the frozen floor (no CISD is solved here)."""
    return {
        int(string): weight
        for string, weight in pooled_weights.items()
        if weight > CISD_WEIGHT_FLOOR
    }


def select_from_counts(outcome_counts: dict, num_orbitals, num_electrons, cap) -> dict:
    """Apply the frozen rule to shot counts and record every step."""
    num_alpha = require_int(num_electrons[0], "alpha electron count")
    num_beta = require_int(num_electrons[1], "beta electron count")
    if num_alpha != num_beta:
        raise ValueError(
            "The frozen rule shares one string list; Nalpha must equal Nbeta"
        )
    pooled = pool_valid_outcomes(outcome_counts, num_orbitals, num_electrons)
    hartree_fock = hartree_fock_string(num_alpha)
    selection = select_spin_strings(pooled["pooled_scores"], hartree_fock, cap)
    num_strings = len(selection)
    if pooled["valid_shots"] == 0:
        # The frozen rule still returns HF; this is not evidence from useful samples.
        basis = "hartree_fock_only_no_valid_outcomes"
    else:
        basis = "frozen_rule_on_valid_outcomes"
    return {
        "rule": "frozen chemscope sources.select_spin_strings on pooled valid counts",
        "num_orbitals": int(num_orbitals),
        "num_electrons": [num_alpha, num_beta],
        "hartree_fock_string": hartree_fock,
        "valid_outcome_count": len(pooled["valid_outcomes"]),
        "rejected_outcome_count": len(pooled["rejected_outcomes"]),
        "valid_shots": pooled["valid_shots"],
        "rejected_shots": pooled["rejected_shots"],
        "total_shots": pooled["total_shots"],
        "rejected_outcomes": pooled["rejected_outcomes"],
        "distinct_valid_strings": len(pooled["pooled_scores"]),
        "pooled_scores": [
            [string, score] for string, score in sorted(pooled["pooled_scores"].items())
        ],
        "cap": int(cap),
        "selected_strings_in_rule_order": selection,
        "selected_strings": sorted(selection),
        "num_strings": num_strings,
        "underfilled": num_strings < int(cap),
        "dimension": num_strings * num_strings,
        "selection_basis": basis,
    }
