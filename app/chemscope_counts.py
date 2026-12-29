"""One explicit count representation and what a set of counts is allowed to mean.

Counts are ``{q0-right bitstring: int}`` from a single classical register with one bit
per logical qubit: character -1 - q of a key is qubit q, and ``int(key, 2)`` is the
outcome integer whose bit q is qubit q. Nothing is clipped, padded, rescaled or
converted from probabilities. This module does not import Qiskit.
"""

import numbers

import numpy as np

# Count meanings a caller may declare for a backend this adapter cannot verify.
SAMPLED_MEANINGS = (
    "sampled_ideal_simulation",
    "sampled_noisy_simulation",
    "hardware_shots",
)
NON_SAMPLED_MEANINGS = ("rounded_probabilities", "exact_probabilities", "unknown")
DECLARABLE_MEANINGS = SAMPLED_MEANINGS + NON_SAMPLED_MEANINGS


class CountRefusal(ValueError):
    """Returned data are not integer shot counts in the declared representation."""


def require_count(value, label: str) -> int:
    """A non-negative Python or NumPy integer; floats are refused even when integral."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (numbers.Integral, np.integer)
    ):
        raise CountRefusal(
            f"{label} is {type(value).__name__} {value!r}, not an integer count; "
            "probabilities or rounded values are not shot counts"
        )
    if value < 0:
        raise CountRefusal(f"{label} is negative: {value}")
    return int(value)


def normalize_counts(raw_counts, num_qubits: int, requested_shots: int) -> dict:
    """Validate q0-right counts of exactly ``num_qubits`` bits summing to the shots."""
    if not isinstance(raw_counts, dict) or not raw_counts:
        raise CountRefusal("The result holds no counts")
    counts = {}
    for key, value in raw_counts.items():
        if not isinstance(key, str):
            raise CountRefusal(f"Outcome key {key!r} is not a string")
        if " " in key:
            raise CountRefusal(
                f"Outcome key {key!r} spans several classical registers; one "
                "register with one bit per qubit is required"
            )
        if len(key) != num_qubits or set(key) - {"0", "1"}:
            raise CountRefusal(
                f"Outcome key {key!r} is not a {num_qubits}-bit q0-right bitstring"
            )
        counts[key] = require_count(value, f"Count for {key}")
    total = sum(counts.values())
    if total != requested_shots:
        # A short or long total is never repaired by padding or rescaling.
        raise CountRefusal(
            f"Counts total {total}, but {requested_shots} shots were requested"
        )
    return dict(sorted(counts.items()))


def outcome_counts(counts: dict) -> dict:
    """Outcome integer (bit q is qubit q) to count, from normalized q0-right counts."""
    return {int(key, 2): count for key, count in counts.items()}


def bitstring(outcome: int, num_qubits: int) -> str:
    """The q0-right string of an outcome integer."""
    return format(outcome, f"0{num_qubits}b")


def require_reported_shots(reported, requested_shots: int) -> int | None:
    """A provider's own shot report must match when present; absence stays None."""
    if reported is None:
        return None
    reported = require_count(reported, "Reported shots")
    if reported != requested_shots:
        raise CountRefusal(
            f"The result reports {reported} shots, but {requested_shots} were requested"
        )
    return reported


def declared_meaning(declaration) -> dict:
    """Validate a caller's count-meaning declaration for an unverified backend."""
    if not isinstance(declaration, dict):
        raise ValueError("A count-meaning declaration must be a dict")
    unknown_fields = set(declaration) - {"meaning", "evidence", "noise"}
    if unknown_fields:
        raise ValueError(f"Unknown declaration fields: {sorted(unknown_fields)}")
    meaning = declaration.get("meaning")
    if meaning not in DECLARABLE_MEANINGS:
        raise ValueError(f"Declared meaning must be one of {list(DECLARABLE_MEANINGS)}")
    evidence = declaration.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("A declaration needs a non-empty evidence statement")
    noise = declaration.get("noise")
    if not isinstance(noise, str) or not noise.strip():
        raise ValueError("A declaration needs a non-empty noise statement")
    return {
        "meaning": meaning,
        "source": "caller_declaration",
        "verified_locally": False,
        "basis": evidence.strip(),
        "noise": noise.strip(),
        "eligible_for_sampled_analysis": meaning in SAMPLED_MEANINGS,
    }
