"""Check how measured counts are read and refused."""

import numpy as np
import pytest

from chemscope_counts import (
    CountRefusal,
    bitstring,
    declared_meaning,
    normalize_counts,
    outcome_counts,
    require_reported_shots,
)


def test_q0_right_keys_map_to_outcome_integers():
    counts = normalize_counts({"00010011": 10, "10000000": 6}, 8, 16)
    assert counts == {"00010011": 10, "10000000": 6}
    # Character -1 - q is qubit q: '00010011' sets qubits 0, 1 and 4.
    assert outcome_counts(counts) == {19: 10, 128: 6}
    assert bitstring(19, 8) == "00010011"


def test_numpy_integer_counts_are_kept_as_python_ints():
    counts = normalize_counts({"01": np.int64(3), "10": np.uint8(1)}, 2, 4)
    assert counts == {"01": 3, "10": 1}
    assert all(type(value) is int for value in counts.values())


@pytest.mark.parametrize(
    "raw, message",
    [
        ({}, "no counts"),
        ([("01", 4)], "no counts"),
        ({"011": 4}, "2-bit"),
        ({"0": 4}, "2-bit"),
        ({"0 1": 4}, "several classical registers"),
        ({"0x1": 4}, "2-bit"),
        ({"02": 4}, "2-bit"),
        ({1: 4}, "not a string"),
        ({"01": 4.0}, "not an integer count"),
        ({"01": 0.25}, "not an integer count"),
        ({"01": True}, "not an integer count"),
        ({"01": np.nan}, "not an integer count"),
        ({"01": np.inf}, "not an integer count"),
        ({"01": -1, "10": 5}, "negative"),
        ({"01": 3}, "total 3"),
        ({"01": 3, "10": 2}, "total 5"),
    ],
)
def test_malformed_counts_are_refused(raw, message):
    with pytest.raises(CountRefusal, match=message):
        normalize_counts(raw, 2, 4)


def test_reported_shots_must_match_when_present():
    assert require_reported_shots(None, 16) is None
    assert require_reported_shots(np.int64(16), 16) == 16
    for reported, message in (
        (15, "reports 15"),
        (16.0, "not an integer"),
        (True, "not an integer"),
    ):
        with pytest.raises(CountRefusal, match=message):
            require_reported_shots(reported, 16)


def test_a_declaration_is_recorded_as_unverified():
    meaning = declared_meaning(
        {
            "meaning": "sampled_ideal_simulation",
            "evidence": "provider docs",
            "noise": "ideal",
        }
    )
    assert meaning["source"] == "caller_declaration"
    assert meaning["verified_locally"] is False
    assert meaning["eligible_for_sampled_analysis"] is True
    for name in ("rounded_probabilities", "exact_probabilities", "unknown"):
        declared = declared_meaning({"meaning": name, "evidence": "e", "noise": "n"})
        assert declared["eligible_for_sampled_analysis"] is False


@pytest.mark.parametrize(
    "declaration, message",
    [
        ("sampled", "must be a dict"),
        ({"meaning": "ionq", "evidence": "e", "noise": "n"}, "must be one of"),
        ({"meaning": "unknown", "evidence": " ", "noise": "n"}, "evidence"),
        ({"meaning": "unknown", "evidence": "e"}, "noise"),
        (
            {"meaning": "unknown", "evidence": "e", "noise": "n", "x": 1},
            "Unknown declaration",
        ),
    ],
)
def test_malformed_declarations_are_refused(declaration, message):
    with pytest.raises(ValueError, match=message):
        declared_meaning(declaration)
