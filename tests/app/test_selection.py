"""Check the rule which turns counts into a small list of configurations."""

import numpy as np
import pytest

from chemscope_selection import (
    archived_cisd_scores,
    hartree_fock_string,
    pool_valid_outcomes,
    select_from_counts,
    select_spin_strings,
)

H4 = (4, (2, 2))  # orbitals, electrons; Hartree–Fock string 3


def outcome(alpha: int, beta: int, num_orbitals: int = 4) -> int:
    return (beta << num_orbitals) | alpha


def test_asymmetric_outcomes_pool_one_count_per_spin_and_keep_hf_first():
    counts = {outcome(5, 6): 7, outcome(3, 9): 2}
    selection = select_from_counts(counts, *H4, cap=3)

    assert dict(selection["pooled_scores"]) == {3: 2, 5: 7, 6: 7, 9: 2}
    # HF first; 5 and 6 tie at 7 and are ordered by integer; 9 is cut by the cap.
    assert selection["selected_strings_in_rule_order"] == [3, 5, 6]
    assert selection["selected_strings"] == [3, 5, 6]
    assert selection["valid_shots"] == 9 and selection["rejected_shots"] == 0


def test_integer_ties_are_broken_by_ascending_string():
    assert select_spin_strings({12: 4, 9: 4, 10: 4, 5: 1}, 3, 4) == [3, 9, 10, 12]
    assert select_spin_strings({12: 4, 9: 4, 10: 4, 5: 1}, 3, 3) == [3, 9, 10]


def test_alpha_equal_beta_outcome_counts_twice_for_its_string():
    selection = select_from_counts({outcome(5, 5): 4, outcome(6, 9): 3}, *H4, cap=4)
    assert dict(selection["pooled_scores"]) == {5: 8, 6: 3, 9: 3}
    assert selection["selected_strings_in_rule_order"] == [3, 5, 6, 9]


def test_underfilled_cap_is_not_padded():
    selection = select_from_counts({outcome(5, 6): 2}, *H4, cap=6)
    assert selection["selected_strings_in_rule_order"] == [3, 5, 6]
    assert selection["underfilled"] and selection["num_strings"] == 3
    assert selection["dimension"] == 9


def test_no_valid_outcomes_keeps_hf_only_and_says_so():
    # Three alpha electrons, then one beta electron: both fail the (2, 2) filter.
    counts = {outcome(7, 3): 5, outcome(3, 1): 3}
    selection = select_from_counts(counts, *H4, cap=4)

    assert selection["selected_strings"] == [3]
    assert selection["selection_basis"] == "hartree_fock_only_no_valid_outcomes"
    assert selection["valid_shots"] == 0 and selection["rejected_shots"] == 8
    rejected = {(e["outcome"], e["alpha_electrons"], e["beta_electrons"], e["count"])
                for e in selection["rejected_outcomes"]}  # fmt: skip
    assert rejected == {(outcome(7, 3), 3, 2, 5), (outcome(3, 1), 2, 1, 3)}


def test_every_shot_is_accounted_for_and_zero_counts_add_nothing():
    counts = {outcome(3, 3): 10, outcome(5, 6): 0, outcome(7, 0): 4, outcome(9, 12): 1}
    pooled = pool_valid_outcomes(counts, *H4)
    assert (
        pooled["valid_shots"] + pooled["rejected_shots"] == pooled["total_shots"] == 15
    )
    assert pooled["pooled_scores"] == {3: 20, 9: 1, 12: 1}
    assert len(pooled["valid_outcomes"]) == 3 and len(pooled["rejected_outcomes"]) == 1


@pytest.mark.parametrize("cap", [0, -1, True, 2.0, "2", None])
def test_invalid_caps_are_refused(cap):
    with pytest.raises(ValueError):
        select_spin_strings({5: 1}, 3, cap)


@pytest.mark.parametrize(
    "counts, message",
    [
        ({3.0: 1}, "Outcome must be an integer"),
        ({"51": 1}, "Outcome must be an integer"),
        ({True: 1}, "Outcome must be an integer"),
        ({51: 1.0}, "must be an integer"),
        ({51: True}, "must be an integer"),
        ({51: -1}, "negative"),
        ({256: 1}, "outside 2n qubits"),
        ({-1: 1}, "outside 2n qubits"),
    ],
)
def test_malformed_counts_are_refused_by_the_selection(counts, message):
    with pytest.raises(ValueError, match=message):
        select_from_counts(counts, *H4, cap=2)


def test_open_shell_and_bad_scores_are_refused():
    with pytest.raises(ValueError, match="Nalpha must equal Nbeta"):
        select_from_counts({51: 1}, 4, (2, 1), cap=2)
    with pytest.raises(ValueError, match="not finite"):
        select_spin_strings({5: float("nan")}, 3, 2)


def test_archived_cisd_floor_matches_the_frozen_constant():
    assert archived_cisd_scores({3: 1.0, 5: 1e-15, 6: 1e-14, 9: 2e-14}) == {
        3: 1.0,
        9: 2e-14,
    }
    assert archived_cisd_scores({"9": 0.5}) == {9: 0.5}
