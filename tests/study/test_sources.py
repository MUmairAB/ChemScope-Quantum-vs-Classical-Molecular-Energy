"""Configuration sources, seeded streams, validity accounting, and the selection rule."""

from collections import Counter

import numpy as np
import pytest

from chemscope.qubits import compose_outcome, split_outcomes
from chemscope.sources import (
    cisd_scores,
    draw_circuit_outcomes,
    draw_uniform_valid_outcomes,
    method_generator,
    pooled_string_counts,
    select_spin_strings,
    valid_mask,
)


def test_selection_puts_hartree_fock_first_and_breaks_ties_by_integer():
    scores = {7: 5, 11: 9, 13: 9, 14: 1}

    assert select_spin_strings(scores, 7, 3) == [7, 11, 13]
    assert select_spin_strings(scores, 7, 4) == [7, 11, 13, 14]


def test_selection_never_pads_and_keeps_an_unobserved_hartree_fock_string():
    assert select_spin_strings({11: 2}, 7, 4) == [7, 11]
    assert select_spin_strings(Counter(), 7, 6) == [7]


@pytest.mark.parametrize("cap", [0, -1, True])
def test_invalid_caps_are_rejected(cap):
    with pytest.raises(ValueError):
        select_spin_strings({7: 1}, 7, cap)


def test_invalid_draws_are_counted_but_excluded_from_pooled_counts(h4):
    instance = h4["instance"]
    valid = compose_outcome(3, 5, 4)
    three_alpha_electrons = compose_outcome(7, 3, 4)
    outcomes = np.array([valid, three_alpha_electrons, valid])

    assert valid_mask(outcomes, instance).tolist() == [True, False, True]
    assert pooled_string_counts(outcomes, instance) == Counter({3: 2, 5: 2})


def test_pooled_counts_add_one_alpha_and_one_beta_occurrence_per_draw(h4):
    outcomes = np.array([compose_outcome(3, 3, 4), compose_outcome(3, 5, 4)])

    assert pooled_string_counts(outcomes, h4["instance"]) == Counter({3: 3, 5: 1})


def test_uniform_valid_draws_are_valid_reproducible_and_cover_every_string(h4):
    instance = h4["instance"]
    draws = draw_uniform_valid_outcomes(
        instance, 2048, method_generator(101, instance, "uniform_valid")
    )
    repeated = draw_uniform_valid_outcomes(
        instance, 2048, method_generator(101, instance, "uniform_valid")
    )
    other_seed = draw_uniform_valid_outcomes(
        instance, 2048, method_generator(102, instance, "uniform_valid")
    )
    alpha_strings, beta_strings = split_outcomes(draws, instance.num_orbitals)

    assert valid_mask(draws, instance).all()
    assert (
        set(alpha_strings.tolist())
        == set(beta_strings.tolist())
        == set(instance.spin_strings.tolist())
    )
    assert np.array_equal(draws, repeated)
    assert not np.array_equal(draws, other_seed)


def test_each_method_has_an_independent_stream(h4):
    instance = h4["instance"]
    first_values = {
        method: method_generator(101, instance, method).random()
        for method in ("circuit_optimized", "circuit_zero", "uniform_valid")
    }

    assert len(set(first_values.values())) == 3


def test_circuit_draws_only_hit_supported_outcomes_and_are_reproducible(h4):
    instance = h4["instance"]
    probabilities = np.zeros(2**8)
    probabilities[[compose_outcome(3, 3, 4), compose_outcome(5, 3, 4)]] = [0.75, 0.25]
    draws = draw_circuit_outcomes(
        probabilities, 2048, method_generator(101, instance, "circuit_optimized")
    )

    assert set(draws.tolist()) == {compose_outcome(3, 3, 4), compose_outcome(5, 3, 4)}
    assert np.array_equal(
        draws,
        draw_circuit_outcomes(
            probabilities, 2048, method_generator(101, instance, "circuit_optimized")
        ),
    )


def test_cisd_scores_drop_weights_at_or_below_the_floor():
    assert cisd_scores({3: 1.0, 5: 1e-15, 6: 1e-14, 9: 2e-14}) == {3: 1.0, 9: 2e-14}
