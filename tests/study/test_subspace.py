"""Projected energies: correctness gate, variational bound, and SQD/dense agreement."""

import numpy as np
import pytest

from chemscope.subspace import projected_energy


def test_full_space_projection_reproduces_the_reference_within_the_gate(h4):
    instance = h4["instance"]
    result = projected_energy(
        instance, list(instance.spin_strings), h4["matrix"], h4["reference"]["energy"]
    )

    assert result["status"] == "completed"
    assert result["dimension"] == 36
    assert abs(result["error"]) <= 1e-7


def test_hartree_fock_only_space_returns_the_rhf_energy(h4):
    result = projected_energy(
        h4["instance"], [3], h4["matrix"], h4["reference"]["energy"]
    )

    assert result["dimension"] == 1
    assert result["energy"] == pytest.approx(h4["instance"].hf_energy, abs=1e-9)


def test_random_subspaces_are_variational_and_match_dense_projection(h4):
    instance = h4["instance"]
    generator = np.random.default_rng(5)
    for size in [2, 3, 4, 5]:
        others = generator.choice(
            [5, 6, 9, 10, 12], size=size - 1, replace=False
        ).tolist()
        result = projected_energy(
            instance, [3] + others, h4["matrix"], h4["reference"]["energy"]
        )

        assert result["status"] == "completed"
        assert result["dimension"] == size**2
        assert result["error"] >= -1e-9
        assert result["sqd_dense_agreement"] <= 1e-8


def test_duplicate_strings_do_not_inflate_the_dimension(h4):
    result = projected_energy(
        h4["instance"], [3, 5, 5], h4["matrix"], h4["reference"]["energy"]
    )

    assert result["strings"] == [3, 5]
    assert result["dimension"] == 4


def test_strings_with_the_wrong_electron_count_are_rejected(h4):
    with pytest.raises(ValueError):
        projected_energy(
            h4["instance"], [3, 7], h4["matrix"], h4["reference"]["energy"]
        )
