"""Instances, orbitals, and references checked against analytic and independent values."""

import numpy as np
import pytest
from pyscf.data.nist import BOHR

from chemscope.molecules import build_instance, cisd_string_weights


def test_nuclear_repulsion_is_the_coulomb_sum_in_bohr(h4):
    positions_bohr = [index * 1.0 / BOHR for index in range(4)]
    expected = sum(
        1 / abs(first - second)
        for index, first in enumerate(positions_bohr)
        for second in positions_bohr[index + 1 :]
    )

    assert h4["instance"].nuclear_repulsion == pytest.approx(expected, abs=1e-12)


def test_instance_is_closed_shell_with_ascending_canonical_orbitals(h4):
    instance = h4["instance"]
    eri = instance.two_body

    assert instance.instance_id == "h4-r1000"
    assert (instance.num_orbitals, instance.num_electrons) == (4, (2, 2))
    assert np.all(np.diff(instance.orbital_energies) > 0)
    assert np.allclose(eri, eri.transpose(1, 0, 2, 3), atol=1e-12)
    assert np.allclose(eri, eri.transpose(0, 1, 3, 2), atol=1e-12)
    assert np.allclose(eri, eri.transpose(2, 3, 0, 1), atol=1e-12)
    assert instance.spin_strings.tolist() == [3, 5, 6, 9, 10, 12]


def test_reference_agrees_with_fci_solver_and_is_a_singlet_below_rhf(h4):
    reference = h4["reference"]

    assert reference["agreement"] <= 1e-9
    assert reference["sector_dimension"] == 36
    assert reference["spin_square"] == pytest.approx(0.0, abs=1e-10)
    assert reference["energy"] < h4["instance"].hf_energy


def test_cisd_weights_rank_hartree_fock_first_and_pool_both_marginals(h4):
    cisd = cisd_string_weights(h4["instance"])
    weights = cisd["pooled_weights"]

    assert max(weights, key=weights.get) == 3
    # Each spin's marginal sums to one, so the pooled weights sum to two.
    assert sum(weights.values()) == pytest.approx(2.0, abs=1e-12)
    assert h4["reference"]["energy"] < cisd["energy"] < h4["instance"].hf_energy


@pytest.mark.parametrize(
    ("num_atoms", "spacing"), [(3, 1.0), (1, 1.0), (4, 0.0), (4, -1.0)]
)
def test_invalid_chains_are_rejected(num_atoms, spacing):
    with pytest.raises(ValueError):
        build_instance(num_atoms, spacing)
