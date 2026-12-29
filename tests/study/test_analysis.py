"""Bootstrap pairing and the frozen continue-gate thresholds."""

import numpy as np
import pytest

from chemscope.analysis import (
    continue_gate,
    fixed_baseline_improvement,
    geometry_passes,
    paired_improvement,
)


def comparison(uniform_error, improvement, interval_low):
    return {
        "uniform_mean_absolute_error": uniform_error,
        "improvement": improvement,
        "interval": [interval_low, interval_low + 0.01],
    }


def test_paired_bootstrap_resamples_complete_rows_jointly():
    uniform = np.array([0.02, 0.05, 0.08, 0.11, 0.30])
    circuit = uniform - 0.01
    result = paired_improvement(circuit, uniform)

    # Joint row resampling keeps every resampled difference at exactly 0.01.
    assert result["improvement"] == pytest.approx(0.01)
    assert result["interval"] == pytest.approx([0.01, 0.01])
    assert result["percentiles"] == pytest.approx([100 / 120, 100 - 100 / 120])


def test_fixed_baseline_resamples_only_circuit_rows():
    result = fixed_baseline_improvement([0.01, 0.03], 0.05)

    assert result["improvement"] == pytest.approx(0.03)
    assert (
        0.02 - 1e-12 <= result["interval"][0] <= result["interval"][1] <= 0.04 + 1e-12
    )


@pytest.mark.parametrize(
    ("uniform_error", "improvement", "interval_low", "passes"),
    [
        (0.020, 0.006, 0.001, True),
        (0.020, 0.004, 0.001, False),  # below 0.005 Ha
        (0.100, 0.010, 0.001, False),  # 10% is below the 20% relative threshold
        (0.020, 0.006, 0.000, False),  # adjusted interval must exclude zero
        (0.000, 0.000, 0.000, False),  # zero uniform error cannot satisfy the gate
    ],
)
def test_geometry_gate_requires_absolute_relative_and_interval_conditions(
    uniform_error, improvement, interval_low, passes
):
    assert (
        geometry_passes(comparison(uniform_error, improvement, interval_low)) is passes
    )


def test_two_of_three_geometries_must_pass():
    passing = comparison(0.02, 0.006, 0.001)
    failing = comparison(0.02, 0.001, -0.001)

    assert (
        continue_gate({"a": passing, "b": failing, "c": failing}, True)["continue"]
        is False
    )
    assert (
        continue_gate({"a": passing, "b": passing, "c": failing}, True)["continue"]
        is True
    )


def test_incomplete_or_development_results_never_apply_the_gate():
    passing = comparison(0.02, 0.006, 0.001)
    gate = continue_gate({"a": passing, "b": passing, "c": passing}, False)

    assert gate["evaluated"] is False
    assert gate["continue"] is False


@pytest.mark.parametrize(
    ("circuit", "uniform"), [([], []), ([np.nan], [0.1]), ([0.1, 0.2], [0.1])]
)
def test_invalid_error_rows_are_rejected(circuit, uniform):
    with pytest.raises(ValueError):
        paired_improvement(circuit, uniform)
