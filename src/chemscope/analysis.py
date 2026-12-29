"""Per-geometry error comparisons, repetition bootstrap intervals, and the continue gate."""

import numpy as np

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261001
PRIMARY_CAP = 6
PRIMARY_DRAWS = 2048
# Bonferroni over three evaluation geometries: central 98.333...% percentile intervals.
ADJUSTED_PERCENTILES = (100 / 120, 100 - 100 / 120)
DESCRIPTIVE_PERCENTILES = (2.5, 97.5)
MINIMUM_IMPROVEMENT_HARTREE = 0.005
MINIMUM_RELATIVE_IMPROVEMENT = 0.20
REQUIRED_PASSING_GEOMETRIES = 2


def _validated_errors(errors) -> np.ndarray:
    values = np.asarray(errors, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Supply a nonempty one-dimensional array of finite errors.")
    return values


def paired_improvement(
    circuit_errors, uniform_errors, percentiles=ADJUSTED_PERCENTILES
) -> dict:
    """Uniform minus circuit mean absolute error; complete repetition rows are resampled jointly."""
    circuit = np.abs(_validated_errors(circuit_errors))
    uniform = np.abs(_validated_errors(uniform_errors))
    if circuit.shape != uniform.shape:
        raise ValueError(
            "Paired comparisons need one circuit and one uniform error per row."
        )
    rows = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, circuit.size, size=(BOOTSTRAP_RESAMPLES, circuit.size)
    )
    resampled_improvements = uniform[rows].mean(axis=1) - circuit[rows].mean(axis=1)
    low, high = np.percentile(resampled_improvements, percentiles)
    return {
        "rows": int(circuit.size),
        "circuit_mean_absolute_error": float(circuit.mean()),
        "uniform_mean_absolute_error": float(uniform.mean()),
        "improvement": float(uniform.mean() - circuit.mean()),
        "relative_improvement": (
            float((uniform.mean() - circuit.mean()) / uniform.mean())
            if uniform.mean() > 0
            else None
        ),
        "interval": [float(low), float(high)],
        "percentiles": list(percentiles),
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "unit": "repetition row",
        },
    }


def fixed_baseline_improvement(
    circuit_errors, baseline_error: float, percentiles=DESCRIPTIVE_PERCENTILES
) -> dict:
    """Fixed classical baseline minus circuit error; only circuit rows are resampled."""
    circuit = np.abs(_validated_errors(circuit_errors))
    baseline = abs(float(baseline_error))
    rows = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, circuit.size, size=(BOOTSTRAP_RESAMPLES, circuit.size)
    )
    low, high = np.percentile(baseline - circuit[rows].mean(axis=1), percentiles)
    return {
        "rows": int(circuit.size),
        "circuit_mean_absolute_error": float(circuit.mean()),
        "baseline_absolute_error": baseline,
        "improvement": float(baseline - circuit.mean()),
        "interval": [float(low), float(high)],
        "percentiles": list(percentiles),
        "meaning": "descriptive; does not enter the multiplicity-adjusted gate",
    }


def geometry_passes(comparison: dict) -> bool:
    """Brief thresholds: at least 0.005 Ha and 20% better, with the adjusted interval above zero."""
    uniform_error = comparison["uniform_mean_absolute_error"]
    if uniform_error <= 0:
        # A zero uniform-baseline error cannot satisfy the improvement gate.
        return False
    improvement = comparison["improvement"]
    return bool(
        improvement >= MINIMUM_IMPROVEMENT_HARTREE
        and improvement / uniform_error >= MINIMUM_RELATIVE_IMPROVEMENT
        and comparison["interval"][0] > 0
    )


def continue_gate(primary_comparisons: dict, evaluation_complete: bool) -> dict:
    """Apply the gate only to a complete, valid evaluation; otherwise report it as not evaluated."""
    if not evaluation_complete:
        return {
            "evaluated": False,
            "continue": False,
            "reasons": [
                "The primary evaluation is incomplete, invalid, or not an evaluation stage."
            ],
        }
    passing = sorted(
        geometry
        for geometry, comparison in primary_comparisons.items()
        if geometry_passes(comparison)
    )
    return {
        "evaluated": True,
        "continue": len(passing) >= REQUIRED_PASSING_GEOMETRIES,
        "passing_geometries": passing,
        "required_passing_geometries": REQUIRED_PASSING_GEOMETRIES,
        "thresholds": {
            "minimum_improvement_hartree": MINIMUM_IMPROVEMENT_HARTREE,
            "minimum_relative_improvement": MINIMUM_RELATIVE_IMPROVEMENT,
            "interval_percentiles": list(ADJUSTED_PERCENTILES),
        },
    }
