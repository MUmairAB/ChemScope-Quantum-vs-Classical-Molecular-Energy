"""Runner boundaries: evaluation freeze guard, retained failures, and artifact layout."""

import json

import numpy as np
import pytest

from chemscope import circuits, pilot


def test_evaluation_refuses_to_run_without_a_matching_freeze(tmp_path):
    output_dir = tmp_path / "evaluation"
    with pytest.raises(PermissionError):
        pilot.run_pilot("evaluation", output_dir)
    assert not output_dir.exists()

    stale_freeze = tmp_path / "stale.json"
    stale_freeze.write_text(
        json.dumps(
            {"protocol": pilot.PROTOCOL, "status": "frozen", "source_sha256": {}}
        )
    )
    with pytest.raises(PermissionError):
        pilot.run_pilot("evaluation", output_dir, stale_freeze)
    assert not output_dir.exists()


def test_evaluation_with_a_valid_freeze_still_requires_a_fixed_hash_seed(
    tmp_path, monkeypatch
):
    freeze = tmp_path / "freeze.json"
    freeze.write_text(
        json.dumps(
            {
                "protocol": pilot.PROTOCOL,
                "status": "frozen",
                "source_sha256": pilot.current_source_hashes(),
            }
        )
    )
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)

    with pytest.raises(PermissionError, match="PYTHONHASHSEED"):
        pilot.run_pilot("evaluation", tmp_path / "evaluation", freeze)
    assert not (tmp_path / "evaluation").exists()


def test_a_freeze_record_must_match_current_source_hashes(tmp_path):
    freeze = tmp_path / "freeze.json"
    record = {
        "protocol": pilot.PROTOCOL,
        "status": "frozen",
        "source_sha256": pilot.current_source_hashes(),
    }
    freeze.write_text(json.dumps(record))

    assert pilot.verify_freeze(freeze)["status"] == "frozen"
    freeze.write_text(json.dumps(record | {"status": "draft"}))
    with pytest.raises(PermissionError):
        pilot.verify_freeze(freeze)


def test_development_does_not_accept_a_freeze_record(tmp_path):
    with pytest.raises(ValueError):
        pilot.run_pilot("development", tmp_path / "out", tmp_path / "freeze.json")
    assert not (tmp_path / "out").exists()


def test_existing_output_directory_is_not_modified(tmp_path):
    output_dir = tmp_path / "existing"
    output_dir.mkdir()
    (output_dir / "keep.txt").write_text("original")

    with pytest.raises(FileExistsError):
        pilot.run_pilot("development", output_dir)
    assert [path.name for path in output_dir.iterdir()] == ["keep.txt"]


def test_planned_rows_cover_every_method_budget_and_cap():
    rows = pilot.planned_rows("h6-r1000", 1.0, (101, 102), (4, 6, 8), "development")

    # Three CISD rows, plus 2 seeds × 3 sampled methods × 2 budgets × 3 caps.
    assert len(rows) == 3 + 2 * 3 * 2 * 3
    assert {row["status"] for row in rows} == {"not_run"}


def synthetic_evaluation_rows():
    """Complete rows in which circuit sampling clearly beats uniform at three geometries."""
    errors = {"circuit_optimized": 0.01, "uniform_valid": 0.05, "circuit_zero": 0.10}
    rows = []
    for instance_id in ["g1", "g2", "g3"]:
        for cap in (4, 6, 8):
            rows.append(
                {"role": "evaluation", "instance_id": instance_id, "method": "cisd_informed", "seed": None,
                 "draws": None, "cap": cap, "status": "completed", "absolute_error": 0.03, "dimension": cap**2}
            )  # fmt: skip
            for seed in (1, 2, 3):
                for method, error in errors.items():
                    for draws in (512, 2048):
                        rows.append(
                            {"role": "evaluation", "instance_id": instance_id, "method": method, "seed": seed,
                             "draws": draws, "cap": cap, "status": "completed", "absolute_error": error,
                             "dimension": cap**2}
                        )  # fmt: skip
    return rows


def test_any_failed_planned_row_disables_the_evaluation_gate():
    rows = synthetic_evaluation_rows()
    complete_gate = pilot.summarize(rows, "evaluation", ["g1", "g2", "g3"])["gate"]
    assert complete_gate["evaluated"] is True
    assert complete_gate["continue"] is True

    # A failed descriptive CISD row is still a required calculation under the brief.
    next(row for row in rows if row["method"] == "cisd_informed").update(
        status="failed"
    )
    assert (
        pilot.summarize(rows, "evaluation", ["g1", "g2", "g3"])["gate"]["evaluated"]
        is False
    )


def test_development_summaries_never_evaluate_the_gate():
    gate = pilot.summarize(
        synthetic_evaluation_rows(), "development", ["g1", "g2", "g3"]
    )["gate"]

    assert gate["evaluated"] is False


def test_bound_violation_in_a_descriptive_row_disables_the_gate():
    rows = synthetic_evaluation_rows()
    rows[0]["bound_violation"] = True

    assert (
        pilot.summarize(rows, "evaluation", ["g1", "g2", "g3"])["gate"]["evaluated"]
        is False
    )


def test_interrupted_sanity_fit_retains_the_full_plan_and_completed_calls(
    tmp_path, monkeypatch
):
    def interrupted_optimizer(objective, initial_parameters, **kwargs):
        objective(initial_parameters)
        raise KeyboardInterrupt("Injected cancellation")

    monkeypatch.setattr(circuits, "minimize", interrupted_optimizer)
    output_dir = tmp_path / "interrupted"
    with pytest.raises(RuntimeError, match="Pilot incomplete"):
        pilot.run_pilot("development", output_dir)

    manifest = json.loads((output_dir / "manifest.json").read_text())
    rows = json.loads((output_dir / "rows.json").read_text())
    plan = json.loads((output_dir / "planned_rows.json").read_text())
    assert manifest["status"] == "interrupted" and manifest["complete"] is False
    assert len(plan) == len(rows) == manifest["planned_rows"] == 200
    assert {row["instance_id"] for row in rows} == {"h4-r1000", "h6-r1000", "h6-r1500"}
    record = json.loads((output_dir / "instances/h4-r1000/instance.json").read_text())
    trace = np.load(output_dir / "instances/h4-r1000/fit_trace.npz")
    assert record["fit"]["status"] == "interrupted"
    assert trace["zeros_energies"].shape == (1,)
    assert "ledger_error" not in manifest


def test_raw_draws_survive_interruption_before_projection(tmp_path, monkeypatch, h4):
    instance = h4["instance"]
    probabilities = np.zeros(2 ** (2 * instance.num_orbitals))
    probabilities[int("00110011", 2)] = 1.0
    context = {
        "instance": instance,
        "cisd": None,
        "fit_failure": None,
        "probabilities": {"circuit_optimized": probabilities},
    }
    rows = pilot.planned_rows(instance.instance_id, 1.0, (101,), (2, 6), "development")

    def interrupted_projection(*args):
        raise KeyboardInterrupt("Injected projection cancellation")

    monkeypatch.setattr(pilot, "fill_row", interrupted_projection)
    with pytest.raises(KeyboardInterrupt):
        pilot.run_instance_rows(context, rows, (101,), tmp_path)

    draws = np.load(tmp_path / "draws/seed-101.npz")
    assert draws["circuit_optimized"].shape == (2048,)
    assert draws["circuit_optimized" + pilot.VALIDITY_SUFFIX].all()


def test_tiny_stage_retains_a_failed_baseline_without_replacement(
    tmp_path, monkeypatch
):
    # Smallest budget PRIMA COBYLA honours for H₄'s 12 parameters, to keep the test fast.
    monkeypatch.setattr(circuits, "MAX_CALLS_PER_START", 14)
    monkeypatch.setattr(pilot, "CHAIN_ATOMS", 4)
    monkeypatch.setattr(pilot, "CAPS", (2, 6))
    monkeypatch.setattr(
        pilot, "STAGES", {"development": {"spacings": (1.1,), "seeds": (101,)}}
    )
    real_cisd = pilot.cisd_string_weights

    def cisd_fails_at_the_stage_geometry(instance):
        if instance.spacing_angstrom == 1.1:
            raise RuntimeError("Injected CISD failure.")
        return real_cisd(instance)

    monkeypatch.setattr(pilot, "cisd_string_weights", cisd_fails_at_the_stage_geometry)
    output_dir = tmp_path / "tiny"
    summary = pilot.run_pilot("development", output_dir)

    manifest = json.loads((output_dir / "manifest.json").read_text())
    rows = json.loads((output_dir / "rows.json").read_text())
    stage_rows = [row for row in rows if row["role"] == "development"]
    assert manifest["status"] == "completed_with_failures"
    assert manifest["correctness_gate_passed"] is True
    assert len(stage_rows) == 2 + 3 * 2 * 2
    assert {
        row["status"] for row in stage_rows if row["method"] == "cisd_informed"
    } == {"failed"}
    assert {
        row["status"] for row in stage_rows if row["method"] != "cisd_informed"
    } == {"completed"}
    assert summary["gate"]["evaluated"] is False
    assert summary["comparisons"]["h4-r1100"]["S2048_k6"]["complete"] is True
    assert "circuit_vs_cisd" not in summary["comparisons"]["h4-r1100"]["S2048_k6"]
    for name in [
        "instance.json",
        "probabilities.npz",
        "fit_trace.npz",
        "ansatz_synthesized.qpy",
    ]:
        assert (output_dir / "instances" / "h4-r1100" / name).is_file()
    assert (
        output_dir / "source" / "docs" / "study-protocol.md"
    ).is_file()

    draws = np.load(output_dir / "instances" / "h4-r1100" / "draws" / "seed-101.npz")
    assert sorted(draws.files) == sorted(
        [
            method + suffix
            for method in pilot.SAMPLED_METHODS
            for suffix in ("", pilot.VALIDITY_SUFFIX)
        ]
    )
    assert draws["uniform_valid" + pilot.VALIDITY_SUFFIX].all() and draws[
        "uniform_valid"
    ].shape == (2048,)
    record = json.loads(
        (output_dir / "instances" / "h4-r1100" / "instance.json").read_text()
    )
    assert record["qubit_map"][4] == {"qubit": 4, "spin": "beta", "orbital": 0}
    ledger = json.loads((output_dir / "ledger.json").read_text())
    assert ledger["h4-r1100"]["fit_objective_calls"] == 28
    assert "cisd_informed" not in ledger["h4-r1100"]["per_method"]
    assert ledger["h4-r1100"]["per_method"]["uniform_valid"]["diagonalizations"] == 4
    uniform_rows = [row for row in stage_rows if row["method"] == "uniform_valid"]
    unique_counts = {
        (row["seed"], row["draws"]): row["counting_seconds"] for row in uniform_rows
    }
    expected_seconds = sum(unique_counts.values()) + sum(
        row["selection_seconds"] for row in uniform_rows
    )
    assert ledger["h4-r1100"]["per_method"]["uniform_valid"][
        "counting_and_selection_seconds"
    ] == pytest.approx(expected_seconds)
    assert manifest["peak_resident_memory"]["value"] > 0
