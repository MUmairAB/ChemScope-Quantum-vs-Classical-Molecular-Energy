"""Archive loading and normalization: real facts, nulls, gate mapping and refusals."""

import json
import math

import pytest

import viewer_data
from viewer_data import ProvenanceError, ViewerDataError

KNOWN_FAILURES = {
    ("h6-r2200", "uniform_valid", 8, 210, 512),
    ("h6-r2200", "uniform_valid", 8, 220, 2048),
}
GEOMETRIES = ("h6-r1200", "h6-r1800", "h6-r2200")


def archive_file(replicate: int, name: str) -> str:
    return f"{viewer_data.ARCHIVE_DIRECTORY.format(replicate=replicate)}/{name}"


def read_saved(replicate: int, name: str):
    return json.loads(
        (viewer_data.REPO_ROOT / archive_file(replicate, name)).read_text()
    )


def geometry_view(view, replicate, key, instance_id):
    setting = view["replicates"][replicate]["settings"][key]
    return next(g for g in setting["geometries"] if g["instance_id"] == instance_id)


def group_view(view, replicate, key, instance_id, method):
    geometry = geometry_view(view, replicate, key, instance_id)
    return next(g for g in geometry["groups"] if g["method"] == method)


def test_pinned_manifest_covers_every_archive_input():
    pins = viewer_data.read_pinned_manifest(viewer_data.PINNED_INPUTS_PATH)
    expected = {viewer_data.FREEZE_FILE}
    for replicate in viewer_data.REPLICATES:
        expected |= {
            archive_file(replicate, name)
            for name in ("manifest.json", "summary.json", "rows.json")
        }
        expected |= {
            archive_file(replicate, f"instances/{instance_id}/instance.json")
            for instance_id in ("h4-r1000", *GEOMETRIES)
        }

    assert set(pins["inputs"]) == expected
    assert pins["cited_report"]["path"] == "docs/study-results.md"


def test_every_archive_has_the_expected_row_counts(real_view):
    assert [view["replicate"] for view in real_view["replicates"]] == [0, 1, 2, 3]
    for view in real_view["replicates"]:
        assert view["totals"]["all"] == {
            "planned": 1103,
            "completed": 1101,
            "failed": 2,
        }
        assert view["totals"]["correctness_gate"] == {
            "planned": 14,
            "completed": 14,
            "failed": 0,
        }
        assert view["totals"]["evaluation"] == {
            "planned": 1089,
            "completed": 1087,
            "failed": 2,
        }
        assert view["correctness_gate_passed"] is True
        assert view["status"] == "completed_with_failures"


def test_known_failures_keep_their_null_results(real_view):
    for view in real_view["replicates"]:
        failures = view["failed_rows"]
        identities = {
            (row["instance_id"], row["method"], row["cap"], row["seed"], row["draws"])
            for row in failures
        }
        assert identities == KNOWN_FAILURES
        for row in failures:
            assert row["failure"] == "sqd_dense_disagreement"
            assert row["energy"] is None
            assert row["error"] is None
            assert row["absolute_error"] is None
            assert row["display"]["energy"] == "null"
            assert row["display"]["absolute_error"] == "null"
    assert real_view["failures"]["same_identities_in_all_replicates"] is True


def test_unevaluated_gate_is_not_applied_rather_than_failed(real_view):
    assert read_saved(0, "summary.json")["gate"]["continue"] is False

    gate = real_view["gate"]
    assert gate["status"] == "not_applied"
    assert gate["label"] == "Not applied"
    assert gate["outcome"] is None
    assert gate["primary_replicate"] == 0
    assert all(item["status"] == "not_applied" for item in gate["per_replicate"])
    for word in ("fail", "pivot", "continue:"):
        assert word not in gate["label"].lower()


@pytest.mark.parametrize(
    ("gate", "status", "label"),
    [
        (
            {"evaluated": False, "continue": False, "reasons": []},
            "not_applied",
            "Not applied",
        ),
        ({"evaluated": False, "continue": True}, "not_applied", "Not applied"),
        ({"evaluated": True, "continue": True}, "applied", "Applied: continue"),
        ({"evaluated": True, "continue": False}, "applied", "Applied: pivot"),
    ],
)
def test_gate_mapping_uses_continue_only_when_evaluated(gate, status, label):
    described = viewer_data.describe_gate(gate)

    assert (described["status"], described["label"]) == (status, label)


@pytest.mark.parametrize("evaluated", [None, 0, "false"])
def test_gate_mapping_rejects_a_non_boolean_evaluated_flag(evaluated):
    with pytest.raises(ViewerDataError, match="evaluated"):
        viewer_data.describe_gate({"evaluated": evaluated, "continue": False})


def test_primary_metrics_equal_the_saved_summaries(real_view):
    for replicate in viewer_data.REPLICATES:
        summary = read_saved(replicate, "summary.json")
        saved = {
            (s["instance_id"], s["method"], s["draws"], s["cap"]): s
            for s in summary["settings"]
        }
        for instance_id in GEOMETRIES:
            geometry = geometry_view(real_view, replicate, "S2048_k6", instance_id)
            for group in geometry["groups"]:
                draws = None if group["method"] == "cisd_informed" else 2048
                expected = saved[(instance_id, group["method"], draws, 6)]
                assert group["mean_absolute_error"] == expected["mean_absolute_error"]
                assert group["display"]["error"] == viewer_data.format_hartree(
                    expected["mean_absolute_error"]
                )
            comparison = summary["comparisons"][instance_id]["S2048_k6"]
            shown = geometry["comparison"]
            assert (
                shown["uniform_minus_circuit"]["value"]
                == comparison["circuit_vs_uniform"]["improvement"]
            )
            assert (
                shown["uniform_minus_circuit"]["interval"]
                == comparison["circuit_vs_uniform"]["interval"]
            )
            assert (
                shown["cisd_minus_circuit"]["value"]
                == comparison["circuit_vs_cisd"]["improvement"]
            )


def test_primary_display_matches_the_report_table(real_view):
    # Replicate 0 rows of the report's primary-setting table.
    report_table = {
        "h6-r1200": ("0.0770", "0.1245", "+0.0475", "[0.0396, 0.0545]", "0.0704"),
        "h6-r1800": ("0.1358", "0.3444", "+0.2086", "[0.1931, 0.2202]", "0.2029"),
        "h6-r2200": ("0.4035", "0.4836", "+0.0801", "[0.0423, 0.1091]", "0.3256"),
    }
    for instance_id, (circuit, uniform, gain, interval, cisd) in report_table.items():
        geometry = geometry_view(real_view, 0, "S2048_k6", instance_id)
        errors = {g["method"]: g["display"]["error"] for g in geometry["groups"]}
        difference = geometry["comparison"]["uniform_minus_circuit"]["display"]

        assert (errors["circuit_optimized"], errors["uniform_valid"]) == (
            circuit,
            uniform,
        )
        assert errors["cisd_informed"] == cisd
        assert (difference["value"], difference["interval"]) == (gain, interval)
        assert "multiplicity-adjusted" in difference["meaning"]


def test_cisd_rows_are_deterministic_and_shared_by_both_draw_budgets(real_view):
    for replicate in viewer_data.REPLICATES:
        cisd_rows = [
            row
            for row in read_saved(replicate, "rows.json")
            if row["method"] == "cisd_informed"
        ]
        assert len(cisd_rows) == 11  # 2 H₄ caps and 3 H₆ geometries × 3 caps.
        assert all(row["seed"] is None and row["draws"] is None for row in cisd_rows)
        for instance_id in GEOMETRIES:
            for cap in (4, 6, 8):
                cisd = [
                    group_view(
                        real_view,
                        replicate,
                        f"S{draws}_k{cap}",
                        instance_id,
                        "cisd_informed",
                    )
                    for draws in (512, 2048)
                ]
                assert cisd[0] == cisd[1]
                assert cisd[0]["deterministic"] is True
                assert cisd[0]["draws"] is None
                assert cisd[0]["planned"] == 1
                assert cisd[0]["display"]["draws"] == "none (deterministic)"
                for draws in (512, 2048):
                    sampled = group_view(
                        real_view,
                        replicate,
                        f"S{draws}_k{cap}",
                        instance_id,
                        "circuit_optimized",
                    )
                    assert (sampled["draws"], sampled["planned"]) == (draws, 20)
                    assert sampled["deterministic"] is False


def test_non_primary_settings_keep_their_saved_descriptive_intervals(real_view):
    summary = read_saved(0, "summary.json")
    for instance_id in GEOMETRIES:
        saved = summary["comparisons"][instance_id]["S512_k4"]["circuit_vs_uniform"]
        shown = geometry_view(real_view, 0, "S512_k4", instance_id)["comparison"]
        difference = shown["uniform_minus_circuit"]

        assert difference["percentiles"] == saved["percentiles"] == [2.5, 97.5]
        assert difference["interval"] == saved["interval"]
        assert "descriptive 95%" in difference["display"]["meaning"]
        assert "multiplicity-adjusted" not in difference["display"]["meaning"]

    setting = real_view["replicates"][0]["settings"]["S512_k4"]
    assert setting["is_primary"] is False
    assert real_view["replicates"][0]["settings"]["S2048_k6"]["is_primary"] is True


@pytest.mark.parametrize(("draws", "failed_seed"), [(512, 210), (2048, 220)])
def test_failed_setting_stays_incomplete_with_explicit_counts(
    real_view, draws, failed_seed
):
    key = f"S{draws}_k8"
    for replicate in viewer_data.REPLICATES:
        setting = real_view["replicates"][replicate]["settings"][key]
        uniform = group_view(real_view, replicate, key, "h6-r2200", "uniform_valid")
        comparison = geometry_view(real_view, replicate, key, "h6-r2200")["comparison"]

        assert (uniform["planned"], uniform["completed"], uniform["failed"]) == (
            20,
            19,
            1,
        )
        assert uniform["complete"] is False
        assert uniform["error_basis"] == "completed_rows_only"
        assert "partial: 19 of 20 rows" in uniform["display"]["error"]
        assert comparison["complete"] is False
        assert comparison["uniform_minus_circuit"] is None
        assert comparison["cisd_minus_circuit"] is None
        assert "incomplete" in comparison["display"]["missing_reason"].lower()
        assert setting["counts"] == {"planned": 183, "completed": 182, "failed": 1}
        assert [row["seed"] for row in setting["failed_rows"]] == [failed_seed]
        for instance_id in ("h6-r1200", "h6-r1800"):
            other = geometry_view(real_view, replicate, key, instance_id)
            assert other["comparison"]["complete"] is True


def test_dimensions_and_underfilled_counts_come_from_the_rows(real_view):
    for replicate in (0, 2):
        rows = read_saved(replicate, "rows.json")
        for key, setting in real_view["replicates"][replicate]["settings"].items():
            for geometry in setting["geometries"]:
                for group in geometry["groups"]:
                    members = [
                        row
                        for row in rows
                        if row["instance_id"] == geometry["instance_id"]
                        and row["method"] == group["method"]
                        and row["cap"] == setting["cap"]
                        and row["draws"] == group["draws"]
                        and row["status"] == "completed"
                    ]
                    dimensions = [row["dimension"] for row in members]
                    assert group["dimension_range"] == [
                        min(dimensions),
                        max(dimensions),
                    ]
                    assert group["underfilled"] == sum(
                        r["underfilled"] for r in members
                    )
                    assert group["max_dimension"] == setting["cap"] ** 2

    # The zero-parameter circuit only ever samples the Hartree–Fock string.
    zero = group_view(real_view, 0, "S2048_k6", "h6-r1200", "circuit_zero")
    assert zero["dimension_range"] == [1, 1]
    assert zero["underfilled"] == zero["completed"] == 20


def test_replicate_two_sensitivity_is_derived_from_the_archives(real_view):
    sensitivity = real_view["sensitivity"]
    entries = {e["replicate"]: e for e in sensitivity["by_setting"]["S2048_k6"]}
    summaries = {r: read_saved(r, "summary.json") for r in viewer_data.REPLICATES}

    for replicate, entry in entries.items():
        saved = summaries[replicate]["comparisons"]["h6-r2200"]["S2048_k6"]
        assert (
            entry["groups"]["circuit_optimized"]["mean_absolute_error"]
            == saved["circuit_vs_uniform"]["circuit_mean_absolute_error"]
        )
        assert (
            entry["cisd_minus_circuit"]["value"]
            == saved["circuit_vs_cisd"]["improvement"]
        )
    assert entries[0]["groups"]["circuit_optimized"]["display"]["error"] == "0.4035"
    assert entries[2]["groups"]["circuit_optimized"]["display"]["error"] == "0.1942"

    sign = sensitivity["signs"]["S2048_k6"]
    assert sign["positive"] == [2]
    assert sign["negative"] == [0, 1, 3]
    assert sign["sign_differs"] is True

    fits = {fit["replicate"]: fit for fit in sensitivity["fits"]}
    for replicate, fit in fits.items():
        instance = read_saved(replicate, "instances/h6-r2200/instance.json")
        assert fit["retained_start"] == instance["fit"]["chosen_start"]
        assert fit["fit_energy"] == instance["fit"]["energy"]
    assert fits[2]["retained_start"] == "zeros"
    assert {fits[r]["retained_start"] for r in (0, 1, 3)} == {"perturbed"}
    assert fits[1]["max_parameter_difference_rad"] == 0
    assert fits[3]["max_parameter_difference_rad"] == 0
    assert fits[2]["max_parameter_difference_rad"] > 1.0
    assert all(
        other["max_parameter_difference_rad"] < 1e-3
        for other in sensitivity["other_geometries"]
    )


def test_sources_and_hashes_identify_each_archive(real_view):
    pins = viewer_data.read_pinned_manifest(viewer_data.PINNED_INPUTS_PATH)["inputs"]
    for view in real_view["replicates"]:
        directory = viewer_data.ARCHIVE_DIRECTORY.format(replicate=view["replicate"])
        assert view["run_id"] == f"evaluation-r1-hashseed-{view['replicate']}"
        assert view["python_hash_seed"] == str(view["replicate"])
        for source in view["sources"].values():
            assert source["path"].startswith(directory + "/")
            assert source["sha256"] == pins[source["path"]]
    assert [method["id"] for method in real_view["methods"]] == list(
        viewer_data.METHOD_ORDER
    )
    assert real_view["execution"]["mode"] == "sampled_ideal_local_statevector"
    assert real_view["execution"]["remote_execution"] is False
    assert {item["path"] for item in real_view["provenance"]["inputs"]} == set(pins)
    assert real_view["provenance"]["report"]["status"] == "matches"


def test_missing_pinned_input_is_a_provenance_error(archive_copy):
    archive_copy.path(archive_file(1, "rows.json")).unlink()

    with pytest.raises(ProvenanceError) as caught:
        archive_copy.load()

    assert caught.value.problems == [f"{archive_file(1, 'rows.json')}: missing"]


def test_altered_input_is_refused_and_every_problem_reported(archive_copy):
    summary_path = archive_file(2, "summary.json")
    altered = archive_copy.path(summary_path).read_bytes() + b"\n"
    archive_copy.write_bytes(summary_path, altered, repin=False)
    archive_copy.path(archive_file(3, "manifest.json")).unlink()

    with pytest.raises(ProvenanceError) as caught:
        archive_copy.load()

    problems = caught.value.problems
    assert len(problems) == 2
    assert any(p.startswith(summary_path) and "differs" in p for p in problems)
    assert any(p == f"{archive_file(3, 'manifest.json')}: missing" for p in problems)


def test_pinned_paths_cannot_leave_the_repository(archive_copy):
    pins = archive_copy.pins()
    pins["inputs"]["../outside.json"] = "0" * 64
    archive_copy.pinned_path.write_text(json.dumps(pins))

    with pytest.raises(ProvenanceError, match="inside the repository"):
        archive_copy.load()


def test_changed_cited_report_is_flagged(archive_copy):
    report_path = archive_copy.path("docs/study-results.md")
    report_path.write_text(report_path.read_text() + "\nEdited.\n")

    assert archive_copy.load()["provenance"]["report"]["status"] == "differs"

    report_path.unlink()
    assert archive_copy.load()["provenance"]["report"]["status"] == "missing"


def first_index(rows, **match):
    return next(
        index
        for index, row in enumerate(rows)
        if all(row[key] == value for key, value in match.items())
    )


def fail_row_with_zero_energy(rows, summary, manifest):
    rows[first_index(rows, status="failed")]["energy"] = 0.0


def drop_completed_error(rows, summary, manifest):
    rows[first_index(rows, status="completed")]["absolute_error"] = None


def give_cisd_row_draws(rows, summary, manifest):
    rows[first_index(rows, method="cisd_informed")]["draws"] = 2048


def duplicate_a_row(rows, summary, manifest):
    rows.append(dict(rows[0]))


def remove_a_row(rows, summary, manifest):
    rows.pop(first_index(rows, method="uniform_valid", status="completed"))


def remove_status_field(rows, summary, manifest):
    del rows[5]["status"]


def alter_saved_mean(rows, summary, manifest):
    summary["settings"][20]["mean_absolute_error"] += 1e-6


def mark_incomplete_comparison_complete(rows, summary, manifest):
    summary["comparisons"]["h6-r2200"]["S2048_k8"]["complete"] = True


def miscount_row_statuses(rows, summary, manifest):
    summary["row_statuses"]["failed"] = 0


def claim_hardware_execution(rows, summary, manifest):
    manifest["execution_mode"] = "ionq_hardware"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (fail_row_with_zero_energy, "must keep null"),
        (drop_completed_error, "finite energy"),
        (give_cisd_row_draws, "null seed and draws"),
        (duplicate_a_row, "duplicated rows"),
        (remove_a_row, "planned grid"),
        (remove_status_field, "missing field"),
        (alter_saved_mean, "mean_absolute_error disagrees"),
        (mark_incomplete_comparison_complete, "complete flag"),
        (miscount_row_statuses, "row_statuses"),
        (claim_hardware_execution, "sampled ideal local simulation"),
    ],
)
def test_malformed_records_are_refused(archive_copy, mutate, message):
    names = {
        "rows": "rows.json",
        "summary": "summary.json",
        "manifest": "manifest.json",
    }
    records = {
        key: archive_copy.read_json(archive_file(0, name))
        for key, name in names.items()
    }
    mutate(records["rows"], records["summary"], records["manifest"])
    for key, name in names.items():
        archive_copy.write_json(archive_file(0, name), records[key])

    with pytest.raises(ViewerDataError, match=message):
        archive_copy.load()


def test_non_finite_numbers_are_refused(archive_copy):
    rows_path = archive_file(0, "rows.json")
    text = archive_copy.path(rows_path).read_text()
    archive_copy.write_bytes(
        rows_path,
        text.replace('"spin_square": ', '"spin_square": NaN, "x": ', 1).encode(),
        True,
    )

    with pytest.raises(ViewerDataError, match="non-finite number NaN"):
        archive_copy.load()


def test_group_without_completed_rows_has_no_value_instead_of_zero():
    saved = {
        "method": "uniform_valid",
        "draws": 512,
        "planned": 20,
        "completed": 0,
        "mean_absolute_error": None,
        "mean_dimension": None,
        "underfilled": 0,
        "bound_violations": 0,
    }
    members = [{"status": "failed", "dimension": None, "selected_strings": None}] * 20

    group = viewer_data.build_group(saved, members, cap=6)

    assert group["mean_absolute_error"] is None
    assert group["error_basis"] == "none"
    assert group["display"]["error"] == "no saved value"
    assert group["display"]["error_short"] == "no saved value"
    assert group["display"]["rows"] == "0 / 20 (20 failed)"
    assert group["dimension_range"] is None


def test_display_formatting_keeps_signs_units_and_nulls():
    assert viewer_data.format_hartree(-0.00657) == "−0.0066"
    assert viewer_data.format_hartree(-0.00001) == "0.0000"
    assert viewer_data.format_signed_hartree(0.0475) == "+0.0475"
    assert viewer_data.format_interval([-0.0906, -0.0659]) == "[−0.0906, −0.0659]"
    assert viewer_data.format_energy(None) == "null"
    assert viewer_data.format_precise(0.00580853978066731) == "0.00580854"
    assert viewer_data.format_seconds(274.73) == "274.7 s"
    # Saved CISD solve time at r = 2.2 Å in replicate 0.
    assert viewer_data.format_seconds(0.016495374962687492) == "0.016 s"
    assert viewer_data.describe_percentiles([100 / 120, 100 - 100 / 120]).startswith(
        "multiplicity-adjusted"
    )
    assert viewer_data.describe_percentiles([2.5, 97.5]).startswith("descriptive 95%")


def test_fixed_axis_covers_every_saved_error(real_view):
    axis = real_view["axis"]
    largest = max(
        group["mean_absolute_error"]
        for view in real_view["replicates"]
        for setting in view["settings"].values()
        for geometry in setting["geometries"]
        for group in geometry["groups"]
    )

    assert axis["max"] >= largest
    assert axis["ticks"][0] == 0
    assert math.isclose(axis["ticks"][-1], axis["max"])
    assert len(axis["tick_labels"]) == len(axis["ticks"])


def test_malformed_sanity_settings_are_refused(archive_copy):
    manifest_path = archive_file(1, "manifest.json")
    manifest = archive_copy.read_json(manifest_path)
    manifest["settings"]["sanity"]["seeds"] = "101"
    archive_copy.write_json(manifest_path, manifest)

    with pytest.raises(ViewerDataError, match="settings.sanity.seeds must list"):
        archive_copy.load()


def test_unanticipated_structure_is_a_data_error_not_a_crash(archive_copy):
    instance_path = archive_file(2, "instances/h6-r1800/instance.json")
    record = archive_copy.read_json(instance_path)
    record["instance"]["seconds"] = [0.02]
    archive_copy.write_json(instance_path, record)

    with pytest.raises(ViewerDataError, match="unexpected structure: AttributeError"):
        archive_copy.load()


def test_row_identity_names_the_molecule_and_deterministic_rows():
    sampled = {
        "instance_id": "h6-r2200",
        "spacing_angstrom": 2.2,
        "method": "uniform_valid",
        "cap": 8,
        "seed": 210,
        "draws": 512,
    }
    deterministic = {
        **sampled,
        "instance_id": "h4-r1000",
        "spacing_angstrom": 1.0,
        "method": "cisd_informed",
        "seed": None,
        "draws": None,
    }

    assert viewer_data.describe_row_identity(sampled) == (
        "H₆ r = 2.2 Å, Uniform valid samples, k = 8, seed 210, S = 512"
    )
    assert viewer_data.describe_row_identity(deterministic) == (
        "H₄ r = 1 Å, CISD-informed selection, k = 8, deterministic (no seed or draws)"
    )


def test_zero_width_intervals_coincide_with_a_single_circuit_selection(real_view):
    for view in real_view["replicates"]:
        for setting in view["settings"].values():
            for geometry in setting["geometries"]:
                difference = geometry["comparison"]["cisd_minus_circuit"]
                if difference is None:
                    continue
                circuit = geometry["groups"][0]
                assert circuit["method"] == "circuit_optimized"
                single = circuit["distinct_selections"] == 1
                assert difference["degenerate_interval"] is single
                assert (
                    "Zero-width interval" in difference["display"]["meaning"]
                ) is single
