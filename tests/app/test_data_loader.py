"""Check that a changed or missing study file is refused instead of shown."""

import json

import pytest

import data_loader
import viewer_data

INPUTS = list(
    viewer_data.read_pinned_manifest(viewer_data.PINNED_INPUTS_PATH)["inputs"]
)


@pytest.fixture
def copied_study(archive_copy, monkeypatch):
    monkeypatch.setattr(viewer_data, "REPO_ROOT", archive_copy.root)
    monkeypatch.setattr(viewer_data, "PINNED_INPUTS_PATH", archive_copy.pinned_path)
    load_study = viewer_data.load_viewer_data
    monkeypatch.setattr(
        viewer_data,
        "load_viewer_data",
        lambda: load_study(archive_copy.root, archive_copy.pinned_path),
    )
    return archive_copy


def test_study_response_equals_the_checked_view(real_view):
    response = json.loads(data_loader.study_json())
    assert response["ok"] is True and response["payload"] == real_view
    assert len(INPUTS) == 29


@pytest.mark.parametrize("name", INPUTS)
def test_each_changed_input_refuses_all_results(copied_study, name):
    path = copied_study.path(name)
    path.write_bytes(path.read_bytes() + b" ")
    response = json.loads(data_loader.study_json())
    assert response["ok"] is False
    assert response["payload"]["kind"] == "provenance_error"
    assert "replicates" not in response["payload"]
    assert any(name in problem for problem in response["payload"]["problems"])


@pytest.mark.parametrize("change", ["differs", "missing"])
def test_changed_report_is_refused_but_the_study_stays_available(copied_study, change):
    report = copied_study.path(data_loader.REPORT_PATH)
    if change == "differs":
        report.write_bytes(report.read_bytes() + b"changed")
    else:
        report.unlink()
    study = json.loads(data_loader.study_json())
    assert study["ok"] is True
    assert study["payload"]["provenance"]["report"]["status"] == change
    assert json.loads(data_loader.report_json())["ok"] is False


def test_review_notes_are_not_part_of_the_saved_records():
    freeze = json.loads((viewer_data.REPO_ROOT / INPUTS[0]).read_text())
    assert set(freeze) == {
        "protocol",
        "revision",
        "status",
        "frozen_utc",
        "primary_python_hash_seed",
        "robustness_python_hash_seeds",
        "source_sha256",
    }
