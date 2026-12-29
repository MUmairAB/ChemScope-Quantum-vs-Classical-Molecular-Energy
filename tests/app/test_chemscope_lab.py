"""Check the live H4 experiment, its refusals and its single run."""

import base64
import importlib
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit import qpy
from qiskit.providers import JobStatus
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.quantum_info import Statevector

import chemscope_lab

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def lab():
    return importlib.reload(chemscope_lab)


def test_archived_probabilities_and_circuit(lab):
    fixture = json.loads((FIXTURES / "ideal_probabilities.json").read_text())
    expected = np.asarray(fixture["probabilities"])
    circuit = lab.molecular_circuit()
    assert circuit.num_qubits == 8
    assert circuit.count_ops()["cx"] == 368
    assert (
        np.max(np.abs(Statevector.from_instruction(circuit).probabilities() - expected))
        < 1e-12
    )
    marked = lab.build_experiment().remove_final_measurements(inplace=False)
    probabilities = Statevector.from_instruction(marked).probabilities()
    assert np.sum(probabilities[256:512]) == pytest.approx(1, abs=1e-12)
    assert np.max(np.abs(probabilities[256:512] - expected)) < 1e-12


@pytest.mark.parametrize("cap", [2, 4, 6])
def test_projected_baselines_and_all_sector_counting(lab, cap):
    analysis = lab.analyze_counts({"0100110011": 128}, 128, cap)
    selected = analysis["selection"]
    assert selected["underfilled"] and selected["dimension"] == 1
    assert selected["valid_shots"] == 128 and selected["rejected_shots"] == 0
    rows = {r["label"]: r["projection"] for r in analysis["rows"]}
    assert rows["Hartree–Fock"]["total_energy_hartree"] == pytest.approx(
        lab.load_input()["instance"]["hf_energy"], abs=1e-12
    )
    assert rows["Uniform strings"]["dimension"] == cap * cap
    assert rows["Archived CISD strings"]["dimension"] == cap * cap
    for row in rows.values():
        assert row["error_hartree"] >= -1e-9
    if cap == 6:
        assert rows["Uniform strings"]["total_energy_hartree"] == pytest.approx(
            analysis["reference_energy"], abs=1e-12
        )
        assert rows["Archived CISD strings"]["total_energy_hartree"] == pytest.approx(
            analysis["reference_energy"], abs=1e-12
        )


def test_particle_filter_and_marker_errors_retained(lab):
    analysis = lab.analyze_counts(
        {"0100110011": 64, "0100000000": 32, "0000110011": 32}, 128, 2
    )
    assert analysis["selection"]["valid_shots"] == 96
    assert analysis["selection"]["rejected_shots"] == 32
    assert analysis["mapping"]["agreement_fraction"] == 0.75
    assert analysis["selection"]["total_shots"] == 128


@pytest.mark.parametrize(
    "counts",
    [
        {"1000110011": 128},
        {"0100110011": 64, "1000110011": 64},
        {"0100110011": 127},
        {"0100110011": 129},
        {"0100110011": 128.0},
        {"0100110011": True},
        {"0100110011": float("nan")},
        {"0100110011": -128},
        {"00110011": 128},
        {"01 00110011": 128},
    ],
)
def test_invalid_counts_refused(lab, counts):
    with pytest.raises(ValueError):
        lab.analyze_counts(counts, 128, 2)


def test_real_basic_run_exports_qpy_and_reanalysis(lab):
    record = json.loads(lab.submit_json(BasicSimulator()))
    assert record["status"] == "complete" and record["error"] is None
    assert record["reported_shots"] == 512
    assert record["job_id"] == record["raw_result"]["job_id"]
    assert sum(record["raw_counts"].values()) == 512
    circuit = qpy.load(
        BytesIO(base64.b64decode(record["logical_circuit"]["qpy_base64"]))
    )[0]
    assert circuit.num_qubits == 10
    again = lab.analyze_counts(record["raw_counts"], 512, 2)
    assert again["selection"] == record["analysis"]["selection"]
    assert (
        again["rows"][0]["projection"]["total_energy_hartree"]
        == record["analysis"]["rows"][0]["projection"]["total_energy_hartree"]
    )
    with pytest.raises(ValueError, match="once per page load"):
        lab.submit_json(BasicSimulator())


class CountingBackend(BasicSimulator):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.saved_job = None

    def run(self, *args, **kwargs):
        self.calls += 1
        self.saved_job = super().run(*args, **kwargs)
        return self.saved_job


def test_pending_same_job_recovery(lab, monkeypatch):
    backend = CountingBackend()
    original_collect = lab.collect_json
    monkeypatch.setattr(lab, "collect_json", lab.download_json)
    pending = json.loads(lab.submit_json(backend))
    assert pending["status"] == "pending" and backend.calls == 1
    monkeypatch.setattr(lab, "collect_json", original_collect)
    job = backend.saved_job
    original_result = job.result
    job.result = lambda: (_ for _ in ()).throw(TimeoutError("transient retrieval"))
    failed = json.loads(lab.collect_json())
    assert failed["status"] == "retrieval_failed"
    job.result = original_result
    recovered = json.loads(lab.collect_json())
    assert recovered["status"] == "complete"
    assert recovered["job_id"] == pending["job_id"]
    assert backend.calls == 1 and recovered["history"][0]["stage"] == "retrieval"


def test_ambiguous_submission_never_retried(lab):
    class Failed(CountingBackend):
        def run(self, *args, **kwargs):
            self.calls += 1
            raise TimeoutError("submission timed out")

    backend = Failed()
    record = json.loads(lab.submit_json(backend))
    assert record["status"] == "submission_failed"
    with pytest.raises(ValueError):
        lab.submit_json(backend)
    assert json.loads(lab.collect_json())["status"] == "submission_failed"
    assert backend.calls == 1


@pytest.mark.parametrize(
    "fault", ["float_counts", "nan_counts", "wrong_job_id", "wrong_shots"]
)
def test_refused_provider_counts_preserve_raw(lab, monkeypatch, fault):
    backend = CountingBackend()
    original_collect = lab.collect_json
    monkeypatch.setattr(lab, "collect_json", lab.download_json)
    lab.submit_json(backend)
    monkeypatch.setattr(lab, "collect_json", original_collect)
    result = backend.saved_job.result()
    if fault in {"float_counts", "nan_counts"}:
        result.get_counts = lambda index: {
            "0100110011": 512.0 if fault == "float_counts" else float("nan")
        }
    elif fault == "wrong_job_id":
        result.job_id = "another-job"
    else:
        result.results[0].shots = 513
    backend.saved_job.result = lambda: result
    record = json.loads(lab.collect_json())
    assert record["status"] == "refused" and record["analysis"] is None
    assert record["raw_counts"] is not None and record["raw_result"] is not None
    assert backend.calls == 1
    if fault == "nan_counts":
        assert record["raw_counts"]["0100110011"]["representation"] == "nan"
    assert json.loads(lab.collect_json())["status"] == "refused"


def test_hardware_guard_before_run(lab):
    backend = SimpleNamespace(
        name="ionq.qpu.aria", run=lambda *_: pytest.fail("hardware called")
    )
    with pytest.raises(ValueError, match="Hardware"):
        lab.submit_json(backend)


@pytest.mark.parametrize(
    "shots,cap", [(True, 2), (512, True), (0, 2), (256, 2), (512, 3), (512.0, 2)]
)
def test_bad_settings_before_submission(lab, shots, cap):
    backend = CountingBackend()
    with pytest.raises(ValueError):
        lab.submit_json(backend, shots, cap)
    assert backend.calls == 0
