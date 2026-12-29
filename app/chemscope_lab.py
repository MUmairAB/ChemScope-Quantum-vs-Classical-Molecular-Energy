"""Run one H4 circuit on a simulator and solve the selected configurations with NumPy."""

import base64
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
from io import BytesIO
import json
from math import isfinite
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import qiskit
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.providers.basic_provider import BasicSimulator

from chemscope_counts import normalize_counts, require_reported_shots
from chemscope_selection import (
    select_from_counts,
    select_spin_strings,
    archived_cisd_scores,
)
from numpy_projector import pauli_sum, project_selection, sector_strings

INPUT_PATH = "chemscope_lab_input.json"
INPUT_SHA256 = "42743fd3c59e11daf886eb169d63f489e3704e53c0dc160af23b9c651af04eab"
SEED = 20261011
_attempted = False
_job = None
_record = None


def load_input():
    content = (Path(__file__).resolve().parent / INPUT_PATH).read_bytes()
    if sha256(content).hexdigest() != INPUT_SHA256:
        raise ValueError("The experiment input differs from its saved hash.")
    return json.loads(content)


def validate_settings(shots, cap):
    if type(shots) is not int or shots not in (128, 512, 1024):
        raise ValueError("Shots must be 128, 512, or 1024.")
    if type(cap) is not int or cap not in (2, 4, 6):
        raise ValueError("Per-spin cap must be 2, 4, or 6.")


def molecular_circuit(inputs=None):
    inputs = inputs or load_input()
    circuit = QuantumCircuit(8, name="chemscope_h4_archived_fitted")
    circuit.global_phase = inputs["circuit"]["global_phase"]
    for operation in inputs["circuit"]["operations"]:
        name, qubits, parameters = (
            operation["name"],
            operation["qubits"],
            operation["parameters"],
        )
        if name not in {"cx", "rz", "sx", "x"}:
            raise ValueError(f"Unsupported archived operation: {name}")
        getattr(circuit, name)(*parameters, *qubits)
    return circuit


def build_experiment():
    circuit = QuantumCircuit(10, name="chemscope_h4_live_marked")
    circuit.compose(molecular_circuit(), range(8), inplace=True)
    circuit.x(8)
    circuit.measure_all()
    return circuit


def circuit_artifact(circuit):
    stream = BytesIO()
    qpy.dump(circuit, stream)
    content = stream.getvalue()
    return {
        "qpy_base64": base64.b64encode(content).decode(),
        "qpy_sha256": sha256(content).hexdigest(),
        "qubits": circuit.num_qubits,
        "operations": dict(circuit.count_ops()),
    }


def backend_info(backend):
    name = getattr(backend, "name", "unknown")
    name = name() if callable(name) else name
    noise = getattr(getattr(backend, "options", None), "noise_model", None)
    return {
        "name": str(name),
        "class": f"{type(backend).__module__}.{type(backend).__qualname__}",
        "noise_model": None if noise is None else str(noise),
        "basic_simulator": isinstance(backend, BasicSimulator),
    }


def analyze_counts(raw_counts, shots, cap):
    validate_settings(shots, cap)
    counts = normalize_counts(raw_counts, 10, shots)
    markers, molecular = {}, {}
    for bits, count in counts.items():
        markers[bits[:2]] = markers.get(bits[:2], 0) + count
        outcome = int(bits[2:], 2)
        molecular[outcome] = molecular.get(outcome, 0) + count
    modes = [bits for bits, count in markers.items() if count == max(markers.values())]
    if modes != ["01"]:
        raise ValueError(f"Constant-bit ordering check refused: {modes}; expected 01.")
    selection = select_from_counts(molecular, 4, (2, 2), cap)
    inputs = load_input()
    hamiltonian = inputs["hamiltonian"]
    pauli = pauli_sum(
        hamiltonian["labels"], [complex(*c) for c in hamiltonian["coefficients"]], 8
    )
    all_strings = list(map(int, sector_strings(4, 2)))
    other_strings = [s for s in all_strings if s != 3]
    uniform = [3] + list(
        map(
            int,
            np.random.default_rng(SEED).choice(other_strings, cap - 1, replace=False),
        )
    )
    cisd_scores = archived_cisd_scores(inputs["cisd"]["pooled_weights"])
    cisd = select_spin_strings(cisd_scores, 3, cap)
    rows = []
    for label, strings, preparation in (
        (
            "Backend-selected",
            selection["selected_strings"],
            "one circuit; archived fit reused",
        ),
        ("Uniform strings", uniform, "classical seeded selection; zero quantum shots"),
        ("Archived CISD strings", cisd, "archived CISD weights; no new CISD solve"),
        ("Hartree–Fock", [3], "fixed determinant; dimension 1"),
    ):
        projected = project_selection(
            pauli,
            strings,
            4,
            (2, 2),
            inputs["instance"]["nuclear_repulsion"],
            reference_energy=inputs["reference"]["energy"],
        )
        rows.append(
            {"label": label, "preparation": preparation, "projection": projected}
        )
    return {
        "selection": selection,
        "rows": rows,
        "mapping": {
            "expected": "01",
            "counts": markers,
            "agreement_fraction": markers.get("01", 0) / shots,
            "note": "Partial ordering check. Marker errors retained; no marker postselection.",
        },
        "reference_energy": inputs["reference"]["energy"],
        "uniform_seed": SEED,
        "comparison_note": "Common selection cap; actual dimensions can differ. Archived preparation costs are unequal. One live run, no improvement gate, statistical advantage or matched benchmark.",
    }


def preserve_raw_value(value):
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {str(k): preserve_raw_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [preserve_raw_value(v) for v in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real) and isfinite(value):
        return float(value)
    return {"type": type(value).__name__, "representation": repr(value)}


def record_error(stage, error):
    _record["error"] = str(error)
    _record["history"].append(
        {
            "stage": stage,
            "error": str(error),
            "utc": datetime.now(timezone.utc).isoformat(),
        }
    )


def info_json(backend):
    return json.dumps(backend_info(backend), allow_nan=False)


def submit_json(backend, shots=512, cap=2):
    global _attempted, _job, _record
    validate_settings(shots, cap)
    if _attempted:
        raise ValueError(
            "The experiment runs once per page load. Reload the page to run it again."
        )
    info = backend_info(backend)
    if not info["basic_simulator"] and "simulator" not in info["name"].lower():
        raise ValueError("Choose a simulator. Hardware submission is disabled.")
    inputs = load_input()
    circuit = build_experiment()
    compiled = transpile(
        circuit, backend=backend, optimization_level=0, seed_transpiler=0
    )
    try:
        ionq_version = metadata.version("qiskit-ionq")
    except metadata.PackageNotFoundError:
        ionq_version = None
    _record = {
        "schema": "chemscope-live-lab",
        "schema_version": 1,
        "lab_version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "submitting",
        "requested_shots": shots,
        "cap": cap,
        "backend": info,
        "environment": {
            "qiskit": qiskit.__version__,
            "numpy": np.__version__,
            "qiskit_ionq": ionq_version,
        },
        "transpilation": {"optimization_level": 0, "seed_transpiler": 0},
        "run_options": {"seed_simulator": SEED} if info["basic_simulator"] else {},
        "logical_circuit": circuit_artifact(circuit),
        "compiled_circuit": circuit_artifact(compiled),
        "input_sha256": INPUT_SHA256,
        "source": inputs["source"],
        "instance": inputs["instance"],
        "archived_preparation": {"fit": inputs["fit"], "cisd": inputs["cisd"]},
        "bit_order": "q0 rightmost; alpha q0..3; beta q4..7; marker q8=1,q9=0",
        "job_id": None,
        "raw_counts": None,
        "analysis": None,
        "error": None,
        "history": [],
        "backend_run_calls": 1,
        "execution_label": (
            "sampled ideal simulation: Qiskit BasicSimulator"
            if info["basic_simulator"]
            else "Selected simulator counts; sampling/noise semantics not independently established. Projection is descriptive."
        ),
        "scope": "Separate integration demonstration; no archived row replaced; revision-1 gate remains NOT APPLIED. No confidence interval or quantum advantage claim.",
    }
    _attempted = True
    try:
        _job = backend.run(compiled, shots=shots, **_record["run_options"])
    except Exception as error:
        _record["status"] = "submission_failed"
        record_error(
            "submission",
            f"{type(error).__name__}: {error}. A job may exist; check it before running again.",
        )
        return download_json()
    try:
        job_id = _job.job_id()
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("No usable string job ID.")
        _record["job_id"] = job_id
    except Exception as error:
        record_error("job_id", error)
    _record["status"] = "pending"
    return collect_json()


def collect_json():
    if _job is None:
        if _record is None:
            raise ValueError("No job attempted.")
        return download_json()
    if _record["status"] in {"complete", "refused", "job_failed"}:
        return download_json()
    try:
        status = _job.status()
        name = getattr(status, "name", str(status))
        _record["job_status"] = name
        if name in {"ERROR", "CANCELLED"}:
            _record["status"] = "job_failed"
            record_error("job_status", f"Job ended with {name}.")
        elif name == "DONE":
            result = _job.result()
            _record["result_type"] = (
                f"{type(result).__module__}.{type(result).__name__}"
            )
            _record["raw_result"] = preserve_raw_value(result.to_dict())
            if len(result.results) != 1:
                raise ValueError("Expected exactly one circuit result.")
            raw_counts = dict(result.get_counts(0))
            _record["raw_counts"] = {
                str(k): preserve_raw_value(v) for k, v in raw_counts.items()
            }
            _record["result_job_id"] = getattr(result, "job_id", None)
            _record["reported_shots"] = preserve_raw_value(
                getattr(result.results[0], "shots", None)
            )
            try:
                if (
                    _record["result_job_id"]
                    and _record["result_job_id"] != _record["job_id"]
                ):
                    raise ValueError("Result job ID differs from submitted job ID.")
                require_reported_shots(
                    getattr(result.results[0], "shots", None),
                    _record["requested_shots"],
                )
                _record["analysis"] = analyze_counts(
                    raw_counts, _record["requested_shots"], _record["cap"]
                )
            except Exception as error:
                _record["status"] = "refused"
                record_error("analysis", error)
            else:
                _record["status"] = "complete"
                _record["error"] = None
    except Exception as error:
        _record["status"] = "retrieval_failed"
        record_error(
            "retrieval",
            f"{type(error).__name__}: {error}. Check the same job again; no resubmission.",
        )
    return download_json()


def download_json():
    if _record is None:
        raise ValueError("No record available.")
    return json.dumps(_record, allow_nan=False)
