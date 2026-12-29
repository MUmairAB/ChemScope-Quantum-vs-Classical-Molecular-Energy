"""Replay of saved artifacts: a clean tiny run verifies and a tampered draw is caught."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

from chemscope import circuits, pilot

VERIFIER_PATH = Path(__file__).resolve().parents[2] / "scripts" / "verify_pilot.py"


def load_verifier():
    spec = spec_from_file_location("verify_pilot", VERIFIER_PATH)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tiny_run(tmp_path, monkeypatch):
    monkeypatch.setattr(circuits, "MAX_CALLS_PER_START", 14)
    monkeypatch.setattr(pilot, "CHAIN_ATOMS", 4)
    monkeypatch.setattr(pilot, "CAPS", (2, 6))
    monkeypatch.setattr(
        pilot, "STAGES", {"development": {"spacings": (1.1,), "seeds": (101, 102)}}
    )
    output_dir = tmp_path / "tiny"
    pilot.run_pilot("development", output_dir)
    return output_dir


def test_clean_run_replays_every_artifact(tiny_run):
    result = load_verifier().verify_run(tiny_run)

    assert result["status"] == "verified"
    # Two H₄ geometries: correctness gate (1 seed) and stage (2 seeds), three sampled methods.
    assert result["checks"]["draw_streams"] == 3 + 6
    assert result["checks"]["rows"] == 14 + 26
    assert result["worst_energy_difference_hartree"] <= 1e-8


def test_refit_from_the_archived_hamiltonian_reproduces_every_call(tiny_run):
    result = load_verifier().verify_run(tiny_run, refit=True)

    assert result["checks"]["refits"] == 2


def test_refit_rejects_settings_that_differ_from_the_run(tiny_run, monkeypatch):
    monkeypatch.setattr(circuits, "COBYLA_RHOBEG", 0.3)

    with pytest.raises(ValueError, match="fit settings differ"):
        load_verifier().verify_run(tiny_run, refit=True)


def test_a_tampered_draw_is_detected(tiny_run):
    draws_path = tiny_run / "instances" / "h4-r1100" / "draws" / "seed-102.npz"
    draws = dict(np.load(draws_path))
    draws["uniform_valid"] = draws["uniform_valid"][::-1].copy()
    np.savez(draws_path, **draws)

    with pytest.raises(ValueError, match="draws do not replay"):
        load_verifier().verify_run(tiny_run)


def test_a_tampered_reference_circuit_is_detected(tiny_run):
    circuit_path = tiny_run / "instances/h4-r1100/ansatz_reference.qpy"
    circuit_path.write_bytes(circuit_path.read_bytes() + b"tampered")

    with pytest.raises(ValueError, match="reference_qpy hash mismatch"):
        load_verifier().verify_run(tiny_run)
