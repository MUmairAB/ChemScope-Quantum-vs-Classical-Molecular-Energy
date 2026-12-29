"""Replay a completed ChemScope run from its saved artifacts; a replay is not new evidence.

Checks source hashes, regenerates the reference energy from saved integrals, circuit
probabilities from the saved QPY circuit and parameters, every draw from its recorded
seed stream, every selection from saved draws, every projected energy, and the summary.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from qiskit import qpy
from qiskit.quantum_info import SparsePauliOp

from chemscope import circuits, pilot
from chemscope.circuits import circuit_state, outcome_probabilities
from chemscope.molecules import MolecularInstance, determinant_hamiltonian
from chemscope.qubits import check_qubit_hamiltonian, hartree_fock_string
from chemscope.sources import (
    cisd_scores,
    draw_circuit_outcomes,
    draw_uniform_valid_outcomes,
    method_generator,
    pooled_string_counts,
    select_spin_strings,
    valid_mask,
)
from chemscope.subspace import projected_energy

ENERGY_TOLERANCE = 1e-8
PROBABILITY_TOLERANCE = 1e-12
VALIDITY_SUFFIX = pilot.VALIDITY_SUFFIX


def read_json(path: Path):
    return json.loads(path.read_text())


def saved_instance(instance_dir: Path) -> tuple[MolecularInstance, dict]:
    """Rebuild an instance from saved integrals, without rerunning RHF."""
    record = read_json(instance_dir / "instance.json")
    integrals = np.load(instance_dir / "integrals.npz")
    details = record["instance"]
    instance = MolecularInstance(
        num_atoms=details["num_atoms"],
        spacing_angstrom=details["spacing_angstrom"],
        num_orbitals=details["num_orbitals"],
        num_electrons=tuple(details["num_electrons"]),
        nuclear_repulsion=details["nuclear_repulsion"],
        hf_energy=details["hf_energy"],
        orbital_energies=integrals["orbital_energies"],
        orbital_coefficients=integrals["orbital_coefficients"],
        one_body=integrals["one_body"],
        two_body=integrals["two_body"],
        mean_field=None,
    )
    return instance, record


def archived_hamiltonian(instance_dir: Path) -> SparsePauliOp:
    archive = np.load(instance_dir / "hamiltonian.npz")
    return SparsePauliOp(archive["labels"].tolist(), archive["coefficients"])


def refit_matches_trace(
    instance_dir, record, synthesized, hamiltonian, instance
) -> None:
    """Rerun COBYLA from archived inputs; every call must match the saved trace exactly."""
    current_settings = {
        "max_calls_per_start": circuits.MAX_CALLS_PER_START,
        "rhobeg": circuits.COBYLA_RHOBEG,
        "tol": circuits.COBYLA_TOL,
        "perturbation_seed": circuits.PERTURBATION_SEED,
        "perturbation_scale": circuits.PERTURBATION_SCALE,
        "time_limit_seconds": circuits.FIT_TIME_LIMIT_SECONDS,
    }
    recorded_settings = {
        key: record["fit"]["settings"][key] for key in current_settings
    }
    if current_settings != recorded_settings:
        raise ValueError(
            f"{instance_dir.name}: fit settings differ from the recorded run."
        )
    fit, traces = circuits.fit_parameters(
        synthesized, hamiltonian, instance.nuclear_repulsion
    )
    saved_trace = np.load(instance_dir / "fit_trace.npz")
    for start, trace in traces.items():
        for name in ("energies", "parameters"):
            if not np.array_equal(trace[name], saved_trace[f"{start}_{name}"]):
                raise ValueError(
                    f"{instance_dir.name}: refit {start} {name} differ from the trace."
                )
    if fit.get("parameters") != record["fit"].get("parameters"):
        raise ValueError(f"{instance_dir.name}: refit chose different parameters.")


def verify_run(run_dir: Path, refit: bool = False) -> dict:
    started = perf_counter()
    manifest = read_json(run_dir / "manifest.json")
    if not manifest.get("complete"):
        raise ValueError(
            "Replay requires a run whose planned stage was fully attempted."
        )
    for relative, digest in manifest["source_sha256"].items():
        if sha256((run_dir / "source" / relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Snapshot hash mismatch: {relative}")
    current = pilot.current_source_hashes()
    code_mismatches = sorted(
        relative
        for relative, digest in manifest["source_sha256"].items()
        if relative.endswith(".py") and current.get(relative) != digest
    )
    if code_mismatches:
        raise ValueError(
            "Loaded chemscope code differs from the run; put <run>/source/src on "
            f"PYTHONPATH to replay the archived version: {code_mismatches}"
        )

    rows = read_json(run_dir / "rows.json")
    checks = {
        "instances": 0,
        "refits": 0,
        "probability_vectors": 0,
        "draw_streams": 0,
        "rows": 0,
    }
    worst_energy_difference = 0.0
    for instance_dir in sorted((run_dir / "instances").iterdir()):
        instance, record = saved_instance(instance_dir)
        for artifact in ("reference_qpy", "synthesized_qpy"):
            expected = record["circuit"][artifact]
            if (
                sha256((instance_dir / expected["path"]).read_bytes()).hexdigest()
                != expected["sha256"]
            ):
                raise ValueError(f"{instance_dir.name}: {artifact} hash mismatch.")
        matrix = determinant_hamiltonian(instance)
        reference_energy = (
            float(np.linalg.eigvalsh(matrix)[0]) + instance.nuclear_repulsion
        )
        if abs(reference_energy - record["reference"]["energy"]) > ENERGY_TOLERANCE:
            raise ValueError(f"{instance_dir.name}: reference energy does not replay.")

        with (instance_dir / "ansatz_synthesized.qpy").open("rb") as stream:
            synthesized = qpy.load(stream)[0]
        hamiltonian = archived_hamiltonian(instance_dir)
        check_qubit_hamiltonian(instance, hamiltonian, matrix)
        if refit:
            refit_matches_trace(
                instance_dir, record, synthesized, hamiltonian, instance
            )
            checks["refits"] += 1
        saved_probabilities = np.load(instance_dir / "probabilities.npz")
        parameters = {"circuit_zero": np.zeros(synthesized.num_parameters)}
        if record["fit"]["status"] == "completed":
            parameters["circuit_optimized"] = np.array(record["fit"]["parameters"])
        probabilities = {}
        for method, values in parameters.items():
            probabilities[method] = outcome_probabilities(
                circuit_state(synthesized, values)
            )
            if (
                np.max(np.abs(probabilities[method] - saved_probabilities[method]))
                > PROBABILITY_TOLERANCE
            ):
                raise ValueError(
                    f"{instance_dir.name}: {method} probabilities do not replay."
                )
            checks["probability_vectors"] += 1

        instance_rows = [row for row in rows if row["instance_id"] == instance_dir.name]
        hartree_fock = hartree_fock_string(instance.num_electrons[0])
        seeds = sorted(
            {row["seed"] for row in instance_rows if row["seed"] is not None}
        )
        for seed in seeds:
            saved_draws = np.load(instance_dir / "draws" / f"seed-{seed:03d}.npz")
            for method in (
                name for name in saved_draws.files if not name.endswith(VALIDITY_SUFFIX)
            ):
                if not np.array_equal(
                    saved_draws[f"{method}{VALIDITY_SUFFIX}"],
                    valid_mask(saved_draws[method], instance),
                ):
                    raise ValueError(
                        f"{instance_dir.name} seed {seed} {method}: validity flags differ."
                    )
                generator = method_generator(seed, instance, method)
                if method == "uniform_valid":
                    replayed = draw_uniform_valid_outcomes(
                        instance, max(pilot.DRAW_BUDGETS), generator
                    )
                else:
                    # Draw from the saved vector so replay matches the run bit for bit.
                    replayed = draw_circuit_outcomes(
                        saved_probabilities[method], max(pilot.DRAW_BUDGETS), generator
                    )
                if not np.array_equal(replayed, saved_draws[method]):
                    raise ValueError(
                        f"{instance_dir.name} seed {seed} {method}: draws do not replay."
                    )
                checks["draw_streams"] += 1

        cisd_weights = record.get("cisd", {}).get("pooled_weights")
        for row in instance_rows:
            if row["status"] != "completed":
                continue
            if row["method"] == "cisd_informed":
                selection = select_spin_strings(
                    cisd_scores(cisd_weights), hartree_fock, row["cap"]
                )
            else:
                draws = np.load(instance_dir / "draws" / f"seed-{row['seed']:03d}.npz")[
                    row["method"]
                ]
                counts = pooled_string_counts(draws[: row["draws"]], instance)
                selection = select_spin_strings(counts, hartree_fock, row["cap"])
            if sorted(selection) != row["selected_strings"]:
                raise ValueError(f"Selection does not replay for row {row}.")
            result = projected_energy(instance, selection, matrix, reference_energy)
            difference = abs(result["energy"] - row["energy"])
            worst_energy_difference = max(worst_energy_difference, difference)
            if result["status"] != "completed" or difference > ENERGY_TOLERANCE:
                raise ValueError(f"Projected energy does not replay for row {row}.")
            checks["rows"] += 1
        checks["instances"] += 1

    primary_instances = [
        instance_id
        for instance_id in dict.fromkeys(
            row["instance_id"] for row in rows if row["role"] == manifest["stage"]
        )
    ]
    replayed_summary = pilot.summarize(rows, manifest["stage"], primary_instances)
    if replayed_summary != read_json(run_dir / "summary.json"):
        raise ValueError("The summary does not replay from rows.json.")
    return {
        "status": "verified",
        "verification_mode": "saved_artifact_replay_not_new_evidence",
        "run": str(run_dir),
        "checks": checks,
        "refit_from_archived_hamiltonian": refit,
        "worst_energy_difference_hartree": worst_energy_difference,
        "summary_recomputed": True,
        "verifier_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_seconds": perf_counter() - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="rerun COBYLA from archived inputs (several minutes per H6)",
    )
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError(f"Existing verification retained: {arguments.output}")
    result = verify_run(arguments.run, refit=arguments.refit)
    arguments.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
