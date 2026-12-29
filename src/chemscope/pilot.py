"""Run the ChemScope configuration-source pilot with provenance and failure accounting."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import resource
import shutil
from time import perf_counter

import numpy as np
from qiskit import qpy

from chemscope import analysis
from chemscope.circuits import (
    build_reference_ansatz,
    circuit_energy,
    circuit_state,
    excitation_list,
    fit_parameters,
    outcome_probabilities,
    resource_counts,
    synthesize,
)
from chemscope.molecules import (
    build_instance,
    cisd_string_weights,
    determinant_hamiltonian,
    exact_reference,
)
from chemscope.qubits import (
    check_qubit_hamiltonian,
    compose_outcome,
    hartree_fock_string,
    qubit_hamiltonian,
)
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

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = PACKAGE_ROOT
PROTOCOL = "chemscope-pilot-v1"
PROTOCOL_FILES = ["docs/study-protocol.md"]
PACKAGE_FILES = ["pyproject.toml", "requirements-study.txt"]
CHAIN_ATOMS = 6
CAPS = (4, 6, 8)
DRAW_BUDGETS = (512, 2048)
SAMPLED_METHODS = ("circuit_optimized", "circuit_zero", "uniform_valid")
# Key suffix for per-draw validity flags; it cannot collide with a name like uniform_valid.
VALIDITY_SUFFIX = "__validity"
SANITY = {"num_atoms": 4, "spacing_angstrom": 1.0, "caps": (2, 6), "seeds": (101,)}
STAGES = {
    "development": {"spacings": (1.0, 1.5), "seeds": tuple(range(101, 106))},
    "evaluation": {"spacings": (1.2, 1.8, 2.2), "seeds": tuple(range(201, 221))},
}
# Hartree; full-space projection must reproduce the independent reference this closely.
CORRECTNESS_TOLERANCE = 1e-7
HARTREE_FOCK_AGREEMENT = 1e-9
PROBABILITY_TOLERANCE = 1e-12
TRACKED_PACKAGES = [
    "numpy",
    "scipy",
    "qiskit",
    "qiskit-nature",
    "qiskit-addon-sqd",
    "pyscf",
    "jax",
]


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def source_files() -> list[Path]:
    return [
        *sorted((PACKAGE_ROOT / "src" / "chemscope").glob("*.py")),
        *[PACKAGE_ROOT / name for name in PACKAGE_FILES],
        *[REPOSITORY_ROOT / name for name in PROTOCOL_FILES],
    ]


def current_source_hashes() -> dict:
    return {
        str(path.relative_to(REPOSITORY_ROOT)): sha256(path.read_bytes()).hexdigest()
        for path in source_files()
    }


def verify_freeze(freeze_path: Path | None) -> dict:
    """Evaluation runs only from a verified freeze record whose hashes match this source."""
    if freeze_path is None:
        raise PermissionError(
            "Evaluation requires --freeze with a verified freeze record."
        )
    freeze = json.loads(Path(freeze_path).read_text())
    if freeze.get("protocol") != PROTOCOL or freeze.get("status") != "frozen":
        raise PermissionError(
            "The freeze record is not a frozen chemscope-pilot-v1 record."
        )
    if freeze.get("source_sha256") != current_source_hashes():
        raise PermissionError(
            "Current source or protocol files differ from the freeze record."
        )
    return freeze


def snapshot_sources(output_dir: Path) -> dict:
    hashes = {}
    for path in source_files():
        relative = path.relative_to(REPOSITORY_ROOT)
        target = output_dir / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[str(relative)] = sha256(path.read_bytes()).hexdigest()
    return hashes


def save_circuit(circuit, path: Path) -> dict:
    with path.open("wb") as stream:
        qpy.dump(circuit, stream)
    return {"path": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}


def planned_rows(
    instance_id: str, spacing: float, seeds, caps, role: str
) -> list[dict]:
    """Every planned comparison row starts as not_run so failures never leave denominators."""

    def row(method, seed, draws, cap):
        return {
            "role": role,
            "instance_id": instance_id,
            "spacing_angstrom": spacing,
            "method": method,
            "seed": seed,
            "draws": draws,
            "cap": cap,
            "status": "not_run",
            "failure": None,
        }

    rows = [row("cisd_informed", None, None, cap) for cap in caps]
    for seed in seeds:
        for method in SAMPLED_METHODS:
            for draws in DRAW_BUDGETS:
                rows.extend(row(method, seed, draws, cap) for cap in caps)
    return rows


def prepare_instance(num_atoms: int, spacing: float, instance_dir: Path) -> dict:
    """Build integrals, references, circuits, the fit, probabilities, and CISD weights.

    Failures in RHF, the reference, or the Hamiltonian checks raise and fail the whole
    geometry; failures in the fit or CISD disable only the methods that depend on them.
    """
    instance_dir.mkdir(parents=True)
    instance = build_instance(num_atoms, spacing)
    np.savez(
        instance_dir / "integrals.npz",
        one_body=instance.one_body,
        two_body=instance.two_body,
        orbital_energies=instance.orbital_energies,
        orbital_coefficients=instance.orbital_coefficients,
    )
    matrix = determinant_hamiltonian(instance)
    reference = exact_reference(instance, matrix)
    hamiltonian = qubit_hamiltonian(instance)
    qubit_discrepancy = check_qubit_hamiltonian(instance, hamiltonian, matrix)
    # The exact objective operator, so a refit can be replayed bit for bit.
    np.savez(
        instance_dir / "hamiltonian.npz",
        labels=np.array(hamiltonian.paulis.to_labels()),
        coefficients=hamiltonian.coeffs,
    )

    reference_ansatz = build_reference_ansatz(instance)
    synthesized = synthesize(reference_ansatz)
    hartree_fock_outcome = compose_outcome(
        hartree_fock_string(instance.num_electrons[0]),
        hartree_fock_string(instance.num_electrons[1]),
        instance.num_orbitals,
    )
    zero_parameters = np.zeros(synthesized.num_parameters)
    zero_probabilities = outcome_probabilities(
        circuit_state(synthesized, zero_parameters)
    )
    zero_energy = circuit_energy(
        synthesized, hamiltonian, instance.nuclear_repulsion, zero_parameters
    )
    if abs(zero_probabilities[hartree_fock_outcome] - 1.0) > PROBABILITY_TOLERANCE:
        raise RuntimeError("Zero parameters do not prepare the Hartree–Fock bitstring.")
    if abs(zero_energy - instance.hf_energy) > HARTREE_FOCK_AGREEMENT:
        raise RuntimeError("The Hartree–Fock circuit energy differs from RHF.")

    record = {
        "instance": instance.record(),
        "reference": reference,
        "qubit_map": [
            {
                "qubit": qubit,
                "spin": "alpha" if qubit < instance.num_orbitals else "beta",
                "orbital": qubit % instance.num_orbitals,
            }
            for qubit in range(2 * instance.num_orbitals)
        ],
        "bit_convention": "outcome integer bit q is qubit q; displayed strings read q[2n-1]...q0",
        "checks": {
            "qubit_sector_discrepancy": qubit_discrepancy,
            "hartree_fock_outcome": format(
                hartree_fock_outcome, f"0{2 * instance.num_orbitals}b"
            ),
            "hartree_fock_circuit_energy": zero_energy,
            "hartree_fock_energy_agreement": abs(zero_energy - instance.hf_energy),
        },
        "circuit": {
            "excitations": [
                list(map(list, excitation))
                for excitation in excitation_list(
                    instance.num_orbitals, instance.num_electrons
                )
            ],
            "reference_qpy": save_circuit(
                reference_ansatz, instance_dir / "ansatz_reference.qpy"
            ),
            "synthesized_qpy": save_circuit(
                synthesized, instance_dir / "ansatz_synthesized.qpy"
            ),
            "resources": resource_counts(synthesized),
        },
    }

    probabilities = {"circuit_zero": zero_probabilities}
    np.savez(instance_dir / "probabilities.npz", **probabilities)

    def save_fit(fit, traces):
        np.savez(
            instance_dir / "fit_trace.npz",
            **{
                f"{start}_{name}": values
                for start, trace in traces.items()
                for name, values in trace.items()
            },
        )
        record["fit"] = fit
        write_json(instance_dir / "instance.json", record)

    fit, traces = fit_parameters(
        synthesized, hamiltonian, instance.nuclear_repulsion, checkpoint=save_fit
    )
    save_fit(fit, traces)
    if fit["status"] == "completed":
        started = perf_counter()
        probabilities["circuit_optimized"] = outcome_probabilities(
            circuit_state(synthesized, np.array(fit["parameters"]))
        )
        record["fit"]["probability_seconds"] = perf_counter() - started
    np.savez(instance_dir / "probabilities.npz", **probabilities)

    try:
        cisd = cisd_string_weights(instance)
        record["cisd"] = cisd | {"status": "completed"}
    except Exception as error:
        cisd = None
        record["cisd"] = {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
        }
    write_json(instance_dir / "instance.json", record)
    return {
        "instance": instance,
        "matrix": matrix,
        "reference_energy": reference["energy"],
        "probabilities": probabilities,
        "fit_failure": None if fit["status"] == "completed" else fit.get("failure"),
        "cisd": cisd,
        "record": record,
    }


def fill_row(row: dict, context: dict, spin_strings: list[int], extra: dict) -> None:
    instance = context["instance"]
    result = projected_energy(
        instance, spin_strings, context["matrix"], context["reference_energy"]
    )
    row.update(extra)
    row.update(
        status=result["status"],
        failure=result["failure"],
        selected_strings=result["strings"],
        num_strings=result["num_strings"],
        underfilled=result["num_strings"] < row["cap"],
        dimension=result["dimension"],
        energy=result["energy"],
        error=result["error"],
        absolute_error=result["absolute_error"],
        bound_violation=result["bound_violation"],
        dense_energy=result["dense_energy"],
        sqd_dense_agreement=result["sqd_dense_agreement"],
        spin_square=result["spin_square"],
        diagonalization_seconds=result["seconds"],
    )


def run_instance_rows(
    context: dict, rows: list[dict], seeds, instance_dir: Path
) -> None:
    """Fill this geometry's planned rows; each failure is recorded on its own rows."""
    instance = context["instance"]
    hartree_fock = hartree_fock_string(instance.num_electrons[0])
    by_key = {
        (row["method"], row["seed"], row["draws"], row["cap"]): row for row in rows
    }

    for row in (row for row in rows if row["method"] == "cisd_informed"):
        if context["cisd"] is None:
            row.update(status="failed", failure="cisd_failed")
            continue
        try:
            selection = select_spin_strings(
                cisd_scores(context["cisd"]["pooled_weights"]), hartree_fock, row["cap"]
            )
            fill_row(
                row,
                context,
                selection,
                {"cisd_solve_seconds": context["cisd"]["seconds"]},
            )
        except Exception as error:
            row.update(status="failed", failure=f"{type(error).__name__}: {error}")

    draws_dir = instance_dir / "draws"
    draws_dir.mkdir()
    maximum_draws = max(DRAW_BUDGETS)
    for seed in seeds:
        seed_draws = {}
        for method in SAMPLED_METHODS:
            method_rows = [
                by_key[(method, seed, draws, cap)]
                for draws in DRAW_BUDGETS
                for cap in row_caps(rows)
            ]
            if method != "uniform_valid" and method not in context["probabilities"]:
                for row in method_rows:
                    row.update(
                        status="failed",
                        failure=f"preparation_failed:{context['fit_failure']}",
                    )
                continue
            try:
                started = perf_counter()
                generator = method_generator(seed, instance, method)
                if method == "uniform_valid":
                    outcomes = draw_uniform_valid_outcomes(
                        instance, maximum_draws, generator
                    )
                else:
                    outcomes = draw_circuit_outcomes(
                        context["probabilities"][method], maximum_draws, generator
                    )
                sampling_seconds = perf_counter() - started
                seed_draws[method] = outcomes
            except Exception as error:
                for row in method_rows:
                    row.update(
                        status="failed", failure=f"{type(error).__name__}: {error}"
                    )
                continue

            # Every raw draw is kept with its validity flag; invalid draws never enter selection.
            seed_draws[f"{method}{VALIDITY_SUFFIX}"] = valid_mask(outcomes, instance)
            np.savez(draws_dir / f"seed-{seed:03d}.npz", **seed_draws)
            for draws in DRAW_BUDGETS:
                # Smaller budgets are prefixes of the same ordered draw sequence.
                prefix = outcomes[:draws]
                validity = seed_draws[f"{method}{VALIDITY_SUFFIX}"][:draws]
                counting_started = perf_counter()
                counts = pooled_string_counts(prefix, instance)
                counting_seconds = perf_counter() - counting_started
                for cap in row_caps(rows):
                    row = by_key[(method, seed, draws, cap)]
                    try:
                        selection_started = perf_counter()
                        selection = select_spin_strings(counts, hartree_fock, cap)
                        selection_seconds = perf_counter() - selection_started
                        fill_row(
                            row,
                            context,
                            selection,
                            {
                                "valid_draws": int(validity.sum()),
                                "invalid_draws": int((~validity).sum()),
                                "distinct_valid_strings": len(counts),
                                "sampling_seconds_all_draws": sampling_seconds,
                                "counting_seconds": counting_seconds,
                                "selection_seconds": selection_seconds,
                            },
                        )
                    except Exception as error:
                        row.update(
                            status="failed", failure=f"{type(error).__name__}: {error}"
                        )


def row_caps(rows: list[dict]) -> list[int]:
    return sorted({row["cap"] for row in rows})


def summarize(rows: list[dict], stage: str, primary_instances: list[str]) -> dict:
    """Mean absolute errors by setting, primary comparisons, and the gate when applicable."""
    groups = {}
    for row in rows:
        key = (row["instance_id"], row["method"], row["draws"], row["cap"])
        groups.setdefault(key, []).append(row)
    settings = []
    for (instance_id, method, draws, cap), members in sorted(
        groups.items(), key=lambda item: tuple(str(value) for value in item[0])
    ):
        completed = [member for member in members if member["status"] == "completed"]
        settings.append(
            {
                "instance_id": instance_id,
                "method": method,
                "draws": draws,
                "cap": cap,
                "planned": len(members),
                "completed": len(completed),
                "mean_absolute_error": (
                    float(np.mean([member["absolute_error"] for member in completed]))
                    if completed
                    else None
                ),
                "mean_dimension": (
                    float(np.mean([member["dimension"] for member in completed]))
                    if completed
                    else None
                ),
                "underfilled": sum(
                    bool(member.get("underfilled")) for member in completed
                ),
                "bound_violations": sum(
                    bool(member.get("bound_violation")) for member in completed
                ),
            }
        )

    comparisons, all_primary_complete = {}, bool(primary_instances)
    for instance_id in primary_instances:
        comparisons[instance_id] = {}
        for draws in DRAW_BUDGETS:
            for cap in sorted(
                {row["cap"] for row in rows if row["instance_id"] == instance_id}
            ):
                comparison = compare_setting(rows, instance_id, draws, cap)
                comparisons[instance_id][f"S{draws}_k{cap}"] = comparison
                if (draws, cap) == (
                    analysis.PRIMARY_DRAWS,
                    analysis.PRIMARY_CAP,
                ) and not comparison["complete"]:
                    all_primary_complete = False

    primary = {
        instance_id: comparisons[instance_id][
            f"S{analysis.PRIMARY_DRAWS}_k{analysis.PRIMARY_CAP}"
        ]["circuit_vs_uniform"]
        for instance_id in primary_instances
        if comparisons[instance_id][
            f"S{analysis.PRIMARY_DRAWS}_k{analysis.PRIMARY_CAP}"
        ]["complete"]
    }
    # Brief: any failed planned sampling run or RHF/CISD/reference calculation disables the gate.
    every_planned_row_completed = all(
        row["status"] == "completed" and not row.get("bound_violation", False)
        for row in rows
        if row["instance_id"] in primary_instances
    )
    gate = analysis.continue_gate(
        primary,
        stage == "evaluation" and all_primary_complete and every_planned_row_completed,
    )
    statuses = {}
    for row in rows:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    return {
        "stage": stage,
        "row_statuses": statuses,
        "primary_setting": {
            "draws": analysis.PRIMARY_DRAWS,
            "cap": analysis.PRIMARY_CAP,
        },
        "settings": settings,
        "comparisons": comparisons,
        "gate": gate,
        "interpretation": (
            "Development statistics are descriptive; the continue gate applies only to a complete "
            "evaluation stage."
            if stage != "evaluation"
            else "Evaluation statistics; see gate."
        ),
    }


def compare_setting(rows: list[dict], instance_id: str, draws: int, cap: int) -> dict:
    def errors(method):
        return {
            row["seed"]: row["absolute_error"]
            for row in rows
            if row["instance_id"] == instance_id
            and row["method"] == method
            and row["draws"] == draws
            and row["cap"] == cap
            and row["status"] == "completed"
        }

    planned_seeds = sorted(
        {
            row["seed"]
            for row in rows
            if row["instance_id"] == instance_id
            and row["method"] == "circuit_optimized"
        }
    )
    circuit, uniform, zero = (
        errors("circuit_optimized"),
        errors("uniform_valid"),
        errors("circuit_zero"),
    )
    cisd = [
        row
        for row in rows
        if row["instance_id"] == instance_id
        and row["method"] == "cisd_informed"
        and row["cap"] == cap
    ]
    complete = bool(planned_seeds) and all(
        seed in circuit and seed in uniform for seed in planned_seeds
    )
    comparison = {"complete": complete, "planned_rows": len(planned_seeds)}
    if complete:
        circuit_errors = [circuit[seed] for seed in planned_seeds]
        percentiles = (
            analysis.ADJUSTED_PERCENTILES
            if (draws, cap) == (analysis.PRIMARY_DRAWS, analysis.PRIMARY_CAP)
            else analysis.DESCRIPTIVE_PERCENTILES
        )
        comparison["circuit_vs_uniform"] = analysis.paired_improvement(
            circuit_errors, [uniform[seed] for seed in planned_seeds], percentiles
        )
        if cisd and cisd[0]["status"] == "completed":
            comparison["circuit_vs_cisd"] = analysis.fixed_baseline_improvement(
                circuit_errors, cisd[0]["absolute_error"]
            )
        if all(seed in zero for seed in planned_seeds):
            comparison["zero_parameter_ablation_mean_absolute_error"] = float(
                np.mean([zero[seed] for seed in planned_seeds])
            )
    return comparison


def resource_ledger(output_dir: Path, rows: list[dict]) -> dict:
    """One-time and repeated classical costs per geometry; scoring costs stay separate."""
    ledger = {}
    for record_path in sorted((output_dir / "instances").glob("*/instance.json")):
        record = json.loads(record_path.read_text())
        instance_id = record_path.parent.name
        completed = [
            row
            for row in rows
            if row["instance_id"] == instance_id and row["status"] == "completed"
        ]
        per_method, sampling_seen, counting_seen = {}, set(), set()
        for row in completed:
            entry = per_method.setdefault(
                row["method"],
                {
                    "diagonalizations": 0,
                    "sqd_seconds": 0.0,
                    "dense_check_seconds": 0.0,
                    "counting_and_selection_seconds": 0.0,
                    "sampling_seconds": 0.0,
                    "max_dimension": 0,
                },
            )
            entry["diagonalizations"] += 1
            entry["sqd_seconds"] += row["diagonalization_seconds"]["sqd"]
            entry["dense_check_seconds"] += row["diagonalization_seconds"][
                "dense_check"
            ]
            entry["counting_and_selection_seconds"] += row.get("selection_seconds", 0.0)
            counting_key = (row["method"], row["seed"], row["draws"])
            if counting_key not in counting_seen:
                counting_seen.add(counting_key)
                entry["counting_and_selection_seconds"] += row.get(
                    "counting_seconds", 0.0
                )
            entry["max_dimension"] = max(entry["max_dimension"], row["dimension"])
            # Draws are generated once per method and seed, then reused by every budget and cap.
            if (
                "sampling_seconds_all_draws" in row
                and (row["method"], row["seed"]) not in sampling_seen
            ):
                sampling_seen.add((row["method"], row["seed"]))
                entry["sampling_seconds"] += row["sampling_seconds_all_draws"]
        ledger[instance_id] = {
            "one_time_seconds": {
                "rhf_and_integrals": record["instance"]["seconds"]["rhf_and_integrals"],
                "circuit_fit": record["fit"]["seconds"],
                "circuit_probabilities": record["fit"].get("probability_seconds"),
                "cisd_solve": record.get("cisd", {}).get("seconds"),
            },
            "fit_objective_calls": sum(
                start["calls"] for start in record["fit"]["starts"]
            ),
            "scoring_only_seconds": {
                "reference": record["reference"]["seconds"]["total"]
            },
            "circuit_resources": record["circuit"]["resources"],
            "per_method": per_method,
            "not_applicable": "queue and network time: local execution only",
            "scope": "Component timings cover recorded work; total elapsed time in the manifest includes unitemized setup and I/O.",
        }
    return ledger


def run_correctness_gate(output_dir: Path, gate_rows: list[dict]) -> dict:
    """H₄ checks: references, Hamiltonians, full-space projection, and a sampled smoke grid."""
    instance_dir = output_dir / "instances" / "h4-r1000"
    context = prepare_instance(
        SANITY["num_atoms"], SANITY["spacing_angstrom"], instance_dir
    )
    instance = context["instance"]
    full_space = projected_energy(
        instance,
        list(instance.spin_strings),
        context["matrix"],
        context["reference_energy"],
    )
    run_instance_rows(context, gate_rows, SANITY["seeds"], instance_dir)

    total_strings = len(instance.spin_strings)
    full_rows = [row for row in gate_rows if row.get("num_strings") == total_strings]
    checks = {
        "full_space_energy_error": full_space["error"],
        "full_space_within_tolerance": full_space["status"] == "completed"
        and abs(full_space["error"]) <= CORRECTNESS_TOLERANCE,
        "reference_solver_agreement": context["record"]["reference"]["agreement"],
        "qubit_sector_discrepancy": context["record"]["checks"][
            "qubit_sector_discrepancy"
        ],
        "all_rows_completed": all(row["status"] == "completed" for row in gate_rows),
        "no_bound_violations": not any(row.get("bound_violation") for row in gate_rows),
        "full_rows_checked": len(full_rows),
        "full_rows_within_tolerance": all(
            abs(row["error"]) <= CORRECTNESS_TOLERANCE for row in full_rows
        ),
        "fit_completed": context["fit_failure"] is None,
    }
    passed = all(
        checks[name]
        for name in [
            "full_space_within_tolerance",
            "all_rows_completed",
            "no_bound_violations",
            "full_rows_within_tolerance",
            "fit_completed",
        ]
    )
    gate = {
        "passed": bool(passed),
        "tolerance_hartree": CORRECTNESS_TOLERANCE,
        "checks": checks,
    }
    write_json(output_dir / "correctness_gate.json", gate)
    return gate


def fixed_hash_seed() -> str | None:
    """Return PYTHONHASHSEED when it fixes string hashing, otherwise None.

    Qiskit Nature's Jordan–Wigner accumulation order follows Python string hashing, so a
    random seed changes Hamiltonian coefficients in the last bit, and the non-converged
    COBYLA fit amplifies that into different circuit parameters.
    """
    value = os.environ.get("PYTHONHASHSEED")
    return value if value is not None and value.isdigit() else None


def run_pilot(stage: str, output_dir: Path, freeze_path: Path | None = None) -> dict:
    if stage not in STAGES:
        raise ValueError("stage must be development or evaluation.")
    freeze = verify_freeze(freeze_path) if stage == "evaluation" else None
    if stage != "evaluation" and freeze_path is not None:
        raise ValueError("Only the evaluation stage uses a freeze record.")
    if stage == "evaluation" and fixed_hash_seed() is None:
        raise PermissionError("Evaluation requires a fixed integer PYTHONHASHSEED.")
    output_dir.mkdir(parents=True, exist_ok=False)

    started = perf_counter()
    configuration = STAGES[stage]
    manifest = {
        "protocol": PROTOCOL,
        "protocol_status": "draft" if freeze is None else "frozen",
        "stage": stage,
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": "sampled_ideal_local_statevector",
        "noise_model": None,
        "remote_execution": False,
        "python": platform.python_version(),
        "python_hash_seed": fixed_hash_seed() or "random",
        "platform": platform.platform(),
        "packages": {name: metadata.version(name) for name in TRACKED_PACKAGES},
        "settings": {
            "chain_atoms": CHAIN_ATOMS,
            "spacings_angstrom": list(configuration["spacings"]),
            "seeds": list(configuration["seeds"]),
            "caps": list(CAPS),
            "draw_budgets": list(DRAW_BUDGETS),
            "sampled_methods": list(SAMPLED_METHODS),
            "sanity": {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in SANITY.items()
            },
        },
        "freeze": freeze,
    }
    write_json(output_dir / "manifest.json", manifest)
    gate_rows = planned_rows(
        "h4-r1000",
        SANITY["spacing_angstrom"],
        SANITY["seeds"],
        SANITY["caps"],
        "correctness_gate",
    )
    rows, primary_instances, complete = list(gate_rows), [], False
    for spacing in configuration["spacings"]:
        instance_id = f"h{CHAIN_ATOMS}-r{round(1000 * spacing):04d}"
        primary_instances.append(instance_id)
        rows.extend(
            planned_rows(instance_id, spacing, configuration["seeds"], CAPS, stage)
        )
    # Persist the full denominator before preparation or the correctness gate can fail.
    write_json(output_dir / "planned_rows.json", rows)
    try:
        manifest["source_sha256"] = snapshot_sources(output_dir)
        write_json(output_dir / "manifest.json", manifest)
        gate = run_correctness_gate(output_dir, gate_rows)
        manifest["correctness_gate_passed"] = gate["passed"]
        if not gate["passed"]:
            raise RuntimeError("The H4 correctness gate failed; the stage stops here.")

        for spacing in configuration["spacings"]:
            instance_id = f"h{CHAIN_ATOMS}-r{round(1000 * spacing):04d}"
            instance_rows = [
                row
                for row in rows
                if row["instance_id"] == instance_id and row["role"] == stage
            ]
            instance_dir = output_dir / "instances" / instance_id
            try:
                context = prepare_instance(CHAIN_ATOMS, spacing, instance_dir)
            except Exception as error:
                for row in instance_rows:
                    row.update(
                        status="failed",
                        failure=f"instance_failed:{type(error).__name__}: {error}",
                    )
                continue
            run_instance_rows(
                context, instance_rows, configuration["seeds"], instance_dir
            )
            print(f"Completed {instance_id}", flush=True)
        complete = True
        manifest["status"] = (
            "completed"
            if all(row["status"] == "completed" for row in rows)
            else "completed_with_failures"
        )
    except (Exception, KeyboardInterrupt) as error:
        complete = False
        manifest["status"] = (
            "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        )
        manifest["error"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        write_json(output_dir / "rows.json", rows)
        summary = summarize(rows, stage, primary_instances if complete else [])
        write_json(output_dir / "summary.json", summary)
        try:
            write_json(output_dir / "ledger.json", resource_ledger(output_dir, rows))
        except Exception as error:
            manifest["ledger_error"] = f"{type(error).__name__}: {error}"
        manifest.update(
            complete=complete,
            finished_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=perf_counter() - started,
            planned_rows=len(rows),
            completed_rows=sum(row["status"] == "completed" for row in rows),
            # ru_maxrss is bytes on macOS and kilobytes on Linux.
            peak_resident_memory={
                "value": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "unit": "bytes" if platform.system() == "Darwin" else "kilobytes",
            },
        )
        write_json(output_dir / "manifest.json", manifest)
    if not complete:
        raise RuntimeError(f"Pilot incomplete; retained artifacts at {output_dir}.")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run the ChemScope configuration-source pilot."
    )
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--freeze", type=Path)
    arguments = parser.parse_args()
    # Recorded command-line runs must be reproducible; library calls in tests may vary.
    if fixed_hash_seed() is None:
        parser.error("set a fixed integer PYTHONHASHSEED, for example PYTHONHASHSEED=0")
    output_dir = arguments.output or REPOSITORY_ROOT / "results" / PROTOCOL / (
        arguments.stage + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    summary = run_pilot(arguments.stage, output_dir, arguments.freeze)
    print(json.dumps(summary["gate"], indent=2))
    print(f"Artifacts: {output_dir}")


if __name__ == "__main__":
    main()
