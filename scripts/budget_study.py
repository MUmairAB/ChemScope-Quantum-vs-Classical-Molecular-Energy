"""Development-only optimizer budget study: record where the two-start COBYLA fit stops improving.

Uses the variational objective only; no reference (FCI) energy is computed here, so the
budget decision cannot depend on the scoring reference. Evaluation geometries are refused.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from chemscope import circuits
from chemscope.circuits import build_reference_ansatz, fit_parameters, synthesize
from chemscope.molecules import build_instance
from chemscope.pilot import CHAIN_ATOMS, STAGES
from chemscope.qubits import qubit_hamiltonian

STUDY_TIME_LIMIT_SECONDS = (
    3600.0  # the study measures convergence, not the frozen limit
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spacing", type=float, required=True)
    parser.add_argument("--max-calls", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.spacing not in STAGES["development"]["spacings"]:
        raise SystemExit("The budget study accepts development geometries only.")
    hash_seed = os.environ.get("PYTHONHASHSEED")
    if hash_seed is None or not hash_seed.isdigit():
        raise SystemExit("Set a fixed integer PYTHONHASHSEED.")
    if arguments.output.exists():
        raise FileExistsError(f"Existing study output retained: {arguments.output}")

    circuits.MAX_CALLS_PER_START = arguments.max_calls
    circuits.FIT_TIME_LIMIT_SECONDS = STUDY_TIME_LIMIT_SECONDS
    started = perf_counter()
    instance = build_instance(CHAIN_ATOMS, arguments.spacing)
    synthesized = synthesize(build_reference_ansatz(instance))
    fit, traces = fit_parameters(
        synthesized, qubit_hamiltonian(instance), instance.nuclear_repulsion
    )
    record = {
        "role": "development budget study; objective values only",
        "instance_id": instance.instance_id,
        "python_hash_seed": hash_seed,
        "max_calls_per_start": arguments.max_calls,
        "time_limit_seconds": STUDY_TIME_LIMIT_SECONDS,
        "fit_status": fit["status"],
        "chosen_start": fit.get("chosen_start"),
        "starts": [
            {
                "start": start["start"],
                "status": start["status"],
                "optimizer_message": start["optimizer_message"],
                "calls": start["calls"],
                "best_call": start.get("best_call"),
                "best_energy": start["best_energy"],
                "energies": traces[start["start"]]["energies"].tolist(),
            }
            for start in fit["starts"]
        ],
        "seconds": perf_counter() - started,
    }
    arguments.output.write_text(json.dumps(record, indent=1) + "\n")
    print(
        f"{instance.instance_id} hash seed {hash_seed}: {fit['status']} in {record['seconds']:.0f} s"
    )


if __name__ == "__main__":
    main()
