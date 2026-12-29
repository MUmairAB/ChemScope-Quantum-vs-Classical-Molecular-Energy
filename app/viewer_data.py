"""Load, verify and normalize ChemScope's saved revision-1 evaluation archives.

Standard library only. Each pinned input is hashed from the same bytes that are parsed;
a missing or altered file raises ProvenanceError, and nothing falls back to other data.
Displayed values are copied from the saved summaries, rows and instance records.
Row-level arithmetic only cross-checks saved group statistics, takes dimension ranges
and compares saved fit parameters; no calculation, bootstrap, refit or replay runs here.
"""

from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import re

VIEWER_DIR = Path(__file__).resolve().parent
REPO_ROOT = VIEWER_DIR.parent
PINNED_INPUTS_PATH = VIEWER_DIR / "pinned_inputs.json"

PROTOCOL = "chemscope-pilot-v1"
EXECUTION_MODE = "sampled_ideal_local_statevector"
EXECUTION_LABEL = (
    "Saved sampled ideal local simulation: exact statevector probabilities, then NumPy "
    "draws, with no noise model. No quantum hardware run, and no new evaluation."
)
REPLICATES = (0, 1, 2, 3)
ARCHIVE_DIRECTORY = "results/chemscope-pilot-v1/evaluation-r1-hashseed-{replicate}"
FREEZE_FILE = "results/chemscope-pilot-v1/evaluation-freeze-v1.json"
SENSITIVITY_INSTANCE = "h6-r2200"
ROLES = ("correctness_gate", "evaluation")

METHOD_ORDER = ("circuit_optimized", "circuit_zero", "uniform_valid", "cisd_informed")
SAMPLED_METHODS = METHOD_ORDER[:3]
DETERMINISTIC_METHOD = "cisd_informed"
METHODS = {
    "circuit_optimized": {
        "label": "Optimized circuit",
        "kind": "sampled",
        "description": "Draws from the UCC circuit whose parameters were fitted "
        "classically against the archived Hamiltonian.",
    },
    "circuit_zero": {
        "label": "Zero-parameter circuit (ablation)",
        "kind": "sampled",
        "description": "The same circuit with every parameter zero, which prepares "
        "the Hartree–Fock state.",
    },
    "uniform_valid": {
        "label": "Uniform valid samples",
        "kind": "sampled",
        "description": "Uniform draws over alpha and beta strings with the right "
        "particle numbers.",
    },
    "cisd_informed": {
        "label": "CISD-informed selection",
        "kind": "deterministic",
        "description": "Strings ranked by classical CISD weight: one deterministic "
        "row per geometry and cap, with no draws.",
    },
}

ADJUSTED_PERCENTILES = (100 / 120, 100 - 100 / 120)
DESCRIPTIVE_PERCENTILES = (2.5, 97.5)
# Saved means come from NumPy; summation order can change the last few bits.
MEAN_RELATIVE_TOLERANCE = 1e-12
MEAN_ABSOLUTE_TOLERANCE = 1e-15
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
MINUS = "−"

IDENTITY_FIELDS = (
    "role",
    "instance_id",
    "spacing_angstrom",
    "method",
    "seed",
    "draws",
    "cap",
    "status",
    "failure",
)
RESULT_FIELDS = ("energy", "error", "absolute_error")
MEASUREMENT_FIELDS = (
    "dimension",
    "num_strings",
    "selected_strings",
    "underfilled",
    "bound_violation",
    "dense_energy",
    "sqd_dense_agreement",
    "spin_square",
)
SETTING_FIELDS = (
    "instance_id",
    "method",
    "draws",
    "cap",
    "planned",
    "completed",
    "mean_absolute_error",
    "mean_dimension",
    "underfilled",
    "bound_violations",
)


class ViewerDataError(Exception):
    """Saved inputs cannot be shown faithfully; the page reports this instead."""

    kind = "data_error"

    def __init__(self, message: str, problems: list[str] | None = None):
        super().__init__(message)
        self.message = message
        self.problems = problems or [message]


class ProvenanceError(ViewerDataError):
    """A pinned input is missing, unreadable or differs from its saved SHA-256."""

    kind = "provenance_error"


def is_integer(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def require(condition: bool, source: str, message: str) -> None:
    if not condition:
        raise ViewerDataError(f"{source}: {message}")


def require_fields(record, fields, source: str) -> None:
    require(isinstance(record, dict), source, "expected a JSON object")
    missing = [field for field in fields if field not in record]
    require(not missing, source, f"missing field(s) {', '.join(missing)}")


def means_agree(saved, expected) -> bool:
    if saved is None or expected is None:
        return saved is None and expected is None
    return is_finite_number(saved) and math.isclose(
        saved,
        expected,
        rel_tol=MEAN_RELATIVE_TOLERANCE,
        abs_tol=MEAN_ABSOLUTE_TOLERANCE,
    )


def instance_id_for(num_atoms: int, spacing_angstrom: float) -> str:
    return f"h{num_atoms}-r{round(1000 * spacing_angstrom):04d}"


def setting_key(draws: int, cap: int) -> str:
    """The summary's own comparison key, for example S2048_k6."""
    return f"S{draws}_k{cap}"


# Display formatting lives here so tests can check the exact text the page shows.


def format_hartree(value, decimals: int = 4) -> str:
    if value is None:
        return "null"
    text = f"{abs(value):.{decimals}f}"
    negative = value < 0 and float(text) != 0
    return f"{MINUS}{text}" if negative else text


def format_signed_hartree(value, decimals: int = 4) -> str:
    text = format_hartree(value, decimals)
    return text if text.startswith(MINUS) or float(text) == 0 else f"+{text}"


def format_interval(interval, decimals: int = 4) -> str:
    low, high = interval
    return f"[{format_hartree(low, decimals)}, {format_hartree(high, decimals)}]"


def format_precise(value, significant: int = 6) -> str:
    """Compact scientific text for small recorded quantities such as disagreements."""
    if value is None:
        return "null"
    text = f"{abs(value):.{significant}g}"
    return f"{MINUS}{text}" if value < 0 else text


def format_energy(value) -> str:
    return "null" if value is None else format_hartree(value, 9)


def format_seconds(value) -> str:
    if value >= 1:
        return f"{value:,.1f} s"
    if value >= 0.001:
        return f"{value:.3f} s"
    return f"{value:.1e} s"


def format_count(value: int) -> str:
    return f"{value:,}"


def format_spacing(spacing_angstrom: float) -> str:
    return f"r = {spacing_angstrom:g} Å"


def format_replicate_list(replicates: list[int]) -> str:
    noun = "Replicate" if len(replicates) == 1 else "Replicates"
    return f"{noun} {', '.join(str(replicate) for replicate in replicates)}"


def describe_percentiles(percentiles) -> str:
    low, high = percentiles
    if math.isclose(low, ADJUSTED_PERCENTILES[0]) and math.isclose(
        high, ADJUSTED_PERCENTILES[1]
    ):
        return "multiplicity-adjusted percentiles 0.83–99.17 (frozen primary rule)"
    if (low, high) == DESCRIPTIVE_PERCENTILES:
        return "descriptive 95% interval (percentiles 2.5–97.5)"
    return f"percentiles {low:g}–{high:g}"


def describe_gate(gate: dict) -> dict:
    """Map a saved gate record to display text; `continue` counts only if evaluated."""
    evaluated = gate.get("evaluated")
    if evaluated is False:
        # The frozen code stores continue=False for a gate it never evaluated.
        return {
            "status": "not_applied",
            "label": "Not applied",
            "outcome": None,
            "reasons": list(gate.get("reasons", [])),
        }
    if evaluated is True:
        outcome = "continue" if gate.get("continue") is True else "pivot"
        return {
            "status": "applied",
            "label": f"Applied: {outcome}",
            "outcome": outcome,
            "reasons": list(gate.get("reasons", [])),
        }
    raise ViewerDataError("summary gate: evaluated must be true or false")


def read_pinned_manifest(pinned_path: Path) -> dict:
    try:
        pinned = json.loads(pinned_path.read_text())
    except (OSError, ValueError) as error:
        raise ProvenanceError(
            f"Pinned input manifest {pinned_path.name} is unreadable: {error}"
        ) from error
    inputs = pinned.get("inputs") if isinstance(pinned, dict) else None
    if not isinstance(inputs, dict) or not inputs:
        raise ProvenanceError(f"{pinned_path.name}: no pinned inputs listed")
    report = pinned.get("cited_report")
    entries = list(inputs.items())
    if isinstance(report, dict):
        entries.append((report.get("path"), report.get("sha256")))
    else:
        raise ProvenanceError(f"{pinned_path.name}: cited_report is missing")
    for relative_path, digest in entries:
        if not isinstance(relative_path, str) or not SHA256_PATTERN.fullmatch(
            str(digest)
        ):
            raise ProvenanceError(
                f"{pinned_path.name}: malformed entry {relative_path!r}"
            )
    return pinned


def resolve_input_path(repo_root: Path, relative_path: str) -> Path:
    parts = PurePosixPath(relative_path)
    if parts.is_absolute() or not parts.parts or ".." in parts.parts:
        raise ProvenanceError(
            f"Pinned path must stay inside the repository: {relative_path}"
        )
    return repo_root.joinpath(*parts.parts)


def read_verified_inputs(repo_root: Path, pinned_inputs: dict) -> dict[str, bytes]:
    """Hash every pinned file and return its bytes; report every problem together."""
    contents, problems = {}, []
    for relative_path, expected_digest in pinned_inputs.items():
        path = resolve_input_path(repo_root, relative_path)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            problems.append(f"{relative_path}: missing")
            continue
        except OSError as error:
            problems.append(f"{relative_path}: unreadable ({error.strerror or error})")
            continue
        actual_digest = sha256(data).hexdigest()
        if actual_digest != expected_digest:
            problems.append(
                f"{relative_path}: SHA-256 {actual_digest} differs from the pinned "
                f"{expected_digest}"
            )
            continue
        contents[relative_path] = data
    if problems:
        raise ProvenanceError(
            "Pinned inputs failed verification, so no results are shown.", problems
        )
    return contents


def check_cited_report(repo_root: Path, cited_report: dict) -> dict:
    """The explanation text cites this report; a later edit is flagged."""
    path = resolve_input_path(repo_root, cited_report["path"])
    try:
        current_digest = sha256(path.read_bytes()).hexdigest()
    except OSError:
        current_digest = None
    if current_digest is None:
        status = "missing"
    elif current_digest == cited_report["sha256"]:
        status = "matches"
    else:
        status = "differs"
    return {
        "path": cited_report["path"],
        "pinned_sha256": cited_report["sha256"],
        "current_sha256": current_digest,
        "status": status,
    }


def _reject_constant(name: str):
    raise ValueError(f"non-finite number {name}")


def parse_json(relative_path: str, data: bytes):
    try:
        return json.loads(data, parse_constant=_reject_constant)
    except ValueError as error:
        raise ViewerDataError(f"{relative_path}: malformed JSON ({error})") from error


def validate_freeze(freeze, source: str) -> None:
    require_fields(
        freeze,
        (
            "protocol",
            "revision",
            "status",
            "frozen_utc",
            "primary_python_hash_seed",
            "robustness_python_hash_seeds",
            "source_sha256",
        ),
        source,
    )
    require(freeze["protocol"] == PROTOCOL, source, "unexpected protocol")
    require(freeze["status"] == "frozen", source, "protocol is not frozen")
    seeds = [
        freeze["primary_python_hash_seed"],
        *freeze["robustness_python_hash_seeds"],
    ]
    require(
        sorted(seeds) == list(REPLICATES), source, "unexpected hash-seed replicates"
    )


def validate_manifest(manifest, replicate: int, freeze: dict, source: str) -> None:
    require_fields(
        manifest,
        (
            "protocol",
            "stage",
            "status",
            "execution_mode",
            "noise_model",
            "remote_execution",
            "python_hash_seed",
            "settings",
            "freeze",
            "source_sha256",
            "correctness_gate_passed",
            "complete",
            "planned_rows",
            "completed_rows",
            "elapsed_seconds",
            "started_utc",
            "finished_utc",
        ),
        source,
    )
    require(manifest["protocol"] == PROTOCOL, source, "unexpected protocol")
    require(manifest["stage"] == "evaluation", source, "not an evaluation run")
    require(
        manifest["execution_mode"] == EXECUTION_MODE
        and manifest["noise_model"] is None
        and manifest["remote_execution"] is False,
        source,
        "execution is not the saved sampled ideal local simulation this viewer labels",
    )
    require(
        str(manifest["python_hash_seed"]) == str(replicate),
        source,
        f"PYTHONHASHSEED is not {replicate}",
    )
    require(
        manifest["freeze"] == freeze,
        source,
        "embedded freeze record differs from evaluation-freeze-v1.json",
    )
    require(
        manifest["source_sha256"] == freeze["source_sha256"],
        source,
        "source hashes differ from the freeze record",
    )
    for field in ("correctness_gate_passed", "complete", "remote_execution"):
        require(type(manifest[field]) is bool, source, f"{field} must be true/false")
    for field in ("planned_rows", "completed_rows"):
        require(is_integer(manifest[field]), source, f"{field} must be an integer")
    require(
        is_finite_number(manifest["elapsed_seconds"]),
        source,
        "elapsed_seconds must be a number",
    )

    settings = manifest["settings"]
    require_fields(
        settings,
        (
            "chain_atoms",
            "spacings_angstrom",
            "seeds",
            "caps",
            "draw_budgets",
            "sampled_methods",
            "sanity",
        ),
        f"{source} settings",
    )
    require(
        sorted(settings["sampled_methods"]) == sorted(SAMPLED_METHODS),
        source,
        "unexpected sampled methods",
    )
    require_fields(
        settings["sanity"],
        ("num_atoms", "spacing_angstrom", "caps", "seeds"),
        f"{source} settings.sanity",
    )
    sanity = settings["sanity"]
    integer_lists = [
        (f"settings.{field}", settings[field])
        for field in ("seeds", "caps", "draw_budgets")
    ] + [(f"settings.sanity.{field}", sanity[field]) for field in ("seeds", "caps")]
    for label, values in integer_lists:
        require(
            isinstance(values, list) and values and all(map(is_integer, values)),
            source,
            f"{label} must list integers",
        )
    require(
        is_integer(settings["chain_atoms"])
        and is_integer(sanity["num_atoms"])
        and is_finite_number(sanity["spacing_angstrom"]),
        source,
        "atom counts and the sanity spacing must be numbers",
    )
    require(
        isinstance(settings["spacings_angstrom"], list)
        and all(map(is_finite_number, settings["spacings_angstrom"])),
        source,
        "settings.spacings_angstrom must list numbers",
    )


def normalize_row(row, source: str) -> dict:
    """Validate one saved row and keep its recorded values, including nulls."""
    require_fields(row, IDENTITY_FIELDS + RESULT_FIELDS, source)
    require(row["role"] in ROLES, source, f"unknown role {row['role']!r}")
    require(row["method"] in METHODS, source, f"unknown method {row['method']!r}")
    require(isinstance(row["instance_id"], str), source, "instance_id must be text")
    require(
        is_finite_number(row["spacing_angstrom"]),
        source,
        "spacing_angstrom must be a number",
    )
    require(is_integer(row["cap"]) and row["cap"] > 0, source, "cap must be an integer")
    if row["method"] == DETERMINISTIC_METHOD:
        # CISD selection runs once per geometry and cap; it consumes no draws.
        require(
            row["seed"] is None and row["draws"] is None,
            source,
            "CISD rows must keep null seed and draws",
        )
    else:
        require(
            is_integer(row["seed"]) and is_integer(row["draws"]) and row["draws"] > 0,
            source,
            "sampled rows need an integer seed and draw count",
        )

    if row["status"] == "completed":
        require(row["failure"] is None, source, "completed row has a failure reason")
        require(
            all(is_finite_number(row[field]) for field in RESULT_FIELDS),
            source,
            "completed row needs finite energy, error and absolute_error",
        )
        require(
            row["absolute_error"] == abs(row["error"]),
            source,
            "absolute_error differs from |error|",
        )
        require_fields(row, MEASUREMENT_FIELDS, source)
        strings = row["selected_strings"]
        require(
            is_integer(row["num_strings"])
            and isinstance(strings, list)
            and all(map(is_integer, strings))
            and len(strings) == row["num_strings"] <= row["cap"],
            source,
            "selected strings disagree with num_strings or exceed the cap",
        )
        # Protocol: one shared list for both spins, so dimension = len(list)².
        require(
            row["dimension"] == row["num_strings"] ** 2,
            source,
            "dimension is not num_strings squared",
        )
        require(
            row["underfilled"] is (row["num_strings"] < row["cap"]),
            source,
            "underfilled flag disagrees with the string count",
        )
        require(
            type(row["bound_violation"]) is bool,
            source,
            "bound_violation must be true/false",
        )
    elif row["status"] == "failed":
        require(
            isinstance(row["failure"], str) and row["failure"] != "",
            source,
            "failed row needs a failure reason",
        )
        # A failed row's result was never recorded; keep null instead of a value.
        require(
            all(row[field] is None for field in RESULT_FIELDS),
            source,
            "failed row must keep null energy, error and absolute_error",
        )
    else:
        raise ViewerDataError(f"{source}: unknown status {row['status']!r}")

    for field in ("dense_energy", "sqd_dense_agreement", "spin_square"):
        value = row.get(field)
        require(
            value is None or is_finite_number(value),
            source,
            f"{field} must be a number or null",
        )
    return {
        field: row.get(field)
        for field in IDENTITY_FIELDS + RESULT_FIELDS + MEASUREMENT_FIELDS
    }


def row_key(row: dict) -> tuple:
    return tuple(
        row[field]
        for field in ("role", "instance_id", "method", "seed", "draws", "cap")
    )


def planned_row_keys(settings: dict) -> set[tuple]:
    """Every row the frozen grid in a manifest plans, H₄ correctness rows included."""
    sanity = settings["sanity"]
    plans = (
        (
            "correctness_gate",
            sanity["num_atoms"],
            [sanity["spacing_angstrom"]],
            sanity["seeds"],
            sanity["caps"],
        ),
        (
            "evaluation",
            settings["chain_atoms"],
            settings["spacings_angstrom"],
            settings["seeds"],
            settings["caps"],
        ),
    )
    keys = set()
    for role, num_atoms, spacings, seeds, caps in plans:
        for spacing in spacings:
            identity = instance_id_for(num_atoms, spacing)
            for cap in caps:
                keys.add((role, identity, DETERMINISTIC_METHOD, None, None, cap))
                for method in settings["sampled_methods"]:
                    for seed in seeds:
                        for draws in settings["draw_budgets"]:
                            keys.add((role, identity, method, seed, draws, cap))
    return keys


def validate_rows(raw_rows, manifest: dict, source: str) -> list[dict]:
    require(isinstance(raw_rows, list), source, "expected a list of rows")
    rows = [
        normalize_row(row, f"{source} row {index}")
        for index, row in enumerate(raw_rows)
    ]
    keys = [row_key(row) for row in rows]
    require(len(set(keys)) == len(keys), source, "duplicated rows")
    require(
        set(keys) == planned_row_keys(manifest["settings"]),
        source,
        "rows do not match the planned grid in manifest.json",
    )
    for row in rows:
        num_atoms = int(row["instance_id"][1:].split("-")[0])
        require(
            instance_id_for(num_atoms, row["spacing_angstrom"]) == row["instance_id"],
            source,
            f"spacing disagrees with {row['instance_id']}",
        )
    completed = sum(row["status"] == "completed" for row in rows)
    require(
        len(rows) == manifest["planned_rows"]
        and completed == manifest["completed_rows"],
        source,
        "row counts disagree with manifest planned_rows/completed_rows",
    )
    return rows


def group_rows(rows: list[dict]) -> dict[tuple, list[dict]]:
    """Group exactly as the frozen summary does: geometry, method, draws and cap."""
    groups = {}
    for row in rows:
        key = (row["instance_id"], row["method"], row["draws"], row["cap"])
        groups.setdefault(key, []).append(row)
    return groups


def check_saved_group(saved: dict, members: list[dict], source: str) -> None:
    """Saved group statistics must match the rows: completed rows only, as frozen."""
    completed = [member for member in members if member["status"] == "completed"]
    require(
        saved["planned"] == len(members) and saved["completed"] == len(completed),
        source,
        "planned/completed counts disagree with rows",
    )
    expected_error = expected_dimension = None
    if completed:
        expected_error = math.fsum(m["absolute_error"] for m in completed) / len(
            completed
        )
        expected_dimension = math.fsum(m["dimension"] for m in completed) / len(
            completed
        )
    require(
        means_agree(saved["mean_absolute_error"], expected_error),
        source,
        "mean_absolute_error disagrees with rows",
    )
    require(
        means_agree(saved["mean_dimension"], expected_dimension),
        source,
        "mean_dimension disagrees with rows",
    )
    require(
        saved["underfilled"] == sum(m["underfilled"] for m in completed)
        and saved["bound_violations"] == sum(m["bound_violation"] for m in completed),
        source,
        "underfilled/bound_violations disagree with rows",
    )


def check_difference(record, fields, source: str) -> None:
    require_fields(record, fields, source)
    interval = record["interval"]
    percentiles = record["percentiles"]
    require(
        isinstance(interval, list)
        and len(interval) == 2
        and all(map(is_finite_number, interval))
        and interval[0] <= interval[1],
        source,
        "interval must be two ordered numbers",
    )
    require(
        isinstance(percentiles, list)
        and len(percentiles) == 2
        and all(map(is_finite_number, percentiles)),
        source,
        "percentiles must be two numbers",
    )


def check_saved_comparison(
    comparison, saved_settings: dict, groups: dict, key: tuple, source: str
) -> None:
    """The saved complete flag and means must agree with rows and settings."""
    instance_id, draws, cap = key
    require_fields(comparison, ("complete", "planned_rows"), source)
    planned_seeds = sorted(
        {
            row["seed"]
            for (identity, method, _, _), members in groups.items()
            if identity == instance_id and method == "circuit_optimized"
            for row in members
        }
    )

    def completed_seeds(method):
        return {
            row["seed"]
            for row in groups[(instance_id, method, draws, cap)]
            if row["status"] == "completed"
        }

    expected_complete = bool(planned_seeds) and set(planned_seeds) <= (
        completed_seeds("circuit_optimized") & completed_seeds("uniform_valid")
    )
    require(
        comparison["complete"] is expected_complete,
        source,
        "complete flag disagrees with row statuses",
    )
    require(
        comparison["planned_rows"] == len(planned_seeds),
        source,
        "planned_rows disagrees with the planned seeds",
    )
    if not expected_complete:
        # The frozen summary records no difference for an incomplete comparison.
        require(
            "circuit_vs_uniform" not in comparison
            and "circuit_vs_cisd" not in comparison,
            source,
            "an incomplete comparison must not carry saved differences",
        )
        return

    def saved_error(method, method_draws):
        return saved_settings[(instance_id, method, method_draws, cap)][
            "mean_absolute_error"
        ]

    circuit_error = saved_error("circuit_optimized", draws)
    versus_uniform = comparison.get("circuit_vs_uniform")
    check_difference(
        versus_uniform,
        (
            "circuit_mean_absolute_error",
            "uniform_mean_absolute_error",
            "improvement",
            "interval",
            "percentiles",
        ),
        f"{source} circuit_vs_uniform",
    )
    require(
        means_agree(versus_uniform["circuit_mean_absolute_error"], circuit_error)
        and means_agree(
            versus_uniform["uniform_mean_absolute_error"],
            saved_error("uniform_valid", draws),
        )
        and means_agree(
            versus_uniform["improvement"],
            versus_uniform["uniform_mean_absolute_error"]
            - versus_uniform["circuit_mean_absolute_error"],
        ),
        source,
        "circuit_vs_uniform means disagree with the saved settings",
    )
    versus_cisd = comparison.get("circuit_vs_cisd")
    if versus_cisd is not None:
        check_difference(
            versus_cisd,
            (
                "circuit_mean_absolute_error",
                "baseline_absolute_error",
                "improvement",
                "interval",
                "percentiles",
            ),
            f"{source} circuit_vs_cisd",
        )
        require(
            means_agree(versus_cisd["circuit_mean_absolute_error"], circuit_error)
            and means_agree(
                versus_cisd["baseline_absolute_error"],
                saved_error(DETERMINISTIC_METHOD, None),
            )
            and means_agree(
                versus_cisd["improvement"],
                versus_cisd["baseline_absolute_error"]
                - versus_cisd["circuit_mean_absolute_error"],
            ),
            source,
            "circuit_vs_cisd values disagree with the saved settings",
        )
    zero_error = comparison.get("zero_parameter_ablation_mean_absolute_error")
    require(
        zero_error is None
        or means_agree(zero_error, saved_error("circuit_zero", draws)),
        source,
        "zero-parameter ablation disagrees with the saved settings",
    )


def validate_summary(summary, rows: list[dict], manifest: dict, source: str) -> dict:
    """Check the saved summary against the rows; return settings keyed by group."""
    require_fields(
        summary,
        (
            "stage",
            "row_statuses",
            "primary_setting",
            "settings",
            "comparisons",
            "gate",
        ),
        source,
    )
    require(summary["stage"] == "evaluation", source, "not an evaluation summary")
    statuses = {}
    for row in rows:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    require(
        summary["row_statuses"] == statuses,
        source,
        "row_statuses disagree with rows.json",
    )
    require_fields(summary["gate"], ("evaluated", "continue"), f"{source} gate")
    describe_gate(summary["gate"])
    primary = summary["primary_setting"]
    require_fields(primary, ("draws", "cap"), f"{source} primary_setting")
    require(
        primary["draws"] in manifest["settings"]["draw_budgets"]
        and primary["cap"] in manifest["settings"]["caps"],
        source,
        "primary setting is not part of the grid",
    )

    groups = group_rows(rows)
    require(isinstance(summary["settings"], list), source, "settings must be a list")
    saved_settings = {}
    for index, saved in enumerate(summary["settings"]):
        entry_source = f"{source} settings[{index}]"
        require_fields(saved, SETTING_FIELDS, entry_source)
        key = (saved["instance_id"], saved["method"], saved["draws"], saved["cap"])
        require(key not in saved_settings, entry_source, "duplicated setting")
        require(key in groups, entry_source, "setting has no rows")
        check_saved_group(saved, groups[key], entry_source)
        saved_settings[key] = saved
    require(
        set(saved_settings) == set(groups),
        source,
        "settings do not cover every row group",
    )

    comparisons = summary["comparisons"]
    evaluation_instances = sorted(
        {row["instance_id"] for row in rows if row["role"] == "evaluation"}
    )
    require(
        isinstance(comparisons, dict) and sorted(comparisons) == evaluation_instances,
        source,
        "comparisons do not cover the evaluation geometries",
    )
    expected_keys = {
        setting_key(draws, cap)
        for draws in manifest["settings"]["draw_budgets"]
        for cap in manifest["settings"]["caps"]
    }
    for instance_id in evaluation_instances:
        require(
            isinstance(comparisons[instance_id], dict)
            and set(comparisons[instance_id]) == expected_keys,
            source,
            f"comparisons for {instance_id} do not cover every draw budget and cap",
        )
        for draws in manifest["settings"]["draw_budgets"]:
            for cap in manifest["settings"]["caps"]:
                check_saved_comparison(
                    comparisons[instance_id][setting_key(draws, cap)],
                    saved_settings,
                    groups,
                    (instance_id, draws, cap),
                    f"{source} comparisons.{instance_id}.{setting_key(draws, cap)}",
                )
    return saved_settings


def normalize_instance(record, expected_id: str, source: str) -> dict:
    """Preparation costs and circuit metadata from one saved instance record."""
    require_fields(record, ("instance", "reference", "circuit", "fit", "cisd"), source)
    instance, fit, cisd = record["instance"], record["fit"], record["cisd"]
    require_fields(instance, ("instance_id", "spacing_angstrom", "seconds"), source)
    require(instance["instance_id"] == expected_id, source, "instance_id mismatch")
    require_fields(
        fit,
        ("status", "seconds", "starts", "chosen_start", "energy", "parameters"),
        f"{source} fit",
    )
    require(fit["status"] == "completed", source, "circuit fit did not complete")
    require(
        isinstance(fit["starts"], list)
        and all(is_integer(start.get("calls")) for start in fit["starts"])
        and fit["chosen_start"] in [start.get("start") for start in fit["starts"]],
        source,
        "fit starts are malformed",
    )
    require(
        isinstance(fit["parameters"], list)
        and all(map(is_finite_number, fit["parameters"])),
        source,
        "fit parameters must be numbers",
    )
    require_fields(cisd, ("status", "seconds", "energy"), f"{source} cisd")
    require(cisd["status"] == "completed", source, "CISD did not complete")
    resources = record["circuit"].get("resources")
    require_fields(
        resources,
        ("num_qubits", "num_parameters", "two_qubit_gates", "depth", "size", "meaning"),
        f"{source} circuit.resources",
    )
    reference = record["reference"]
    require_fields(reference, ("energy", "seconds"), f"{source} reference")
    timings = (
        fit["seconds"],
        fit["energy"],
        cisd["seconds"],
        instance["seconds"].get("rhf_and_integrals"),
        reference["seconds"].get("total"),
    )
    require(
        all(map(is_finite_number, timings)),
        source,
        "costs and energies must be numbers",
    )
    return {
        "instance_id": expected_id,
        "spacing_angstrom": instance["spacing_angstrom"],
        "fit_seconds": fit["seconds"],
        "fit_calls": sum(start["calls"] for start in fit["starts"]),
        "fit_starts": len(fit["starts"]),
        "retained_start": fit["chosen_start"],
        "fit_energy": fit["energy"],
        "parameters": fit["parameters"],
        "probability_seconds": fit.get("probability_seconds"),
        "rhf_seconds": instance["seconds"]["rhf_and_integrals"],
        "cisd_seconds": cisd["seconds"],
        "reference_seconds": reference["seconds"]["total"],
        "circuit": {
            "num_qubits": resources["num_qubits"],
            "num_parameters": resources["num_parameters"],
            "two_qubit_gates": resources["two_qubit_gates"],
            "depth": resources["depth"],
            "size": resources["size"],
            "basis_gates": resources.get("basis_gates", []),
            "meaning": resources["meaning"],
        },
    }


def load_replicate(replicate: int, contents: dict, digests: dict, freeze: dict):
    directory = ARCHIVE_DIRECTORY.format(replicate=replicate)

    def parsed(name):
        relative_path = f"{directory}/{name}"
        if relative_path not in contents:
            raise ProvenanceError(f"{relative_path}: not listed in the pinned inputs")
        return relative_path, parse_json(relative_path, contents[relative_path])

    manifest_path, manifest = parsed("manifest.json")
    validate_manifest(manifest, replicate, freeze, manifest_path)
    rows_path, raw_rows = parsed("rows.json")
    rows = validate_rows(raw_rows, manifest, rows_path)
    summary_path, summary = parsed("summary.json")
    saved_settings = validate_summary(summary, rows, manifest, summary_path)

    instances, sources = {}, {}
    for instance_id in sorted({row["instance_id"] for row in rows}):
        instance_path, record = parsed(f"instances/{instance_id}/instance.json")
        instances[instance_id] = normalize_instance(record, instance_id, instance_path)
        sources[instance_id] = instance_path
    for name, relative_path in (
        ("manifest", manifest_path),
        ("summary", summary_path),
        ("rows", rows_path),
    ):
        sources[name] = relative_path
    return {
        "replicate": replicate,
        "run_id": PurePosixPath(directory).name,
        "directory": directory,
        "manifest": manifest,
        "rows": rows,
        "summary": summary,
        "saved_settings": saved_settings,
        "groups": group_rows(rows),
        "instances": instances,
        "sources": {
            name: {"path": path, "sha256": digests[path]}
            for name, path in sources.items()
        },
    }


def row_counts(rows: list[dict]) -> dict:
    completed = sum(row["status"] == "completed" for row in rows)
    failed = sum(row["status"] == "failed" for row in rows)
    return {"planned": len(rows), "completed": completed, "failed": failed}


def describe_counts(counts: dict) -> str:
    return (
        f"{format_count(counts['planned'])} planned · "
        f"{format_count(counts['completed'])} completed · "
        f"{format_count(counts['failed'])} failed"
    )


def describe_row_identity(row: dict) -> str:
    """Readable row identity, for example H₆ r = 2.2 Å, ..., seed 210, S = 512."""
    num_atoms = row["instance_id"][1:].split("-")[0]
    subscript = num_atoms.translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))
    parts = [
        f"H{subscript} {format_spacing(row['spacing_angstrom'])}",
        METHODS[row["method"]]["label"],
        f"k = {row['cap']}",
    ]
    if row["draws"] is None:
        parts.append("deterministic (no seed or draws)")
    else:
        parts += [f"seed {row['seed']}", f"S = {format_count(row['draws'])}"]
    return ", ".join(parts)


def failed_row_record(row: dict, replicate: int) -> dict:
    """Failed-row identity and recorded fields; result fields stay null."""
    return {
        "replicate": replicate,
        "role": row["role"],
        "instance_id": row["instance_id"],
        "spacing_angstrom": row["spacing_angstrom"],
        "method": row["method"],
        "cap": row["cap"],
        "seed": row["seed"],
        "draws": row["draws"],
        "failure": row["failure"],
        "energy": row["energy"],
        "error": row["error"],
        "absolute_error": row["absolute_error"],
        "dimension": row["dimension"],
        "selected_strings": row["selected_strings"],
        "dense_energy": row["dense_energy"],
        "sqd_dense_agreement": row["sqd_dense_agreement"],
        "spin_square": row["spin_square"],
        "display": {
            "identity": describe_row_identity(row),
            "energy": format_energy(row["energy"]),
            "error": format_energy(row["error"]),
            "absolute_error": format_energy(row["absolute_error"]),
            "dense_energy": format_energy(row["dense_energy"]),
            "sqd_dense_agreement": format_precise(row["sqd_dense_agreement"]),
            "spin_square": format_precise(row["spin_square"], 4),
        },
    }


def failure_identity(row: dict) -> tuple:
    return (row["instance_id"], row["method"], row["cap"], row["seed"], row["draws"])


def build_group(saved: dict, members: list[dict], cap: int) -> dict:
    """One source at one setting: saved values plus row-derived dimension range."""
    completed = [member for member in members if member["status"] == "completed"]
    failed = len(members) - len(completed)
    dimensions = [member["dimension"] for member in completed]
    planned, done = saved["planned"], saved["completed"]
    error = saved["mean_absolute_error"]
    if done == 0:
        basis = "none"
        error_text = "no saved value"
    elif done < planned:
        basis = "completed_rows_only"
        error_text = f"{format_hartree(error)} (partial: {done} of {planned} rows)"
    else:
        basis = "all_planned_rows"
        error_text = format_hartree(error)
    deterministic = saved["method"] == DETERMINISTIC_METHOD
    dimension_text = "—"
    if dimensions:
        low, high = min(dimensions), max(dimensions)
        dimension_text = f"{saved['mean_dimension']:g}"
        if low != high:
            dimension_text += f" (range {low}–{high})"
    return {
        "method": saved["method"],
        "draws": saved["draws"],
        "cap": cap,
        "deterministic": deterministic,
        "planned": planned,
        "completed": done,
        "failed": failed,
        "complete": failed == 0 and done == planned,
        "mean_absolute_error": error,
        "error_basis": basis,
        "mean_dimension": saved["mean_dimension"],
        "dimension_range": [min(dimensions), max(dimensions)] if dimensions else None,
        "max_dimension": cap**2,
        "underfilled": saved["underfilled"],
        "bound_violations": saved["bound_violations"],
        "distinct_selections": len(
            {tuple(member["selected_strings"]) for member in completed}
        ),
        "display": {
            "error": error_text,
            "error_short": "no saved value" if error is None else format_hartree(error),
            "rows": f"{done} / {planned}" + (f" ({failed} failed)" if failed else ""),
            "dimension": dimension_text,
            "underfilled": f"{saved['underfilled']} / {done}",
            "draws": (
                "none (deterministic)"
                if deterministic
                else format_count(saved["draws"])
            ),
        },
    }


def build_difference(record: dict, kind: str) -> dict:
    interval = record["interval"]
    degenerate = interval[0] == interval[1]
    if kind == "uniform":
        bootstrap = record.get("bootstrap", {})
        meaning = (
            f"Paired percentile bootstrap over {record.get('rows')} repetition rows "
            f"({format_count(bootstrap.get('resamples', 0))} resamples, seed "
            f"{bootstrap.get('seed')}); " + describe_percentiles(record["percentiles"])
        )
    else:
        meaning = (
            "CISD stays fixed while circuit rows are resampled; "
            + describe_percentiles(record["percentiles"])
            + f". Saved meaning: {record.get('meaning', 'not recorded')}"
        )
    return {
        "value": record["improvement"],
        "interval": interval,
        "percentiles": record["percentiles"],
        "degenerate_interval": degenerate,
        "display": {
            "value": format_signed_hartree(record["improvement"]),
            "interval": format_interval(interval),
            "meaning": meaning,
        },
    }


def build_comparison(comparison: dict, circuit_group: dict) -> dict:
    if not comparison["complete"]:
        return {
            "complete": False,
            "planned_rows": comparison["planned_rows"],
            "uniform_minus_circuit": None,
            "cisd_minus_circuit": None,
            "zero_parameter_ablation_mean_absolute_error": None,
            "display": {
                "missing_reason": "Comparison incomplete: a planned row in this "
                "setting failed, so the saved summary records no difference or "
                "interval here."
            },
        }
    versus_cisd = comparison.get("circuit_vs_cisd")
    cisd_difference = (
        None if versus_cisd is None else build_difference(versus_cisd, "cisd")
    )
    if cisd_difference is not None and cisd_difference["degenerate_interval"]:
        cisd_difference["display"]["meaning"] += (
            f". Zero-width interval: the {circuit_group['completed']} circuit rows "
            f"share {circuit_group['distinct_selections']} distinct selection(s)."
        )
    zero_error = comparison.get("zero_parameter_ablation_mean_absolute_error")
    return {
        "complete": True,
        "planned_rows": comparison["planned_rows"],
        "uniform_minus_circuit": build_difference(
            comparison["circuit_vs_uniform"], "uniform"
        ),
        "cisd_minus_circuit": cisd_difference,
        "zero_parameter_ablation_mean_absolute_error": zero_error,
        "display": {"missing_reason": None},
    }


def build_preparation(prepared: dict) -> dict:
    circuit = prepared["circuit"]
    return {
        **{key: value for key, value in prepared.items() if key != "parameters"},
        "display": {
            "geometry": format_spacing(prepared["spacing_angstrom"]),
            "fit": f"{format_seconds(prepared['fit_seconds'])} "
            f"({format_count(prepared['fit_calls'])} objective calls, "
            f"{prepared['fit_starts']} starts)",
            "retained_start": f"{prepared['retained_start']} start",
            "fit_energy": format_energy(prepared["fit_energy"]),
            "cisd": format_seconds(prepared["cisd_seconds"]),
            "rhf": format_seconds(prepared["rhf_seconds"]),
            "reference": format_seconds(prepared["reference_seconds"]),
            "circuit": f"{circuit['num_qubits']} qubits, {circuit['num_parameters']} "
            f"parameters, {format_count(circuit['two_qubit_gates'])} CX, depth "
            f"{format_count(circuit['depth'])}",
        },
    }


def build_setting(record: dict, draws: int, cap: int, primary: dict) -> dict:
    replicate, saved = record["replicate"], record["saved_settings"]
    evaluation_ids = sorted(record["summary"]["comparisons"])
    geometries, setting_rows = [], []
    for instance_id in evaluation_ids:
        groups = []
        for method in METHOD_ORDER:
            method_draws = None if method == DETERMINISTIC_METHOD else draws
            key = (instance_id, method, method_draws, cap)
            groups.append(build_group(saved[key], record["groups"][key], cap))
            setting_rows.extend(record["groups"][key])
        comparison = record["summary"]["comparisons"][instance_id][
            setting_key(draws, cap)
        ]
        spacing = record["instances"][instance_id]["spacing_angstrom"]
        geometries.append(
            {
                "instance_id": instance_id,
                "spacing_angstrom": spacing,
                "label": format_spacing(spacing),
                "groups": groups,
                "comparison": build_comparison(comparison, groups[0]),
                "counts": row_counts(
                    [row for row in setting_rows if row["instance_id"] == instance_id]
                ),
            }
        )
    counts = row_counts(setting_rows)
    return {
        "key": setting_key(draws, cap),
        "draws": draws,
        "cap": cap,
        "is_primary": {"draws": draws, "cap": cap} == primary,
        "geometries": geometries,
        "counts": counts,
        "failed_rows": [
            failed_row_record(row, replicate)
            for row in setting_rows
            if row["status"] == "failed"
        ],
        "display": {
            "counts": describe_counts(counts),
            "label": f"k = {cap}, S = {format_count(draws)}",
        },
    }


def build_replicate_view(record: dict, primary: dict, primary_replicate: int) -> dict:
    manifest, rows = record["manifest"], record["rows"]
    settings = manifest["settings"]
    h4_rows = [row for row in rows if row["role"] == "correctness_gate"]
    h6_rows = [row for row in rows if row["role"] == "evaluation"]
    totals = {
        "all": row_counts(rows),
        "correctness_gate": row_counts(h4_rows),
        "evaluation": row_counts(h6_rows),
    }
    return {
        "replicate": record["replicate"],
        "python_hash_seed": str(manifest["python_hash_seed"]),
        "primary": record["replicate"] == primary_replicate,
        "run_id": record["run_id"],
        "directory": record["directory"],
        "status": manifest["status"],
        "elapsed_seconds": manifest["elapsed_seconds"],
        "started_utc": manifest["started_utc"],
        "finished_utc": manifest["finished_utc"],
        "platform": manifest.get("platform"),
        "python": manifest.get("python"),
        "packages": manifest.get("packages", {}),
        "peak_resident_memory_bytes": manifest.get("peak_resident_memory", {}).get(
            "value"
        ),
        "correctness_gate_passed": manifest["correctness_gate_passed"],
        "gate": describe_gate(record["summary"]["gate"]),
        "totals": totals,
        "failed_rows": [
            failed_row_record(row, record["replicate"])
            for row in rows
            if row["status"] == "failed"
        ],
        "settings": {
            setting_key(draws, cap): build_setting(record, draws, cap, primary)
            for draws in settings["draw_budgets"]
            for cap in settings["caps"]
        },
        "preparation": [
            build_preparation(record["instances"][instance_id])
            for instance_id in sorted(record["summary"]["comparisons"])
        ],
        "sources": record["sources"],
        "display": {
            "label": f"Replicate {record['replicate']}"
            + (" (primary)" if record["replicate"] == primary_replicate else ""),
            "totals": describe_counts(totals["all"]),
            "correctness_gate": describe_counts(totals["correctness_gate"]),
            "evaluation": describe_counts(totals["evaluation"]),
            "elapsed": format_seconds(manifest["elapsed_seconds"]),
        },
    }


def max_parameter_difference(parameters: list, reference: list) -> float:
    require(
        len(parameters) == len(reference),
        "instance.json",
        "fit parameter counts differ between replicates",
    )
    return max(abs(value - base) for value, base in zip(parameters, reference))


def describe_parameter_difference(value: float) -> str:
    return "0 (identical)" if value == 0 else f"{value:.3g} rad"


def describe_sign(entries: list[dict]) -> dict:
    """Which preparations give CISD − circuit above or below zero at one setting."""
    positive, negative, unavailable = [], [], []
    for entry in entries:
        difference = entry["cisd_minus_circuit"]
        if difference is None:
            unavailable.append(entry["replicate"])
        elif difference["value"] > 0:
            positive.append(entry["replicate"])
        elif difference["value"] < 0:
            negative.append(entry["replicate"])
    parts = []
    if negative:
        parts.append(
            f"{format_replicate_list(negative)}: CISD {MINUS} circuit is negative "
            "(the circuit error is larger than CISD's)."
        )
    if positive:
        parts.append(
            f"{format_replicate_list(positive)}: CISD {MINUS} circuit is positive "
            "(the circuit error is smaller than CISD's)."
        )
    if unavailable:
        parts.append(
            f"{format_replicate_list(unavailable)}: no saved CISD {MINUS} circuit "
            "difference (comparison incomplete)."
        )
    differs = bool(positive) and bool(negative)
    if differs:
        parts.append("The sign depends on the preparation.")
    return {
        "positive": positive,
        "negative": negative,
        "unavailable": unavailable,
        "sign_differs": differs,
        "display": " ".join(parts),
    }


def build_sensitivity(records: list[dict], replicate_views: list[dict]) -> dict:
    """Preparations of the same 2.2 Å geometry side by side; nothing is pooled."""
    primary_record = records[0]
    fits = []
    for record in records:
        prepared = record["instances"][SENSITIVITY_INSTANCE]
        difference = max_parameter_difference(
            prepared["parameters"],
            primary_record["instances"][SENSITIVITY_INSTANCE]["parameters"],
        )
        fits.append(
            {
                "replicate": record["replicate"],
                "python_hash_seed": str(record["manifest"]["python_hash_seed"]),
                "retained_start": prepared["retained_start"],
                "fit_energy": prepared["fit_energy"],
                "fit_seconds": prepared["fit_seconds"],
                "fit_calls": prepared["fit_calls"],
                "cisd_seconds": prepared["cisd_seconds"],
                "max_parameter_difference_rad": difference,
                "display": {
                    "retained_start": f"{prepared['retained_start']} start",
                    "fit_energy": format_energy(prepared["fit_energy"]),
                    "fit": f"{format_seconds(prepared['fit_seconds'])} "
                    f"({format_count(prepared['fit_calls'])} calls)",
                    "cisd": format_seconds(prepared["cisd_seconds"]),
                    "parameter_difference": describe_parameter_difference(difference),
                },
            }
        )

    by_setting, signs = {}, {}
    for key in replicate_views[0]["settings"]:
        entries = []
        for view in replicate_views:
            geometry = next(
                item
                for item in view["settings"][key]["geometries"]
                if item["instance_id"] == SENSITIVITY_INSTANCE
            )
            groups = {group["method"]: group for group in geometry["groups"]}
            entries.append(
                {
                    "replicate": view["replicate"],
                    "groups": groups,
                    "cisd_minus_circuit": geometry["comparison"]["cisd_minus_circuit"],
                    "uniform_minus_circuit": geometry["comparison"][
                        "uniform_minus_circuit"
                    ],
                    "comparison_complete": geometry["comparison"]["complete"],
                }
            )
        by_setting[key] = entries
        signs[key] = describe_sign(entries)

    other_geometries = []
    for instance_id in sorted(primary_record["summary"]["comparisons"]):
        if instance_id == SENSITIVITY_INSTANCE:
            continue
        largest = max(
            max_parameter_difference(
                record["instances"][instance_id]["parameters"],
                primary_record["instances"][instance_id]["parameters"],
            )
            for record in records
        )
        spacing = primary_record["instances"][instance_id]["spacing_angstrom"]
        other_geometries.append(
            {
                "instance_id": instance_id,
                "label": format_spacing(spacing),
                "max_parameter_difference_rad": largest,
                "retained_starts": [
                    record["instances"][instance_id]["retained_start"]
                    for record in records
                ],
                "display": f"{format_spacing(spacing)}: largest fitted-parameter "
                f"difference from replicate 0 is "
                f"{describe_parameter_difference(largest)}",
            }
        )
    spacing = primary_record["instances"][SENSITIVITY_INSTANCE]["spacing_angstrom"]
    return {
        "instance_id": SENSITIVITY_INSTANCE,
        "spacing_angstrom": spacing,
        "label": format_spacing(spacing),
        "fits": fits,
        "by_setting": by_setting,
        "signs": signs,
        "other_geometries": other_geometries,
    }


def nice_axis(maximum: float) -> dict:
    """One fixed error axis for every filter, so switching never rescales the bars."""
    if maximum <= 0:
        maximum = 1.0
    base = 10 ** (math.floor(math.log10(maximum)) - 1)
    for factor in (1, 2, 2.5, 5, 10, 20, 25, 50, 100):
        step = factor * base
        if math.ceil(maximum / step - 1e-9) <= 8:
            break
    count = math.ceil(maximum / step - 1e-9)
    decimals = max(0, -math.floor(math.log10(step) + 1e-9))
    ticks = [round(index * step, 12) for index in range(count + 1)]
    return {
        "max": round(count * step, 12),
        "ticks": ticks,
        "tick_labels": [f"{tick:.{decimals}f}" for tick in ticks],
    }


def build_view(
    records: list[dict], freeze: dict, inputs: dict, report: dict, pinned_path: str
) -> dict:
    primary_replicate = freeze["primary_python_hash_seed"]
    primary_summary = records[0]["summary"]
    primary = {
        "draws": primary_summary["primary_setting"]["draws"],
        "cap": primary_summary["primary_setting"]["cap"],
    }
    for record in records:
        require(
            record["summary"]["primary_setting"] == primary_summary["primary_setting"],
            record["sources"]["summary"]["path"],
            "primary setting differs between replicates",
        )
    settings = records[0]["manifest"]["settings"]
    replicate_views = [
        build_replicate_view(record, primary, primary_replicate) for record in records
    ]
    evaluation_errors = [
        group["mean_absolute_error"]
        for view in replicate_views
        for setting in view["settings"].values()
        for geometry in setting["geometries"]
        for group in geometry["groups"]
        if group["mean_absolute_error"] is not None
    ]

    identities = [
        sorted(failure_identity(row) for row in view["failed_rows"])
        for view in replicate_views
    ]
    failed_counts = [view["totals"]["evaluation"]["failed"] for view in replicate_views]
    primary_view = replicate_views[0]
    primary_gate = primary_view["gate"]
    failed_spacings = sorted(
        {row["spacing_angstrom"] for row in primary_view["failed_rows"]}
    )
    if primary_gate["status"] == "not_applied":
        gate_detail = (
            f"The frozen rule disables the gate when any planned row at an evaluation "
            f"geometry fails. Replicate {primary_replicate} has "
            f"{primary_view['totals']['evaluation']['failed']} failed H₆ evaluation "
            f"row(s) ("
            + ", ".join(format_spacing(spacing) for spacing in failed_spacings)
            + "). This is neither a pass nor a fail, and no continue or pivot claim "
            "is made."
        )
    else:
        gate_detail = "Saved gate outcome: " + primary_gate["label"]
    return {
        "kind": "derived read-only view of saved ChemScope revision-1 archives",
        "protocol": {
            "name": freeze["protocol"],
            "revision": freeze["revision"],
            "frozen_utc": freeze["frozen_utc"],
        },
        "execution": {
            "mode": EXECUTION_MODE,
            "noise_model": None,
            "remote_execution": False,
            "label": EXECUTION_LABEL,
        },
        "defaults": {"replicate": primary_replicate, **primary},
        "choices": {
            "replicates": [view["replicate"] for view in replicate_views],
            "caps": sorted(settings["caps"]),
            "draws": sorted(settings["draw_budgets"]),
        },
        "methods": [{"id": method, **METHODS[method]} for method in METHOD_ORDER],
        "gate": {
            **primary_gate,
            "primary_replicate": primary_replicate,
            "per_replicate": [
                {"replicate": view["replicate"], **view["gate"]}
                for view in replicate_views
            ],
            "display": {"detail": gate_detail},
        },
        "failures": {
            "same_identities_in_all_replicates": all(
                identity == identities[0] for identity in identities
            ),
            "failed_evaluation_rows_per_replicate": failed_counts,
        },
        "axis": nice_axis(max(evaluation_errors, default=0.0)),
        "replicates": replicate_views,
        "sensitivity": build_sensitivity(records, replicate_views),
        "provenance": {
            "pinned_manifest": pinned_path,
            "inputs": [
                {"path": path, "sha256": digest, "status": "verified"}
                for path, digest in inputs.items()
            ],
            "report": report,
        },
    }


def load_viewer_data(
    repo_root: Path = REPO_ROOT, pinned_path: Path = PINNED_INPUTS_PATH
) -> dict:
    """Verify every pinned input, validate it and return the display view."""
    pinned = read_pinned_manifest(pinned_path)
    contents = read_verified_inputs(repo_root, pinned["inputs"])
    if FREEZE_FILE not in contents:
        raise ProvenanceError(f"{FREEZE_FILE}: not listed in the pinned inputs")
    try:
        freeze = parse_json(FREEZE_FILE, contents[FREEZE_FILE])
        validate_freeze(freeze, FREEZE_FILE)
        records = [
            load_replicate(replicate, contents, pinned["inputs"], freeze)
            for replicate in REPLICATES
        ]
        require(
            records[0]["replicate"] == freeze["primary_python_hash_seed"],
            FREEZE_FILE,
            "primary replicate is not the first archive",
        )
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        # A shape the checks above did not anticipate is still a data error, not a view.
        raise ViewerDataError(
            f"Saved data has an unexpected structure: {type(error).__name__}: {error}"
        ) from error
    try:
        pinned_label = pinned_path.resolve().relative_to(repo_root.resolve())
    except ValueError:
        pinned_label = pinned_path.name
    return build_view(
        records,
        freeze,
        pinned["inputs"],
        check_cited_report(repo_root, pinned["cited_report"]),
        str(PurePosixPath(pinned_label)),
    )
