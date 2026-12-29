"""Save the hashes of the current source, so that an evaluation cannot start after a change."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from chemscope import pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise SystemExit(f"{arguments.output} already exists and was not changed.")

    record = {
        "protocol": pilot.PROTOCOL,
        "status": "frozen",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": pilot.current_source_hashes(),
    }
    arguments.output.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Saved {arguments.output}")


if __name__ == "__main__":
    main()
