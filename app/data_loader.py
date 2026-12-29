"""Check the saved study files and return them to the page as JSON."""

from hashlib import sha256
import json
from pathlib import Path

import viewer_data

REPORT_PATH = "docs/study-results.md"


def response_json(operation):
    """Run one check and describe a failure instead of showing partial results."""
    try:
        response = {"ok": True, "status": 200, "payload": operation()}
    except viewer_data.ViewerDataError as error:
        payload = {
            "kind": error.kind,
            "error": error.message,
            "problems": error.problems,
        }
        response = {"ok": False, "status": 422, "payload": payload}
    except (OSError, ValueError) as error:
        payload = {
            "kind": "provenance_error",
            "error": "A saved file could not be checked.",
            "problems": [str(error)],
        }
        response = {"ok": False, "status": 422, "payload": payload}
    return json.dumps(response, ensure_ascii=False, allow_nan=False)


def study_json():
    return response_json(viewer_data.load_viewer_data)


def load_report():
    pins = viewer_data.read_pinned_manifest(viewer_data.PINNED_INPUTS_PATH)
    content = (viewer_data.REPO_ROOT / REPORT_PATH).read_bytes()
    digest = sha256(content).hexdigest()
    if digest != pins["cited_report"]["sha256"]:
        raise viewer_data.ProvenanceError("The report differs from its saved hash.")
    return {
        "name": "chemscope-study-results.md",
        "text": content.decode("utf-8"),
        "sha256": digest,
    }


def report_json():
    return response_json(load_report)
