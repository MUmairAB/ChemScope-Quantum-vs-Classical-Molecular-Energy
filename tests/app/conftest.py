"""Shared fixtures: the verified view of the real archives and disposable copies."""

from hashlib import sha256
import json
from pathlib import Path
import shutil

import pytest

import viewer_data


class ArchiveCopy:
    """Pinned inputs copied under a temporary repository root with their own manifest.

    `write_bytes(..., repin=False)` simulates an altered archive; `repin=True` keeps the
    hashes valid so a test reaches record validation instead of provenance checks.
    """

    def __init__(self, root: Path, pinned_path: Path):
        self.root = root
        self.pinned_path = pinned_path

    def pins(self) -> dict:
        return json.loads(self.pinned_path.read_text())

    def path(self, relative_path: str) -> Path:
        return self.root / relative_path

    def read_json(self, relative_path: str):
        return json.loads(self.path(relative_path).read_text())

    def write_bytes(self, relative_path: str, data: bytes, repin: bool) -> None:
        self.path(relative_path).write_bytes(data)
        if repin:
            pins = self.pins()
            pins["inputs"][relative_path] = sha256(data).hexdigest()
            self.pinned_path.write_text(json.dumps(pins, indent=2))

    def write_json(self, relative_path: str, record, repin: bool = True) -> None:
        self.write_bytes(relative_path, json.dumps(record).encode(), repin)

    def load(self) -> dict:
        return viewer_data.load_viewer_data(self.root, self.pinned_path)


@pytest.fixture(scope="session")
def real_view() -> dict:
    return viewer_data.load_viewer_data()


@pytest.fixture
def archive_copy(tmp_path) -> ArchiveCopy:
    pins = viewer_data.read_pinned_manifest(viewer_data.PINNED_INPUTS_PATH)
    root = tmp_path / "repo"
    for relative_path in [*pins["inputs"], pins["cited_report"]["path"]]:
        target = root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(viewer_data.REPO_ROOT / relative_path, target)
    pinned_path = root / "app" / "pinned_inputs.json"
    pinned_path.parent.mkdir(parents=True)
    shutil.copyfile(viewer_data.PINNED_INPUTS_PATH, pinned_path)
    return ArchiveCopy(root, pinned_path)
