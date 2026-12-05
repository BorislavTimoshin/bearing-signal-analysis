"""Installer must preflight all conflicts before any writes."""

import importlib.util
import json
from pathlib import Path

import pytest


def installer():
    path = Path(__file__).resolve().parents[1] / "INSTALL_STAGE4_QC.py"
    spec = importlib.util.spec_from_file_location("stage4_installer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_installer_no_partial_changes_on_conflict(tmp_path):
    module = installer()
    package, target = tmp_path / "package", tmp_path / "target"
    package.mkdir()
    target.mkdir()
    (package / "one.txt").write_text("one")
    (package / "two.txt").write_text("two")
    (target / "two.txt").write_text("user change")
    manifest = {"baseline": {}, "files": {x: module.digest(package / x)
                                          for x in ["one.txt", "two.txt"]}}
    (package / "STAGE4_QC_UPDATE_MANIFEST.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="conflict"):
        module.install(package, target, apply=True)
    assert not (target / "one.txt").exists()
    assert (target / "two.txt").read_text() == "user change"


def test_installer_dry_run_apply_and_idempotence(tmp_path):
    module = installer()
    package, target = tmp_path / "package", tmp_path / "target"
    package.mkdir()
    target.mkdir()
    (package / "one.txt").write_text("one")
    manifest = {"baseline": {}, "files": {"one.txt": module.digest(package / "one.txt")}}
    (package / "STAGE4_QC_UPDATE_MANIFEST.json").write_text(json.dumps(manifest))
    module.install(package, target, apply=False)
    assert not (target / "one.txt").exists()
    module.install(package, target, apply=True)
    module.install(package, target, apply=True)
    assert (target / "one.txt").read_text() == "one"
