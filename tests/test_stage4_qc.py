"""Synthetic MAT fixtures exercise software only, not bearing evidence."""

import io
import json
from pathlib import Path
import types
from unittest.mock import patch

import numpy as np
import pytest
from scipy.io import savemat

from cos1 import paderborn_io as source
from cos1.paderborn_qc import axis_for, grid_metrics, inspect_mat, inventory, signal_metrics
from cos1.stage4_qc import main


@pytest.fixture
def cfg():
    path = Path(source.__file__).resolve().parents[2] / "configs/stage4/paderborn_qc.json"
    return source.config(path)


def mat(path, data=None, time=None, unit="s", name="vibration_1", explicit=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if data is None:
        data = np.random.default_rng(17).normal(size=256000)
    if time is None:
        time = np.arange(len(data)) / 64000
    y = {"Name": name, "Data": data, "Unit": "test_unit_not_real_data"}
    if explicit:
        y["XIndex"] = 1
    savemat(path, {path.stem: {"X": {"Name": "time", "Data": time, "Unit": unit}, "Y": y}})
    return path


def test_mat_schema_fixture_and_grid(tmp_path, cfg):
    path = mat(tmp_path / "N15_M07_F10_K001_1.mat")
    channels, data = inspect_mat(path, cfg)
    assert len(data) == 256000
    assert channels[0]["fs_from_grid_hz"] == pytest.approx(64000)
    assert channels[0]["n_over_fs_s"] == pytest.approx(4)
    assert channels[0]["span_s"] == pytest.approx(4 - 1 / 64000)
    assert channels[0]["issues"] == []


@pytest.mark.parametrize("fault,expected", [
    ("nan", "nonfinite_samples"), ("gap", "nonuniform_or_missing_time_samples"),
    ("endpoint", "length_requires_explicit_duration_policy"),
    ("wrong_fs", "unexpected_vibration_sampling_rate"),
    ("constant", "constant_channel"), ("time_unit", "Time unit not confirmed")])
def test_fault_screening(tmp_path, cfg, fault, expected):
    n = 256001 if fault == "endpoint" else 256000
    data = np.random.default_rng(19).normal(size=n)
    time = np.arange(n) / (32000 if fault == "wrong_fs" else 64000)
    if fault == "nan":
        data[7] = np.nan
    if fault == "gap":
        time[100:] += 1 / 64000
    if fault == "constant":
        data[:] = 5
    path = mat(tmp_path / "N15_M07_F10_K001_1.mat", data, time,
               unit="unknown" if fault == "time_unit" else "s")
    channels, _ = inspect_mat(path, cfg)
    assert any(expected in issue for issue in channels[0]["issues"])


def test_axes_are_not_assumed_same_rate(tmp_path, cfg):
    path = tmp_path / "N15_M07_F10_K001_1.mat"
    y = [{"Name": "speed", "Unit": "rpm", "Data": np.arange(4), "XIndex": 2},
         {"Name": "vibration_1", "Unit": "g", "Data": np.arange(256000), "XIndex": 1}]
    x = [{"Name": "time", "Unit": "s", "Data": np.arange(256000) / 64000},
         {"Name": "time", "Unit": "s", "Data": np.arange(4)}]
    savemat(path, {path.stem: {"X": x, "Y": y}})
    channels, _ = inspect_mat(path, cfg)
    assert channels[0]["fs_from_grid_hz"] == 1
    assert channels[1]["fs_from_grid_hz"] == pytest.approx(64000)


def test_ambiguous_time_rejected():
    axes = [{"Unit": "s", "Data": np.arange(4)}, {"Unit": "s", "Data": np.arange(4) / 2}]
    with pytest.raises(ValueError, match="ambiguous"):
        axis_for({}, axes, 4)


@pytest.mark.parametrize("time", [[0, 1, 1], [2, 1, 0], [0, 1, np.nan]])
def test_invalid_time_rejected(time):
    with pytest.raises(ValueError):
        grid_metrics(np.array(time), 1e-6)


def test_name_selection_not_position(tmp_path, cfg):
    path = mat(tmp_path / "N15_M07_F10_K001_1.mat", name="motor_current")
    with pytest.raises(ValueError, match="named vibration"):
        inspect_mat(path, cfg)


def test_empty_inventory_has_explicit_missing(tmp_path, cfg):
    result = inventory(tmp_path / "external", cfg, tmp_path / "qc")
    assert result["missing_records"] == 220
    assert result["present_unique_files"] == result["signal_checks_pass"] == 0
    assert result["ready_for_diagnostic_run"] is False


def test_duplicates_and_different_bearings(tmp_path, cfg):
    root = tmp_path / "data"
    for bid in ["K001", "KA04"]:
        mat(root / "raw" / bid / f"N15_M07_F10_{bid}_1.mat")
    result = inventory(root, cfg, tmp_path / "qc")
    assert result["present_unique_files"] == 2
    assert result["signal_checks_pass"] == 0
    assert any(d["kind"] == "vibration_array" for d in result["duplicates"])
    assert any(d["kind"] == "aligned_block" for d in result["duplicates"])


def test_record_id_ambiguity_and_other_modes(tmp_path, cfg):
    root = tmp_path / "data"
    for folder in ["a", "b"]:
        mat(root / "raw" / folder / "N15_M07_F10_K001_1.mat")
    mat(root / "raw" / "N09_M07_F10_K001_1.mat")
    result = inventory(root, cfg, tmp_path / "qc")
    assert result["present_unique_files"] == 0
    assert result["missing_records"] == 219
    assert len(result["unexpected_files"]) == 1


@pytest.mark.parametrize("name", ["../evil.mat", "C:/evil.mat", "/evil.mat", "x/../../evil", "..\\evil.mat"])
def test_path_traversal_rejected(name):
    with pytest.raises(ValueError):
        source.safe_member(name)


def test_selection():
    assert source.selected_member("K001/N15_M07_F10_K001_1.mat", "K001")
    assert source.selected_member("K001/profile.pdf", "K001")
    assert not source.selected_member("K001/N09_M07_F10_K001_1.mat", "K001")
    assert not source.selected_member("N15_M07_F10_KA01_1.mat", "K001")
    assert not source.selected_member("N15_M07_F10_K001_21.mat", "K001")


class Response(io.BytesIO):
    status = 200

    def __init__(self, data, length=None, url=None):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data) if length is None else length)}
        self.url = url or source.SOURCE + "K001.rar"

    def geturl(self):
        return self.url


def test_download_atomic_cached_and_tamper(tmp_path):
    data = b"Rar!\x1a\x07\x00" + b"fixture"
    result = source.download(tmp_path, "K001", opener=lambda *a, **k: Response(data))
    assert result["status"] == "downloaded"
    assert source.download(tmp_path, "K001")["status"] == "cached_hash_verified"
    (tmp_path / "archives/K001.rar").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        source.download(tmp_path, "K001")


@pytest.mark.parametrize("kind", ["html", "truncated", "redirect", "http"])
def test_download_failure_never_finalizes(tmp_path, kind):
    data = b"Rar!\x1a\x07\x00fixture"
    response = Response(b"<html>error" if kind == "html" else data,
                        length=500 if kind == "truncated" else None,
                        url="https://example.org" if kind == "redirect" else None)
    if kind == "http":
        response.status = 503
    with pytest.raises(ValueError):
        source.download(tmp_path, "K001", opener=lambda *a, **k: response)
    assert not (tmp_path / "archives/K001.rar").exists()


def test_manual_registration_not_official_provenance(tmp_path):
    (tmp_path / "archives").mkdir()
    (tmp_path / "archives/K001.rar").write_bytes(b"Rar!\x1a\x07\x00fixture")
    with pytest.raises(ValueError, match="register"):
        source.download(tmp_path, "K001")
    result = source.register(tmp_path, "K001")
    assert result["provenance"] == "user_supplied_origin_not_independently_verified"


def test_selective_extraction_with_mock_rar(tmp_path):
    # A mocked container tests routing; it is NOT evidence of decoding a real RAR.
    (tmp_path / "archives").mkdir()
    (tmp_path / "archives/K001.rar").write_bytes(b"Rar!\x1a\x07\x00fixture")
    source.register(tmp_path, "K001")
    names = ["K001/N15_M07_F10_K001_1.mat", "K001/N09_M07_F10_K001_1.mat", "K001/profile.pdf"]

    class FakeRAR:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def infolist(self):
            return [types.SimpleNamespace(filename=n, file_size=4, isdir=lambda: False,
                                          is_symlink=lambda: False) for n in names]

        def open(self, member):
            return io.BytesIO(b"test")

    with patch("rarfile.RarFile", FakeRAR):
        result = source.extract(tmp_path, "K001")
    assert len(result["listing"]) == 3
    assert len(result["extracted"]) == 2
    assert not (tmp_path / "raw/K001/K001/N09_M07_F10_K001_1.mat").exists()


def test_qc_does_not_overwrite(tmp_path, cfg):
    inventory(tmp_path / "data", cfg, tmp_path / "qc")
    with pytest.raises(FileExistsError):
        inventory(tmp_path / "data", cfg, tmp_path / "qc")


def test_cli_outside_cwd_and_no_raw_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = main(["qc", "--data-root", str(tmp_path / "external"), "--run-id", "test"])
    assert code == 2
    summary = json.loads((tmp_path / "external/runs/test/summary.json").read_text())
    assert summary["missing_records"] == 220


def test_saturation_only_heuristic():
    result = signal_metrics(np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=float))
    assert result["possible_saturation"]


def test_external_root_rejects_project():
    with pytest.raises(ValueError, match="outside"):
        source.data_root(Path(source.__file__).resolve().parents[2] / "data/new")


def test_extraction_never_downloads_missing_archive(tmp_path):
    with patch("cos1.paderborn_io.download") as network:
        with pytest.raises(ValueError, match="before extraction"):
            source.extract(tmp_path, "K001")
        network.assert_not_called()


def test_corrupt_mat_is_not_a_missing_or_valid_record(tmp_path, cfg):
    path = tmp_path / "external/raw/K001/N15_M07_F10_K001_1.mat"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a MATLAB file")
    result = inventory(tmp_path / "external", cfg, tmp_path / "qc")
    assert result["present_unique_files"] == 1
    assert result["missing_records"] == 219
    assert result["signal_checks_pass"] == 0
