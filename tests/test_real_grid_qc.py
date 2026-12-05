"""Time policy tests; four optional original-MAT regressions (COS1_DATA_ROOT/raw)."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from cos1.paderborn_io import config, sha256
from cos1.paderborn_qc import _time_report, grid_metrics, inspect_mat, signal_metrics

CFG = config(Path(__file__).resolve().parents[1] / "configs/stage4/paderborn_qc.json")


def axis_case(unit="", rate=4_000, stop=4, raster="Mech_4kHz", explicit=True):
    t = np.arange(16_001) / rate
    c = {"Name": "speed", "Raster": raster, "DownSampling": 1}
    if explicit:
        c["XIndex"] = 1
    a = {"Data": t, "Raster": "Mech_4kHz", "Unit": unit}
    desc = {"Measurement": {"Length": 4, "StartTimestamp": 0.1, "StopTimestamp": 4.1},
            "Recording": {"StopCondition": f"Time limit: {stop}"}}
    r = {"name": "speed", "issues": []}
    _time_report(r, c, [a], len(t), desc, CFG)
    return r


@pytest.mark.parametrize("kwargs", [{"unit": "ticks"}, {"unit": np.array([3, 5])},
                                    {"rate": 4}, {"stop": 6}, {"raster": "wrong"},
                                    {"explicit": False}])
def test_inference_requires_independent_anchors(kwargs):
    with pytest.raises(ValueError, match="Time unit not confirmed"):
        axis_case(**kwargs)


def test_seconds_are_not_reported_as_explicit():
    r = axis_case()
    assert r["time_unit_reported"] == "" and r["time_unit_status"] == "inferred_seconds"
    assert "Measurement.Length" in r["time_unit_evidence"]
    assert r["fs_span_hz"] == pytest.approx(4000)


def test_explicit_milliseconds_not_overridden():
    r = axis_case(unit="ms", rate=4)
    assert r["time_unit_status"] == "explicit" and r["fs_span_hz"] == pytest.approx(4000)


def test_nonuniform_same_span_as_uniform():
    t = np.array([0, .25, .5, 2, 4])
    r = grid_metrics(t, 1e-6, nominal=1)
    assert r["fs_span_hz"] == 1 and r["fs_median_hz"] != 1
    assert not r["uniform_grid"]
    assert r["short_dt"]["first_20_runs"] == [[0, 2, 0, .5]]
    assert r["long_dt"]["first_20_runs"] == [[3, 4, 2, 4]]


def test_short_aux_is_measured_but_rails_unassessable():
    r = signal_metrics(np.ones(5), short_aux=True)
    assert r["constant"] and r["n"] == 5 and r["possible_saturation"] is None
    r = signal_metrics(np.clip(np.arange(300), 0, 150), short_aux=True)
    assert r["possible_saturation"]


@pytest.mark.parametrize("key,n,hz,short,long", [
    ("K001_1", 256001, 64000.021, 0, 0), ("KA04_1", 256004, 64000.825, 5, 0),
    ("K002_18", 278265, 69566.045, 30656, 0), ("KA22_18", 277166, 69291.272, 29149, 1)])
def test_original_mat(key, n, hz, short, long):
    root = os.getenv("COS1_DATA_ROOT")
    if not root:
        pytest.skip("Set COS1_DATA_ROOT to test original MAT files")
    rid = "N15_M07_F10_" + key
    files = list((Path(root) / "raw").rglob(rid + ".mat"))
    assert len(files) == 1, f"Expected exactly one {rid}.mat under raw/"
    path = files[0]
    digest = sha256(path)
    known = json.loads((Path(__file__).with_name("paderborn_qc_reference_hashes.json")).read_text())
    assert digest == known[rid]
    mat = loadmat(path, simplify_cells=True)[rid]
    rows, v = inspect_mat(path, CFG)
    assert len(rows) == 7 and len(mat["X"]) == 3
    assert all(r["time_unit_status"] == "inferred_seconds" and r["unit_reported"] == "" for r in rows)
    for r, y in zip(rows, mat["Y"], strict=True):
        assert r["name"] == y["Name"] and r["axis_index"] == y["XIndex"]
        for array, key_hash in [(y["Data"], "signal_sha256"),
                                (mat["X"][y["XIndex"]-1]["Data"], "time_raw_sha256")]:
            assert hashlib.sha256(np.asarray(array, dtype="<f8").tobytes()).hexdigest() == r[key_hash]
    original = next(y["Data"] for y in mat["Y"] if y["Name"] == "vibration_1")
    np.testing.assert_array_equal(v, original)
    r = next(r for r in rows if r["name"] == "vibration_1")
    assert r["axis_raster"] == "HostService" and r["axis_index"] == 2
    assert r["record_metadata"]["Info"] == mat["Info"]
    assert r["record_metadata"]["Description"]["Measurement"] == mat["Description"]["Measurement"]
    assert r["n"] == n and r["fs_span_hz"] == pytest.approx(hz, abs=.001)
    assert (r["short_dt"]["interval_count"], r["long_dt"]["interval_count"]) == (short, long)
    assert sha256(path) == digest
