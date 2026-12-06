import copy
import json
import os

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook
from cos1 import pilot_dsp as dsp
from cos1.spectrum import amplitude_spectrum
from cos1.va2.experiment import DEFAULT, audit_inputs, verify, write_run
from cos1.va2.representation import (
    validate_config,
    pooled,
    stft_map,
    harmonic_rows,
    prepare,
    segments,
)
from cos1.va2.sources import Source, read_excel, time_policy

C = json.loads(DEFAULT.read_bytes())
T = dict(
    fs=1000,
    window_seconds=4,
    short_dt=0.5,
    long_dt=1.5,
    phase_limit=0.25,
    large_fraction=0.01,
)


def test_xlsx_column_layout_and_labels(tmp_path):
    p = tmp_path / "хор.xlsx"
    # Strong correlation inside each column; the boundary is also continuous.
    x = np.sin(np.arange(512) * 0.035) + 0.0001 * np.arange(512)
    w = Workbook()
    sh = w.active
    sh.append(["Агрегат: внут.кол", "Единицы: м/с2"])
    sh.append(["Точка: test"])
    sh.append(["Длина выборки: 512 точек", "Период (мс): 10"])
    sh.append(["Выб1", "Выб2"])
    for row in x.reshape((256, 2), order="F"):
        sh.append(row.tolist())
    w.save(p)
    s = read_excel(p, {"class_name": "healthy", "recording_id": "example"})
    np.testing.assert_allclose(s.x, x, rtol=1e-14)
    assert s.meta["fs_in"] == 51200 and s.meta["class_name"] == "healthy"
    assert s.audit["header"]["Агрегат"] == "внут.кол"
    with pytest.raises(ValueError, match="checksum"):
        read_excel(p, {"sha256": "wrong"})


@pytest.mark.parametrize(
    "n,duration,status,reason",
    [
        (4000, 4, "accepted", "nominal_index_with_bounded_jitter"),
        (4001, 4, "accepted_with_trim", "right_endpoint_excluded"),
        (
            4300,
            4.3,
            "accepted_with_trim",
            "A_independently_documented_longer_uniform_record",
        ),
        (4300, None, "review_required", "duration_not_confirmed"),
        (4300, 4, "review_required", "duration_not_confirmed"),
    ],
)
def test_time_trim(n, duration, status, reason):
    q = time_policy(np.arange(n) / 1000, n, T, measured_duration=duration)
    assert (q["qc_status"], q["qc_reason"]) == (status, reason)
    if status.startswith("accepted"):
        assert q["selected_i1"] == 4000 and q["removed_samples"] == n - 4000


def test_bad_axes_and_verified_subinterval():
    q = time_policy(np.linspace(0, 4, 4300), 4300, T, measured_duration=4)
    assert q["qc_reason"].startswith("B_") and q["removed_samples"] is None
    t = np.arange(4000) / 1000
    t[1400:] += 0.003
    q = time_policy(t, len(t), T, measured_duration=4)
    assert (
        q["qc_reason"].startswith("C_")
        and q["long_dt"] == 1
        and q["longest_screened_s"] >= 2.5
    )
    t[1] = t[0]
    assert time_policy(t, len(t), T)["qc_status"] == "rejected"
    t[5] = np.nan
    assert time_policy(t, len(t), T)["qc_status"] == "rejected"


def test_dsp_record_and_anti_alias():
    fs = 64000
    t = np.arange(fs * 2) / fs
    x = (
        np.cos(2 * np.pi * 7200 * t)
        + np.cos(2 * np.pi * 1000 * t)
        + np.cos(2 * np.pi * 30000 * t)
    )
    y = dsp.change_rate(x, fs, 51200, "poly")
    assert len(y) == 102400
    a = amplitude_spectrum(y, 51200)[1]
    assert a[2 * 21200] < 0.025 and a[2 * 7200] == pytest.approx(1, abs=0.005)
    z = dsp.bandpass(y, 51200, [6000, 10000], 5)
    b = amplitude_spectrum(z, 51200)[1]
    assert b[2 * 1000] < 1e-4 and b[2 * 7200] > 0.98


@pytest.mark.parametrize("n", [4096, 4097])
def test_spectrum_even_odd_and_dc(n):
    k = n // 2 if n % 2 else 31
    x = 4 + 2.5 * np.cos(2 * np.pi * k * np.arange(n) / n)
    f, a = amplitude_spectrum(x, n, "boxcar")
    assert f[k] == k and a[k] == pytest.approx(2.5) and a[0] < 1e-12
    if n % 2 == 0:
        assert amplitude_spectrum((-1.0) ** np.arange(n), n, "boxcar")[1][
            -1
        ] == pytest.approx(1)


def test_am_envelope_full_record():
    fs = 51200
    t = np.arange(fs * 2) / fs
    x = (2 + 0.4 * np.cos(2 * np.pi * 77 * t)) * np.cos(2 * np.pi * 8000 * t)
    z = dsp.bandpass(x, fs, [6000, 10000], 5)
    e, _ = dsp.envelope(z, fs)
    f, a = amplitude_spectrum(e[10000:61200], fs)
    assert f[np.argmax(a)] == 77 and a[77] == pytest.approx(0.4, abs=0.002)


def test_group_max_and_partial_endpoint():
    f = np.arange(9.0)
    a = np.array([0, 5, 3, 8, 2, 1, 1, 0, 9])
    g, b = pooled(f, a, [0, 8], 4)
    np.testing.assert_equal(g, [1.5, 5.5, 8])
    np.testing.assert_equal(b, [8, 2, 9])
    with pytest.raises(ValueError):
        pooled(f, a, [0, 8], 1.3)


def test_stft_sinusoid_units_and_dimensions():
    fs = 51200
    x = 2 * np.cos(2 * np.pi * 8000 * np.arange(fs) / fs)
    s = C["stft"]
    f, t, a = stft_map(x, fs, s)
    assert a.shape == (81, 197) and f[0] == 6000 and f[-1] == 10000
    np.testing.assert_allclose([t[0], t[-1]], [0.01, 0.99])
    np.testing.assert_allclose(a[f == 8000], 2, atol=1e-10)
    _, _, b = stft_map(x, fs, dict(s, scale="peak_amplitude_squared", log_db=True))
    np.testing.assert_allclose(b[f == 8000], 20 * np.log10(2))


def test_config_class_extension():
    c = copy.deepcopy(C)
    c["classes"]["ball_fault"] = 3
    validate_config(c)
    c["classes"]["healthy"] = 3
    with pytest.raises(ValueError):
        validate_config(c)


def test_no_peak_and_nearest_significant():
    f = np.arange(401) / 4
    a = np.ones(len(f))
    a[79] = 4
    a[83] = 7
    rows = list(harmonic_rows(f, a, {"BPFO": 20.0, "BPFI": 31.0}, C["peak_rule"]))
    assert rows[0]["nearest_passing_hz"] == 19.75 and rows[0]["strongest_hz"] == 20.75
    assert rows[1]["nearest_passing_hz"] is None and not rows[1]["passes"]


def test_nyquist_guard_and_hold():
    m = {
        "fs_in": 12000,
        "qc_status": "accepted",
        "selected_i0": 0,
        "selected_i1": 12000,
    }
    s = Source(np.arange(12000), m, {})
    with pytest.raises(ValueError, match="Nyquist"):
        prepare(s, C)
    s.meta["qc_status"] = "review_required"
    with pytest.raises(ValueError, match="QC"):
        prepare(s, C)


@pytest.fixture(scope="module")
def real():
    root = os.environ.get("COS1_VA2_REAL_ROOT")
    if not root:
        pytest.skip("Set COS1_VA2_REAL_ROOT and COS1_QC_DIR for ten real files")
    return audit_inputs(DEFAULT, root, os.environ.get("COS1_QC_DIR"))


def test_real_qc_and_class_labels(real):
    c, p = real
    d = {s.meta["recording_id"]: s for _, s in p}
    for rid, corr in [("EX_H", 0.9839), ("EX_OR", 0.93364), ("EX_IR", 0.98356)]:
        s = d[rid]
        assert s.audit["column_lag1_corr"] == pytest.approx(corr, abs=1e-4)
        assert (
            s.x.shape == (65536,)
            and s.meta["fs_in"] == 51200
            and s.meta["raw_unit"] == "m/s²"
        )
    q = d["N15_M07_F10_KA22_18"].audit
    assert (
        q["short_dt"] == 29149
        and q["long_dt"] == 1
        and q["nominal_duration_s"] == pytest.approx(4.33071875)
    )
    for k in ["K002_18", "KA22_18", "KA04_1"]:
        assert d["N15_M07_F10_" + k].meta["qc_status"] == "review_required"
    assert d["N15_M07_F10_K001_1"].meta["removed_samples"] == 1


def test_real_alignment_four_views(real):
    c, p = real
    for _, s in p:
        if not s.meta["qc_status"].startswith("accepted"):
            continue
        bands = prepare(s, c)
        z = s.meta["source_dataset"] == "TeacherExcel"
        n = 1 if z else 5
        win = list(segments(s, bands, c))
        assert len(win) == n
        assert [m["start_sample"] for m, _, _ in win] == [38400 * i for i in range(n)]
        for m, axis, arr in win:
            np.testing.assert_allclose(
                arr["time_signals"] * m["z_std"] + m["z_mean"],
                bands[tuple(c["band"])]["filtered"][
                    m["start_sample"] : m["stop_sample"]
                ],
                atol=1e-13,
            )
            assert m["source_index_stop"] - m["source_index_start"] == m["fs_in"]
            assert np.isfinite(arr["spectrograms"]).all()
            assert (
                len(arr["fft_spectra"]) == 4001 and len(axis["envelope_spectra"]) == 801
            )
            f, a = amplitude_spectrum(arr["time_signals"], c["fs"])
            np.testing.assert_allclose(
                a[(f >= 6000) & (f <= 10000)], arr["fft_spectra"]
            )


def test_real_export(real, tmp_path):
    c, p = real
    # Full end-to-end CLI also tested separately. Exercise export and detect tampering.
    dest = tmp_path / "export"
    only = [i for i in p if i[1].meta["recording_id"] == "EX_IR"]
    write_run(dest, c, only)
    assert verify(dest)["time_signals"] == [1, 51200]
    with pytest.raises(FileExistsError):
        write_run(dest, c, only)
    frame = pd.read_csv(dest / "metadata.csv")
    frame.loc[0, "class_id"] = 0
    frame.to_csv(dest / "metadata.csv", index=False)
    with pytest.raises(ValueError, match="Metadata"):
        verify(dest, False)
