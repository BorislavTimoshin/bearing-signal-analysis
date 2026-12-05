import os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy import signal as sp
from cos1 import pilot_dsp as d
from cos1 import stage5_pilot as p


@pytest.mark.parametrize("kind", ["constant", "linear"])
def test_trend(kind):
    x = 2 + 5 * np.arange(128) / 128
    y = d.remove_trend(x, kind)
    assert abs(y.mean()) < 1e-12
    if kind == "linear":
        assert np.max(abs(y)) < 1e-12
    else:
        assert y.std() == pytest.approx(x.std())


@pytest.mark.parametrize("fs", [25600, 51200])
@pytest.mark.parametrize("method", ["fft", "poly"])
def test_resample_passband_alias(fs, method):
    t = np.arange(64000) / 64000
    high = fs / 2 + 5000
    x = np.cos(2 * np.pi * 8000 * t) + np.cos(2 * np.pi * high * t)
    y = d.change_rate(x, 64000, fs, method)
    assert len(y) == fs
    f, a = d.amplitude_spectrum(y, fs)
    assert f[a.argmax()] == 8000 and abs(a.max() - 1) < 0.01
    assert a[round(fs - high)] < 0.002


@pytest.mark.parametrize("band", [(500, 10000), (6000, 10000)])
def test_filter_envelope(band):
    fs = 51200
    t = np.arange(fs) / fs
    x = (1 + 0.3 * np.cos(2 * np.pi * 75 * t)) * np.cos(2 * np.pi * 8000 * t) + np.sin(
        2 * np.pi * 200 * t
    )
    w = d.bandpass(x, fs, band)
    env, (f, a) = d.envelope(w, fs)
    assert (
        np.min(env) >= 0
        and f[a.argmax()] == 75
        and a.max() == pytest.approx(0.3, abs=0.025)
    )
    assert d.amplitude_spectrum(w, fs)[1][200] < 0.001
    _, h = sp.freqz_sos(d.filter_sections(fs, band), worN=np.array(band), fs=fs)
    assert np.allclose(abs(h) ** 2, 0.5)


@pytest.mark.parametrize(
    "n,width,ov,count",
    [(3, 4, 0.5, 0), (4, 4, 0.5, 1), (10, 4, 0, 2), (10, 4, 0.5, 4), (11, 4, 0.5, 4)],
)
def test_windows(n, width, ov, count):
    starts, a = d.windows(np.arange(n), width, ov)
    assert a.shape == (count, width)
    for i, w in zip(starts, a, strict=True):
        np.testing.assert_array_equal(w, np.arange(i, i + width))
    with pytest.raises(ValueError):
        d.windows(np.arange(n), width, 1)


def test_z_and_roundtrip(tmp_path):
    z, par = d.zscore(np.array([1.0, 2.0, 3.0, 7.0]))
    assert abs(z.mean()) < 1e-12 and z.std() == pytest.approx(1)
    np.testing.assert_allclose(z * par.scale + par.offset, [1, 2, 3, 7])
    sets = [z.reshape(1, 4), (-z).reshape(1, 4)]
    p.save_segments(
        tmp_path,
        sets,
        [
            dict(sample_row=i, label=k)
            for i, k in enumerate(["Healthy", "Outer Race Fault"])
        ],
    )
    idx = pd.read_csv(tmp_path / "segments.csv")
    assert idx.label.tolist() == ["Healthy", "Outer Race Fault"]
    np.testing.assert_allclose(
        np.load(tmp_path / "segments.npy"), np.concatenate(sets), rtol=1e-6
    )


def test_scope_and_mismatch(tmp_path):
    with pytest.raises(ValueError):
        p.load_record("N15_M07_F10_KA22_18", {}, None, None)
    (tmp_path / "recordings.csv").write_text("wrong")
    with pytest.raises(ValueError, match="QC evidence"):
        p.settings(root=tmp_path, qc_dir=tmp_path)


@pytest.mark.parametrize("rid", sorted(p.IDS))
def test_pilot_provenance(rid):
    if not os.getenv("COS1_QC_DIR") or not os.getenv("COS1_DATA_ROOT"):
        pytest.skip("Set COS1_QC_DIR and COS1_DATA_ROOT for original-MAT regressions")
    cfg, root, qc = p.settings()
    x, m = p.load_record(rid, cfg, root, qc)
    assert len(x) == 256000 and m["file"] == rid + ".mat"
    assert m["label_id"] == int("_KA" in rid)
    assert m["max_phase_samples"] < 0.25 and Path(m["file"]).stem == rid
