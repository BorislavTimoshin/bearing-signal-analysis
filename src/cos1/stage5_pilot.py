"""Only four allowlisted MATs from the pinned full QC run. python -m cos1.stage5_pilot"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
from scipy import signal as sp
from scipy.io import loadmat
from . import pilot_dsp as dsp
from .paderborn_io import sha256
from .paderborn_qc import inspect_mat
from .spectrum import amplitude_spectrum

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT = PROJECT / "configs/stage5/paderborn_pilot.json"
IDS = {"N15_M07_F10_" + s for s in ("K001_1", "K003_1", "KA04_5", "KA22_1")}
QC_OK = "nonuniform_without_gross_intervals"


def settings(config=DEFAULT, root=None, qc_dir=None):
    cfg = json.loads(Path(config).read_bytes())
    value = root or os.environ.get("COS1_DATA_ROOT")
    if not value:
        raise ValueError("Set COS1_DATA_ROOT to the Paderborn store")
    root = Path(value).resolve()
    qc = Path(qc_dir or os.environ.get("COS1_QC_DIR") or root / "runs" / cfg["qc_run"])
    if sha256(qc / "recordings.csv") != cfg["qc_csv_sha256"]:
        raise ValueError("Unexpected QC evidence; use the approved full run")
    if sha256(qc / "config_snapshot.json") != cfg["qc_snapshot_sha256"]:
        raise ValueError("Unexpected QC configuration")
    if len(cfg["ids"]) != 4 or set(cfg["ids"]) != IDS:
        raise ValueError("V-A scope is fixed to four selected physical bearings")
    return cfg, root, qc


def load_record(rid, cfg, root, qc):
    if rid not in IDS:
        raise ValueError("Outside V-A pilot")
    tab = pd.read_csv(qc / "recordings.csv").set_index("recording_id")
    row = tab.loc[rid]
    if (
        row.timing_review_class != QC_OK
        or row.archive_link_status != "matches_extraction_manifest"
        or row.max_abs_nominal_phase_samples > cfg["phase_limit_samples"]
    ):
        raise ValueError("Time model not supported by QC")
    files = list((root / "raw").rglob(rid + ".mat"))
    if len(files) != 1 or sha256(files[0]) != row.file_sha256:
        raise ValueError("Missing, ambiguous or changed MAT: " + rid)
    ch, values = inspect_mat(
        files[0], json.loads((qc / "config_snapshot.json").read_bytes())
    )
    vib = next(c for c in ch if c["name"] == "vibration_1")
    if (
        vib["axis_raster"] != "HostService"
        or vib["time_unit_status"] != "inferred_seconds"
        or vib["nonfinite_samples"]
        or vib["short_dt"]["interval_count"]
        or vib["long_dt"]["interval_count"]
        or vib["max_abs_nominal_phase_samples"] > cfg["phase_limit_samples"]
        or not np.isclose(vib["fs_span_hz"], row.fs_span_hz, rtol=1e-9)
    ):
        raise ValueError("Fresh MAT check failed")
    n = cfg["source_hz"] * 4
    if len(values) not in (n, n + 1):
        raise ValueError("Not a four-second index window")
    mat = loadmat(files[0], simplify_cells=True)[rid]
    speed = next(y["Data"] for y in mat["Y"] if y["Name"] == "speed")
    meta = dict(
        recording_id=rid,
        dataset="Paderborn",
        bearing_id=row.bearing_id,
        mode=row["mode"],
        label={"Healthy": "Healthy", "OR": "Outer Race Fault"}[row.label],
        label_id={"Healthy": 0, "OR": 1}[row.label],
        file=files[0].name,
        file_sha256=row.file_sha256,
        channel="vibration_1",
        raw_unit="unknown",
        qc_status=row.status,
        qc_timing=row.timing_review_class,
        qc_uniform_dsp=row.uniform_dsp_status,
        fs_in=cfg["source_hz"],
        n_original=len(values),
        n_used=n,
        native_span_s=vib["span_s"],
        t0_native_s=vib["t0_s"],
        max_phase_samples=vib["max_abs_nominal_phase_samples"],
        fs_span_hz=vib["fs_span_hz"],
        speed_median_native=float(np.median(speed)),
        speed_min_native=float(speed.min()),
        speed_max_native=float(speed.max()),
        nominal_rpm=1500,
        torque_Nm_nominal=0.7,
        radial_N_nominal=1000,
        fs_model="pilot_nominal_index",
        source_mean=values.mean(),
        source_std=values.std(),
        source_abs_peak=np.max(np.abs(values)),
    )
    return values[:n], meta


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def compute(x, meta, cfg):
    f0, fs = cfg["source_hz"], cfg["fs"]
    tables = {}
    trends = {k: dsp.remove_trend(x, k) for k in ("none", "constant", "linear")}
    t = np.arange(len(x)) / f0
    tables["detrend"] = [
        dict(
            kind=k,
            mean=v.mean(),
            std=v.std(),
            slope_per_s=np.polyfit(t, v, 1)[0],
            energy_0_10=dsp.band_energy(v, f0, 0, 10),
            energy_quarter_10=dsp.band_energy(v, f0, 0.25, 10),
            removed_rms=rms(x - v),
        )
        for k, v in trends.items()
    ]
    sig = trends[cfg["base_detrend"]]
    rates = {
        (f, m): dsp.change_rate(sig, f0, f, m)
        for f in cfg["rates"]
        for m in ("fft", "poly")
    }

    def maskspec(v, hz):
        return amplitude_spectrum(v, hz)[1][2000:40001]  # 500..10000 Hz at df=.25

    a = maskspec(sig, f0)
    tables["rates"] = [
        dict(
            fs=f0,
            method="original_index",
            n=len(sig),
            duration_s=len(sig) / f0,
            spectral_relative_l2=0,
            common_band_ms=dsp.band_energy(sig, f0, 500, 10000),
        )
    ]
    for (f, m), v in rates.items():
        delta = v - rates[f, "poly" if m == "fft" else "fft"]
        edge = int(f * 0.01)
        tables["rates"].append(
            dict(
                fs=f,
                method=m,
                n=len(v),
                duration_s=len(v) / f,
                spectral_relative_l2=np.linalg.norm(maskspec(v, f) - a)
                / np.linalg.norm(a),
                common_band_ms=dsp.band_energy(v, f, 500, 10000),
                fft_poly_rms_edge=rms(np.r_[delta[:edge], delta[-edge:]]),
                fft_poly_rms_interior=rms(delta[edge:-edge]),
            )
        )
    v = rates[fs, cfg["base_method"]]
    bands = {tuple(b): dsp.bandpass(v, fs, b, cfg["order"]) for b in cfg["bands"]}
    targets = (
        dsp.kin(meta["speed_median_native"] / 60, cfg["geometry"][meta["bearing_id"]])
        if meta["bearing_id"] in cfg["geometry"]
        else {}
    )
    tables["kinematics"] = [
        dict(feature=k, expected_hz=value) for k, value in targets.items()
    ]
    tables["filters"], tables["peaks"] = [], []
    envelopes = {}
    for rate, method in rates:
        for b in cfg["bands"]:
            band = tuple(b)
            current = rates[rate, method]
            w = (
                bands[band]
                if rate == fs and method == cfg["base_method"]
                else dsp.bandpass(current, rate, b, cfg["order"])
            )
            env, (freq, amp) = dsp.envelope(w, rate)
            if rate == fs and method == cfg["base_method"]:
                envelopes[band] = (env, freq, amp)
            inside = dsp.band_energy(w, rate, *b)
            out = max(np.mean(w * w) - inside, 0)
            before = np.mean(current**2) - dsp.band_energy(current, rate, *b)
            alt = sp.sosfiltfilt(
                dsp.filter_sections(rate, b, cfg["order"]), current, padtype="even"
            )
            pad_edge = int(0.01 * rate)
            diff = w - alt
            tables["filters"].append(
                dict(
                    fs=rate,
                    method=method,
                    low=b[0],
                    high=b[1],
                    rms=rms(w),
                    pad_delta_rms_edge=rms(np.r_[diff[:pad_edge], diff[-pad_edge:]]),
                    pad_delta_rms_interior=rms(diff[pad_edge:-pad_edge]),
                    inside_ms=inside,
                    outside_ms=out,
                    outside_before_ms=before,
                    outside_db=10 * np.log10(out / before),
                )
            )
            # Restrict the search interval before finding local maxima; frequencies resolved on 4 s.
            cut = freq <= 800
            peak_idx = sp.find_peaks(amp[cut])[0]
            idx = peak_idx[freq[peak_idx] >= 5]
            top = idx[np.argmax(amp[idx])]
            for tag, theory in [("dominant_5_800", None)] + [
                (k + "x" + str(h), n * h)
                for k, n in targets.items()
                for h in (1, 2, 3)
                if k == "BPFO" or h == 1
            ]:
                peak, height, contrast = (
                    (freq[top], amp[top], np.nan)
                    if theory is None
                    else dsp.peak_near(freq[cut], amp[cut], theory)
                )
                tables["peaks"].append(
                    dict(
                        fs=rate,
                        method=method,
                        low=b[0],
                        high=b[1],
                        feature=tag,
                        predicted_hz=theory,
                        peak_hz=peak,
                        amplitude=height,
                        peak_to_local_median=contrast,
                        error_hz=peak - theory if theory else np.nan,
                    )
                )
    filtered = bands[tuple(cfg["band"])]
    z, p = dsp.zscore(filtered)
    tables["z"] = [
        dict(
            filtered_mean=p.offset,
            filtered_std=p.scale,
            filtered_rms=rms(filtered),
            filtered_peak=np.max(abs(filtered)),
            z_mean=z.mean(),
            z_std=z.std(),
            z_peak=np.max(abs(z)),
            z_spectrum_rel_error=np.linalg.norm(
                maskspec(z, fs) * p.scale - maskspec(filtered, fs)
            )
            / np.linalg.norm(maskspec(filtered, fs)),
        )
    ]
    tables["windows"] = []
    for size in sorted({cfg["window_size"], 4096}):
        for ov in sorted({0.0, 0.5, cfg["overlap_ratio"]}):
            starts, view = dsp.windows(z, size, ov)
            hop = int(size * (1 - ov))
            if not len(starts):
                raise ValueError("Configured window is longer than the pilot recording")
            local = np.array([dsp.zscore(zz)[0] for zz in view])
            tables["windows"].append(
                dict(
                    size=size,
                    overlap=ov,
                    hop=hop,
                    count=len(view),
                    duration_s=size / fs,
                    df_hz=fs / size,
                    tail=len(z) - starts[-1] - size,
                    bytes_float32=view.size * 4,
                    record_z_std_p05=np.quantile(view.std(axis=1), 0.05),
                    record_z_std_p95=np.quantile(view.std(axis=1), 0.95),
                    local_z_std_maxerr=max(abs(local.std(axis=1) - 1)),
                    local_z_mean_maxabs=max(abs(local.mean(axis=1))),
                )
            )
    return dict(
        trends=trends,
        rates=rates,
        bands=bands,
        envelopes=envelopes,
        z=z,
        params=p,
        tables=tables,
        targets=targets,
    )


def save_segments(out, sets, rows):
    a = np.concatenate(sets, axis=0).astype("<f4")
    if not np.isfinite(a).all() or len(a) != len(rows):
        raise ValueError("Segment manifest mismatch")
    np.save(out / "segments.npy", a, allow_pickle=False)
    pd.DataFrame(rows).to_csv(out / "segments.csv", index=False)
    loaded = np.load(out / "segments.npy", allow_pickle=False)
    idx = pd.read_csv(out / "segments.csv")
    if not np.array_equal(loaded, a) or idx.sample_row.tolist() != list(range(len(a))):
        raise ValueError("Round-trip failed")


def run(config=DEFAULT, root=None, qc_dir=None, output_parent=None):
    from .pilot_figures import plots, responses, comparison

    cfg, root, qc = settings(config, root, qc_dir)
    out = Path(output_parent or root / "runs_va") / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_bytes(Path(config).read_bytes())
    sets, rows, tab, overview = [], [], {}, {}
    responses(cfg, out)
    for rid in cfg["ids"]:
        x, meta = load_record(rid, cfg, root, qc)
        d = compute(x, meta, cfg)
        plots(out, rid, cfg, d)
        overview[rid] = {
            band: (f[f <= 300], amp[f <= 300])
            for band, (_, f, amp) in d["envelopes"].items()
        }
        tab.setdefault("records", []).append(meta)
        for key, data in d["tables"].items():
            tab.setdefault(key, []).extend(dict(recording_id=rid, **r) for r in data)
        size = cfg["window_size"]
        starts, view = dsp.windows(d["z"], size, cfg["overlap_ratio"])
        sets.append(view)
        for start in starts:
            rows.append(
                dict(
                    **meta,
                    sample_row=len(rows),
                    fs=cfg["fs"],
                    start=int(start),
                    stop=int(start + size),
                    start_s=start / cfg["fs"],
                    stop_s=(start + size) / cfg["fs"],
                    version=cfg["version"],
                    run=out.name,
                    qc_run=cfg["qc_run"],
                    config_sha256=sha256(Path(config)),
                    detrend=cfg["base_detrend"],
                    resample=cfg["base_method"],
                    band_hz=str(cfg["band"]),
                    order=cfg["order"],
                    filter_mode="sosfiltfilt",
                    normalization="individual_z_record",
                    offset=d["params"].offset,
                    scale=d["params"].scale,
                )
            )
    comparison(out, overview)
    save_segments(out, sets, rows)
    for k, data in tab.items():
        pd.DataFrame(data).to_csv(out / (k + ".csv"), index=False)
    manifest = dict(
        python=platform.python_version(),
        scipy=scipy.__version__,
        numpy=np.__version__,
        qc_sha256=cfg["qc_csv_sha256"],
        time_policy="4s half-open nominal grid; possible endpoint excluded only in derived view",
        code={
            f.name: sha256(f)
            for n in (
                "pilot_dsp",
                "pilot_figures",
                "stage5_pilot",
                "spectrum",
                "normalization",
                "resampling",
                "paderborn_qc",
                "time_grid",
            )
            if (f := Path(__file__).with_name(n + ".py")).is_file()
        },
        sha256={p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", default=DEFAULT)
    cli.add_argument("--data-root")
    cli.add_argument("--qc-dir")
    args = cli.parse_args()
    print(run(args.config, args.data_root, args.qc_dir))
