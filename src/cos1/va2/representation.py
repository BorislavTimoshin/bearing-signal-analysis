"""DSP is shared with V-A; here only frequency pooling, STFT and aligned views are new."""

import numpy as np
from scipy import signal as sp
from .. import pilot_dsp as dsp
from ..spectrum import amplitude_spectrum

RESERVED = {"healthy": 0, "outer_race": 1, "inner_race": 2}


def validate_config(c):
    ids = c["classes"]
    if (
        any(ids.get(k) != v for k, v in RESERVED.items())
        or len(set(ids.values())) != len(ids)
        or any(type(v) is not int or v < 0 for v in ids.values())
    ):
        raise ValueError("Class IDs must be unique; existing IDs are immutable")
    rec = c["records"]
    if len(set(r["recording_id"] for r in rec)) != len(rec) or any(
        r["class_name"] not in ids for r in rec
    ):
        raise ValueError("Unknown class or duplicate recording ID")
    fs = c["fs"]
    if (
        int(fs) != fs
        or fs <= 0
        or c["normalization"] != "individual_z_full_filtered_record"
        or c["fft_window"] not in ("hann", "boxcar")
        or c["order"] < 1
        or c["band"] not in c["comparison_bands"]
    ):
        raise ValueError("Unsupported processing configuration")
    for lo, hi in c["comparison_bands"]:
        if not 0 < lo < hi < fs / 2:
            raise ValueError("Invalid band")
    for lo, hi in [c["fft_range_hz"], c["env_range_hz"], c["stft"]["range_hz"]]:
        if not 0 <= lo < hi <= fs / 2:
            raise ValueError("Invalid spectral range")
    s = c["stft"]
    if not (0 <= s["noverlap"] < s["nperseg"] <= fs * c["segment_seconds"]) or s[
        "scale"
    ] not in ("amplitude", "peak_amplitude_squared"):
        raise ValueError("Invalid STFT configuration")
    size = fs * c["segment_seconds"]
    if (
        size < 4
        or int(size) != size
        or not 0 <= c["overlap"] < 1
        or not float(size * (1 - c["overlap"])).is_integer()
    ):
        raise ValueError("Invalid segment size/hop")
    df = fs / size
    if not c["group_widths_hz"] or not all(
        v >= df and np.isclose(v / df, round(v / df)) for v in c["group_widths_hz"]
    ):
        raise ValueError(
            "Group width must be an integer multiple of native bin spacing"
        )


def prepare(src, c):
    m = src.meta
    if not m["qc_status"].startswith("accepted"):
        raise ValueError("Source held by QC")
    fs = c["fs"]
    x = src.x[m["selected_i0"] : m["selected_i1"]]
    if any(b[1] >= min(m["fs_in"], fs) / 2 for b in c["comparison_bands"]):
        raise ValueError("Band exceeds measured source bandwidth/Nyquist")
    v = dsp.remove_trend(x, c["detrend"])
    v = v if fs == m["fs_in"] else dsp.change_rate(v, m["fs_in"], fs, "poly")
    out = {}
    for b in c["comparison_bands"]:
        key = tuple(b)
        filt = dsp.bandpass(v, fs, key, c["order"])
        env, (f, amp) = dsp.envelope(filt, fs)
        out[key] = dict(filtered=filt, env=env, f=f, env_a=amp)
    return out


def pooled(f, a, span, width):
    """Maximum of contiguous peak-amplitude bins; retains final partial group."""
    df = f[1] - f[0]
    q = round(width / df)
    if q < 1 or not np.isclose(width, q * df) or a.shape != f.shape:
        raise ValueError("Incompatible width or shape")
    mask = (f >= span[0]) & (f <= span[1])
    ff, aa = f[mask], a[mask]
    if not len(ff):
        raise ValueError("Empty spectral range")
    starts = np.arange(0, len(ff), q)
    stops = np.minimum(starts + q - 1, len(ff) - 1)
    return (ff[starts] + ff[stops]) / 2, np.maximum.reduceat(aa, starts)


def stft_map(x, fs, s):
    n = s["nperseg"]
    f, t, z = sp.stft(
        x,
        fs,
        window=s["window"],
        nperseg=n,
        noverlap=s["noverlap"],
        nfft=n,
        boundary=None,
        padded=False,
        detrend=False,
        return_onesided=True,
        scaling="spectrum",
    )
    a = abs(z)
    a[1 : (-1 if n % 2 == 0 else None)] *= 2
    keep = (f >= s["range_hz"][0]) & (f <= s["range_hz"][1])
    if not keep.any():
        raise ValueError("Empty STFT range")
    a = a[keep]
    if s["scale"] == "peak_amplitude_squared":
        a = a * a
    if s["log_db"]:
        a = (10 if s["scale"] == "peak_amplitude_squared" else 20) * np.log10(
            np.maximum(a, 1e-30)
        )
    return f[keep], t, a


def segments(src, bands, c):
    m = src.meta
    fs = c["fs"]
    band = bands[tuple(c["band"])]
    z, p = dsp.zscore(band["filtered"])
    starts, ws = dsp.windows(z, round(fs * c["segment_seconds"]), c["overlap"])
    for start, w in zip(starts, ws):
        i = int(start)
        j = i + len(w)
        # Demodulate in source units before normalization, on the full record.
        e = band["env"][i:j] / p.scale
        axes = {}
        values = {"time_signals": w}
        for tag, x, span in [
            ("fft", w, c["fft_range_hz"]),
            ("envelope", e, c["env_range_hz"]),
        ]:
            f, a = amplitude_spectrum(x, fs, c["fft_window"])
            native = f[1] - f[0]
            key = tag + "_spectra"
            axes[key], values[key] = pooled(f, a, span, native)
            for width in c["group_widths_hz"]:
                if not np.isclose(width, native):
                    k = key + f"_{width:g}Hz"
                    axes[k], values[k] = pooled(f, a, span, width)
        if c["stft"]["enabled"]:
            axes["stft_hz"], axes["stft_seconds"], values["spectrograms"] = stft_map(
                w, fs, c["stft"]
            )
        meta = dict(
            m,
            segment_id=f"{m['source_dataset']}__{m['recording_id']}__{i:08d}",
            group_id=(
                f"Paderborn:{m['bearing_id']}"
                if m["source_dataset"] == "Paderborn"
                else f"record:{m['recording_id']}"
            ),
            class_id=c["classes"][m["class_name"]],
            fs_out=fs,
            start_sample=i,
            stop_sample=j,
            start_s=i / fs,
            stop_s=j / fs,
            source_index_start=m["selected_i0"] + i * m["fs_in"] / fs,
            source_index_stop=m["selected_i0"] + j * m["fs_in"] / fs,
            source_index_basis="nominal half-open",
            time_scale="dimensionless",
            z_mean=p.offset,
            z_std=p.scale,
            filtered_rms=float(np.mean(band["filtered"] ** 2) ** 0.5),
            resampling="identity" if fs == m["fs_in"] else "poly_kaiser5_constant_pad",
            band_low_hz=c["band"][0],
            band_high_hz=c["band"][1],
            processing_version=c["version"],
            touches_record_edge=(i == 0 or j == len(z)),
            tail_samples=int(len(z) - starts[-1] - len(w)),
        )
        yield meta, axes, values


def harmonic_rows(f, a, targets, rule):
    """Strongest local peak for V-A parity; closest passing predeclared contrast for detection."""
    peaks = sp.find_peaks(a)[0]
    for tag in ("BPFO", "BPFI"):
        for h in (1, 2, 3):
            expected = targets[tag] * h
            dist = abs(f - expected)
            near = rule["search_hz"]
            med = float(
                np.median(a[(dist > near) & (dist <= rule["background_half_width_hz"])])
            )
            ps = peaks[dist[peaks] <= near]
            chosen = ps[a[ps] >= med * rule["ratio_threshold"]] if med > 0 else []

            def describe(ix):
                return (
                    float(f[ix]),
                    float(a[ix]),
                    float(a[ix] / med) if med > 0 else None,
                )

            strongest = (
                describe(ps[np.argmax(a[ps])]) if len(ps) else (None, None, None)
            )
            found = (
                describe(min(chosen, key=lambda j: (dist[j], -a[j])))
                if len(chosen)
                else (None, None, None)
            )
            yield dict(
                feature=tag,
                harmonic=h,
                expected_hz=expected,
                df_hz=float(f[1] - f[0]),
                background=med,
                nearest_passing_hz=found[0],
                peak_amp=found[1],
                ratio=found[2],
                ratio_db=float(20 * np.log10(found[2])) if found[2] else None,
                passes=bool(len(chosen)),
                strongest_hz=strongest[0],
                strongest_amp=strongest[1],
                strongest_ratio=strongest[2],
            )
