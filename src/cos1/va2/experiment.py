"""Reproducible, non-overwriting V-A2 export. python -m cos1.va2.experiment --help"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile

import numpy as np
import pandas as pd
import scipy
from scipy import signal as sp
from ..paderborn_io import sha256
from ..paderborn_qc import array_hash
from .. import pilot_dsp as dsp
from .sources import qc_evidence, read_excel, read_paderborn
from .representation import validate_config, prepare, segments, harmonic_rows

DEFAULT = Path(__file__).resolve().parents[3] / "configs/stage5/va2.json"
ADAPTERS = {}


def _excel(root, item, c, ev):
    return read_excel(root / "excel" / item["file"], item, c["excel_order"])


def _paderborn(root, item, c, ev):
    name = item["recording_id"] + ".mat"
    hits = list((root / "raw").rglob(name))
    if len(hits) != 1:
        raise ValueError(
            f"Need exactly one raw/{name} (nested folders OK), found {len(hits)}"
        )
    return read_paderborn(hits[0], item, c["paderborn"], ev)


ADAPTERS.update(teacher_excel=_excel, paderborn=_paderborn)


def audit_inputs(config, root, qc=None):
    c = json.loads(Path(config).read_bytes())
    validate_config(c)
    root = Path(root)
    ev = (
        qc_evidence(qc or root / "runs" / c["paderborn"]["qc_run"], c["paderborn"])
        if any(r["adapter"] == "paderborn" for r in c["records"])
        else None
    )
    return c, [(r, ADAPTERS[r["adapter"]](root, r, c, ev)) for r in c["records"]]


def dump(path, data):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)

    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=convert)
        + "\n",
        encoding="utf-8",
    )


def csv(out, name, rows):
    pd.DataFrame(rows).to_csv(
        out / name,
        index=False,
        encoding="utf-8-sig",
        float_format="%.16g",
        na_rep="unknown",
    )


def row_hash(xs):
    h = hashlib.sha256()
    for key in sorted(xs):
        a = np.ascontiguousarray(xs[key], dtype="<f4")
        h.update(key.encode() + b"\0")
        h.update(a.tobytes())
    return h.hexdigest()


def verify(out, check_hashes=True):
    out = Path(out)
    m = pd.read_csv(out / "metadata.csv", keep_default_na=False)
    c = json.loads((out / "config.json").read_bytes())
    idx = np.load(out / "segment_ids.npy", allow_pickle=False)
    if not (
        len(m) > 0
        and m.segment_id.is_unique
        and list(m.segment_id) == list(idx)
        and list(m.row_index) == list(range(len(m)))
    ):
        raise ValueError("Segment-row identity mismatch")
    schema = json.loads((out / "schema.json").read_bytes())
    arr = {
        k: np.load(out / (k + ".npy"), allow_pickle=False, mmap_mode="r")
        for k in schema["arrays"]
    }
    with np.load(out / "frequency_axes.npz", allow_pickle=False) as axes:
        for k, a in arr.items():
            shape = list(a.shape)
            if (
                shape != schema["arrays"][k]
                or shape[0] != len(m)
                or a.dtype != np.float32
                or not np.isfinite(a).all()
            ):
                raise ValueError("Invalid array " + k)
            if k not in ("time_signals", "spectrograms") and len(axes[k]) != shape[1]:
                raise ValueError("Frequency shape mismatch")
        if any(np.any(np.diff(axes[k]) <= 0) for k in axes.files):
            raise ValueError("Non-monotone axis")
        if "spectrograms" in arr and arr["spectrograms"].shape[1:] != (
            len(axes["stft_hz"]),
            len(axes["stft_seconds"]),
        ):
            raise ValueError("STFT axes mismatch")
    sources = json.loads((out / "audit.json").read_bytes())
    excel_ids = {
        r for r, x in sources.items() if x["meta"]["source_dataset"] == "TeacherExcel"
    }
    if excel_ids:
        with np.load(out / "excel_reconstructed.npz", allow_pickle=False) as raw:
            if set(raw.files) != excel_ids or any(
                array_hash(raw[r]) != sources[r]["audit"]["sample_sha256"]
                for r in excel_ids
            ):
                raise ValueError("Reconstructed Excel time series mismatch")
    for i, r in m.iterrows():
        a = sources[r.recording_id]["meta"]
        if (
            row_hash({k: v[i] for k, v in arr.items()}) != r.row_sha256
            or c["classes"][r.class_name] != r.class_id
            or a["file_sha256"] != r.file_sha256
            or not a["qc_status"].startswith("accepted")
            or a["class_name"] != r.class_name
            or r.stop_sample - r.start_sample != arr["time_signals"].shape[1]
            or not np.isclose(r.stop_s - r.start_s, c["segment_seconds"])
        ):
            raise ValueError("Metadata/array mismatch: " + r.segment_id)
    if check_hashes:
        for line in (out / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            digest, rel = line.split("  ", 1)
            if sha256(out / rel) != digest:
                raise ValueError("Checksum mismatch: " + rel)
    return {k: list(a.shape) for k, a in arr.items()}


def parity(peaks, previous):
    ref = pd.read_csv(previous)
    # Compare both bands for BPFO h=1..3 and BPFI h=1; V-A did not compute BPFI h=2,3.
    now = pd.DataFrame(peaks)
    out = []
    for _, r in now.iterrows():
        old = ref.loc[
            (ref.recording_id == r.recording_id)
            & (ref.fs == r.fs)
            & (ref.method == "poly")
            & (ref.low == r.low)
            & (ref.high == r.high)
            & (ref.feature == f"{r.feature}x{r.harmonic}")
        ]
        if old.empty:
            continue
        if len(old) != 1:
            raise ValueError("Duplicate reference peak")
        o = old.iloc[0]
        if not np.allclose(
            [r.strongest_hz, r.strongest_amp, r.strongest_ratio],
            [o.peak_hz, o.amplitude, o.peak_to_local_median],
            rtol=1e-8,
            atol=1e-12,
            equal_nan=True,
        ):
            raise ValueError("V-A numerical mismatch: " + str(r.recording_id))
        out.append(
            dict(
                recording_id=r.recording_id,
                low=r.low,
                feature=o.feature,
                delta_hz=r.strongest_hz - o.peak_hz,
                delta_amp=r.strongest_amp - o.amplitude,
                delta_ratio=r.strongest_ratio - o.peak_to_local_median,
            )
        )
    if not out:
        raise ValueError("No matching V-A evidence")
    return out


def _write(out, c, pairs, previous=None):
    from .figures import band_plot, summary_plots

    rows, buf, axes, peaks, tops, summary, empirical = [], {}, {}, [], [], [], {}
    freqout = {}
    fig = out / "figures"
    fig.mkdir()
    dump(out / "config.json", c)
    audit = {
        s.meta["recording_id"]: {
            "meta": s.meta,
            "audit": s.audit,
            "pilot_requested": r["pilot"],
        }
        for r, s in pairs
    }
    dump(out / "audit.json", audit)
    original_excel = {
        s.meta["recording_id"]: s.x
        for _, s in pairs
        if s.meta["source_dataset"] == "TeacherExcel"
    }
    if original_excel:
        np.savez_compressed(out / "excel_reconstructed.npz", **original_excel)
    inputs = []
    for item, s in pairs:
        m = s.meta
        included = item["pilot"] and m["qc_status"].startswith("accepted")
        inputs.append(dict(m, included=bool(included)))
        if not included:
            continue
        rid = m["recording_id"]
        bands = prepare(s, c)
        good_geo = (
            c["paderborn"]["geometry"].get(m["bearing_id"])
            if m["source_dataset"] == "Paderborn"
            else None
        )
        targets = dsp.kin(m["rpm"] / 60, good_geo) if good_geo else None
        band_plot(fig, s, bands, c, targets)
        empirical[rid] = bands[tuple(c["band"])]
        for (lo, hi), b in bands.items():
            f, a = b["f"], b["env_a"]
            head = dict(
                recording_id=rid,
                class_name=m["class_name"],
                raw_unit=m["raw_unit"],
                low=lo,
                high=hi,
                fs=c["fs"],
            )
            sel = f <= c["env_range_hz"][1]
            freqout[f"{rid}__{lo}_{hi}__freq_hz"] = f[sel]
            freqout[f"{rid}__{lo}_{hi}__amplitude"] = a[sel]
            summary.append(
                dict(
                    head,
                    record_seconds=len(b["env"]) / c["fs"],
                    df_hz=f[1] - f[0],
                    filtered_rms=np.mean(b["filtered"] ** 2) ** 0.5,
                    filtered_std=b["filtered"].std(),
                )
            )
            ix = sp.find_peaks(a)[0]
            ix = ix[(f[ix] >= 5) & (f[ix] <= min(800, c["env_range_hz"][1]))]
            for rank, k in enumerate(ix[np.argsort(-a[ix])][:5], 1):
                dist = abs(f - f[k])
                bg = np.median(a[(dist > 1.5) & (dist <= 6)])
                tops.append(
                    dict(
                        head,
                        rank=rank,
                        hz=f[k],
                        amplitude=a[k],
                        background=bg,
                        ratio=a[k] / bg if bg > 0 else None,
                    )
                )
            if targets:
                peaks.extend(
                    dict(head, **p)
                    for p in harmonic_rows(f, a, targets, c["peak_rule"])
                )
        for meta, ax, val in segments(s, bands, c):
            if axes and (
                set(axes) != set(ax)
                or any(not np.array_equal(axes[k], v) for k, v in ax.items())
            ):
                raise ValueError("Inconsistent frequency axes")
            axes = ax
            for k, v in val.items():
                buf.setdefault(k, []).append(v.astype("<f4"))
            rows.append(dict(row_index=len(rows), **meta, row_sha256=row_hash(val)))
    if not rows:
        raise ValueError("No eligible full windows")
    for k, v in buf.items():
        np.save(out / (k + ".npy"), np.stack(v), allow_pickle=False)
    np.save(
        out / "segment_ids.npy",
        np.array([r["segment_id"] for r in rows]),
        allow_pickle=False,
    )
    np.savez(out / "frequency_axes.npz", **axes)
    np.savez_compressed(out / "record_envelope_spectra.npz", **freqout)
    csv(out, "inventory.csv", inputs)
    csv(out, "metadata.csv", rows)
    csv(out, "harmonics.csv", peaks)
    csv(out, "empirical_peaks.csv", tops)
    csv(out, "band_stats.csv", summary)
    if previous:
        matches = parity(peaks, previous)
        csv(out, "va_parity.csv", matches)
    dump(
        out / "schema.json",
        dict(
            version=c["version"],
            arrays={k: [len(v), *v[0].shape] for k, v in buf.items()},
            row_key="segment_ids.npy = metadata.csv:segment_id; row_index zero based",
            source_hash="SHA-256 original binary",
            bounds="half-open",
            axes="frequency_axes.npz; same key as each spectrum; STFT stft_hz, stft_seconds",
            fft="amplitude of per-segment demeaned full-record z, coherent gain corrected",
            envelope="amplitude of demeaned window of full-record abs(hilbert(filtered))/z_std",
            pooling="maximum of consecutive native peak-amplitude bins; last partial kept",
            stft="STFT of full-record z sliced to segment; no boundary extension, no time padding",
            raw_units="TeacherExcel m/s² per headers; Paderborn unknown",
            export_dtype="float32",
        ),
    )
    dump(
        out / "run.json",
        dict(
            python=platform.python_version(),
            scipy=scipy.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
            va_peaks_sha256=sha256(previous) if previous else None,
            code_sha256={
                p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))
            },
            legacy_dsp_sha256={
                name: sha256(Path(__file__).parent.parent / name)
                for name in [
                    "pilot_dsp.py",
                    "spectrum.py",
                    "normalization.py",
                    "paderborn_qc.py",
                    "paderborn_io.py",
                ]
            },
            qc_inputs={
                k: c["paderborn"][k]
                for k in ["qc_run", "qc_csv_sha256", "qc_snapshot_sha256"]
            },
        ),
    )
    summary_plots(fig, pairs, empirical, buf, rows, axes, peaks, c)
    import shutil

    shutil.copyfile(Path(__file__).with_name("export_readme.md"), out / "README.md")
    verify(out, False)
    (out / "SHA256SUMS.txt").write_text(
        "".join(
            f"{sha256(p)}  {p.relative_to(out).as_posix()}\n"
            for p in sorted(out.rglob("*"))
            if p.is_file()
        ),
        encoding="utf-8",
    )
    verify(out)


def write_run(out, c, pairs, previous=None):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError("Refusing to overwrite: " + str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "new"
        stage.mkdir()
        _write(stage, c, pairs, previous)
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.getenv("COS1_DATA_ROOT"))
    parser.add_argument("--qc", default=os.getenv("COS1_QC_DIR"))
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--output")
    parser.add_argument("--va-peaks")
    parser.add_argument("--verify", metavar="EXISTING_EXPORT")
    a = parser.parse_args()
    if a.verify:
        print(verify(a.verify))
        return
    if not a.root:
        parser.error("Set COS1_DATA_ROOT or pass --root")
    c, p = audit_inputs(a.config, a.root, a.qc)
    print(
        write_run(
            a.output
            or Path(a.root)
            / "runs_va2"
            / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
            c,
            p,
            a.va_peaks,
        )
    )


if __name__ == "__main__":
    main()
