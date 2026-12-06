"""Read-only adapters. Never turn a suspicious time axis into a uniform signal."""

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.io import loadmat

from ..paderborn_io import sha256
from ..paderborn_qc import CONVERSIONS, array_hash, inspect_mat, signal_metrics, structs


@dataclass
class Source:
    x: np.ndarray
    meta: dict
    audit: dict
    t: np.ndarray | None = None


def value_qc(x):
    q = signal_metrics(x)
    if q["nonfinite_samples"]:
        return q
    d = abs(np.diff(x))
    med = np.median(d)
    mad = np.median(abs(d - med))
    limit = float(med + 10 * 1.4826 * mad)
    q.update(
        rms=float(np.sqrt(np.mean(x * x))),
        max_step=float(d.max()),
        robust_jump_cutoff=limit,
        n_jump_flags=int(sum(d > limit)),
        max_step_after_sample=int(np.argmax(d)),
        min_count=int(sum(x == x.min())),
        max_count=int(sum(x == x.max())),
    )
    return q


def read_excel(path, item, order="column"):
    from openpyxl import load_workbook

    digest = sha256(path)
    if item.get("sha256") and digest != item["sha256"]:
        raise ValueError(f"XLSX checksum mismatch: {path.name}")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheets = {
            s.title: sum(any(v is not None for v in row) for row in s.values)
            for s in book.worksheets
        }
        used = [s for s, n in sheets.items() if n]
        if len(used) != 1:
            raise ValueError("Expected one nonempty analyzer worksheet")
        rows = list(book[used[0]].values)
    finally:
        book.close()
    heads = [i for i, row in enumerate(rows) if row[0] == "Выб1"]
    if len(heads) != 1:
        raise ValueError("Ambiguous analyzer header")
    h = heads[0]
    cols = list(rows[h])
    if cols != [f"Выб{i + 1}" for i in range(len(cols))] or len(cols) < 2:
        raise ValueError("Unexpected block names/order")
    header = {}
    for row in rows[:h]:
        for v in row:
            if isinstance(v, str) and ":" in v:
                k, a = v.split(":", 1)
                header[k.strip()] = a.strip()
    m = np.asarray(rows[h + 1 :], dtype=float)
    n = int(re.fullmatch(r"(\d+)\s+точек", header["Длина выборки"])[1])
    period = float(header["Период (мс)"].replace(",", ".")) / 1000
    fs = round(n / period)
    if (
        order != "column"
        or not np.isclose(fs, n / period, atol=1e-8, rtol=0)
        or n != m.size
        or not np.isfinite(m).all()
    ):
        raise ValueError("Invalid analyzer shape, clock, values or unapproved order")
    x = m.ravel(order="F")
    qc = value_qc(x)
    inside = abs(np.diff(m, axis=0)).ravel()
    seams = abs(m[-1, :-1] - m[0, 1:])
    for tag, a in [("column", x), ("row", m.ravel())]:
        qc[tag + "_lag1_corr"] = float(np.corrcoef(a[:-1], a[1:])[0, 1])
        qc[tag + "_rms_diff"] = float(np.mean(np.diff(a) ** 2) ** 0.5)
    if (
        qc["constant"]
        or qc["possible_saturation"]
        or qc["column_rms_diff"] >= qc["row_rms_diff"]
    ):
        raise ValueError("Review signal/order before pilot inclusion")
    unit = header["Единицы"]
    meta = dict(
        recording_id=item["recording_id"],
        source_dataset="TeacherExcel",
        source_file=path.name,
        file_sha256=digest,
        bearing_id="unknown",
        grouping_hint="record_only_unknown_physical_id",
        class_name=item["class_name"],
        fs_in=fs,
        raw_unit="m/s²" if unit in ("м/c2", "м/с2") else unit,
        mode="unknown",
        rpm=None,
        torque_Nm=None,
        radial_N=None,
        channel=header["Точка"],
        class_source="user_file_mapping",
        qc_status="accepted",
        qc_reason="ordered_blocks_supported_not_instrument_certified",
        n_raw=n,
        native_span_s=None,
        nominal_duration_s=n / fs,
        selected_i0=0,
        selected_i1=n,
        removed_samples=0,
        fs_model="header_N_div_period_no_native_timestamps",
        raw_mean=qc["mean"],
        raw_std=qc["std"],
        raw_rms=qc["rms"],
        warnings="no instrument layout manual; no tachometer, bearing ID or verified calibration",
    )
    qc.update(
        sample_sha256=array_hash(x),
        header=header,
        sheets=sheets,
        data_sheet=used[0],
        header_row=h + 1,
        data_start_row=h + 2,
        data_end_row=len(rows),
        shape=list(m.shape),
        sheet_unit=unit,
        period_s=period,
        fs_hz=fs,
        joins=seams.tolist(),
        join_median=float(np.median(seams)),
        join_max=float(seams.max()),
        inside_absdiff_p99=float(np.quantile(inside, 0.99)),
    )
    return Source(x, meta, qc)


def time_policy(t, n, settings, *, measured_duration=None):
    """All slices are [i0,i1). An actual long run needs independent duration evidence."""
    f = settings["fs"]
    size = int(round(settings["window_seconds"] * f))
    q = dict(
        n_raw=int(n),
        nominal_duration_s=n / f,
        measured_duration_s=measured_duration,
        qc_status="rejected",
        qc_reason="unusable_axis",
        selected_i0=None,
        selected_i1=None,
        removed_samples=None,
    )
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or len(t) != n or n < 2 or not np.isfinite(t).all():
        return q
    d = np.diff(t)
    span = t[-1] - t[0]
    q.update(
        first_s=float(t[0]),
        last_s=float(t[-1]),
        native_span_s=float(span),
        duplicate_dt=int(sum(d == 0)),
        negative_dt=int(sum(d < 0)),
    )
    if np.any(d <= 0):
        return q
    short = d < settings["short_dt"] / f
    long = d > settings["long_dt"] / f
    bad = short | long
    ix = np.flatnonzero(bad)
    residual = (t - t[0]) * f - np.arange(n)
    bound = settings["phase_limit"]
    edges = np.r_[0, ix + 1, n]
    # Screen contiguous stretches split at gross intervals. Do not repair or adopt them.
    candidates = []
    for i, j in zip(edges[:-1], edges[1:]):
        if j - i < f:
            continue
        if np.max(np.abs(residual[i:j] - residual[i])) <= bound:
            candidates.append((int(i), int(j)))
            continue
        # A localized clock jump can contaminate the anchor sample. Screen interior
        # intervals by an even stronger condition (max phase - min phase <= bound).
        low, high = deque(), deque()
        left = int(i)
        best = (left, left)
        for right in range(left, int(j)):
            while low and residual[low[-1]] >= residual[right]:
                low.pop()
            while high and residual[high[-1]] <= residual[right]:
                high.pop()
            low.append(right)
            high.append(right)
            while residual[high[0]] - residual[low[0]] > bound:
                left = min(low[0], high[0]) + 1
                while low and low[0] < left:
                    low.popleft()
                while high and high[0] < left:
                    high.popleft()
            if right + 1 - left > best[1] - best[0]:
                best = (left, right + 1)
        if best[1] - best[0] >= f:
            candidates.append(best)
    longest = max(candidates, key=lambda v: v[1] - v[0], default=(0, 0))
    q.update(
        short_dt=int(short.sum()),
        long_dt=int(long.sum()),
        max_phase_samples=float(abs(residual).max()),
        dt_quantiles_us=(np.quantile(d, [0, 0.01, 0.5, 0.99, 1]) * 1e6).tolist(),
        fs_span_hz=(n - 1) / span,
        gross_counts_eighths=np.histogram(
            t[:-1][bad], bins=np.linspace(t[0], t[-1], 9)
        )[0].tolist(),
        first_gross_s=float(t[ix[0]]) if len(ix) else None,
        last_gross_s=float(t[ix[-1]]) if len(ix) else None,
        longest_screened_i0=longest[0],
        longest_screened_i1=longest[1],
        longest_screened_s=(longest[1] - longest[0]) / f,
    )
    if n < size:
        q.update(
            qc_status="review_required", qc_reason="shorter_than_declared_interval"
        )
    elif (
        n - size > size * settings["large_fraction"]
        and abs(span - settings["window_seconds"]) < 2 / f
    ):
        q.update(qc_status="review_required", qc_reason="B_extra_count_at_fixed_span")
    elif bad.any() or q["max_phase_samples"] > bound:
        q.update(
            qc_status="review_required", qc_reason="C_local_intervals_or_clock_residual"
        )
    elif n in (size, size + 1) and abs(span - (n - 1) / f) <= bound / f:
        q.update(
            qc_status="accepted" if n == size else "accepted_with_trim",
            qc_reason="nominal_index_with_bounded_jitter"
            if n == size
            else "right_endpoint_excluded",
            selected_i0=0,
            selected_i1=size,
            removed_samples=n - size,
        )
    elif (
        n > size + 1
        and measured_duration is not None
        and abs(span - measured_duration) <= 2 / f
        and measured_duration > settings["window_seconds"]
    ):
        q.update(
            qc_status="accepted_with_trim",
            qc_reason="A_independently_documented_longer_uniform_record",
            selected_i0=0,
            selected_i1=size,
            removed_samples=n - size,
        )
    else:
        q.update(qc_status="review_required", qc_reason="duration_not_confirmed")
    return q


def qc_evidence(folder, settings):
    p = Path(folder)
    for name, key in [
        ("recordings.csv", "qc_csv_sha256"),
        ("config_snapshot.json", "qc_snapshot_sha256"),
    ]:
        if sha256(p / name) != settings[key]:
            raise ValueError("Unexpected stage IV QC snapshot: " + name)
    rows = pd.read_csv(p / "recordings.csv").set_index(
        "recording_id", verify_integrity=True
    )
    return rows, json.loads((p / "config_snapshot.json").read_bytes())


def read_paderborn(path, item, settings, evidence):
    rid = item["recording_id"]
    rows, cfg = evidence
    row = rows.loc[rid]
    digest = sha256(path)
    if (
        row.file_sha256 != digest
        or row.archive_link_status != "matches_extraction_manifest"
        or path.stem != rid
    ):
        raise ValueError("MAT identity/archive mismatch: " + rid)
    if item["class_name"] != settings["source_labels"].get(row.label):
        raise ValueError("Class contradicts Paderborn inventory")
    mat = loadmat(path, simplify_cells=True)[rid]
    axes, ys = structs(mat["X"]), structs(mat["Y"])
    measurement = mat["Description"]["Measurement"]
    length = float(measurement["Length"])
    confirmed = np.allclose(
        [
            float(measurement["StopTimestamp"]) - float(measurement["StartTimestamp"]),
            float(
                str(mat["Description"]["Recording"]["StopCondition"]).removeprefix(
                    "Time limit: "
                )
            ),
        ],
        length,
        atol=1e-7,
        rtol=0,
    )
    # The original QC reader verifies time-unit inference against per-record duration.
    ch, x = inspect_mat(
        path, dict(cfg, documented_duration_s=length) if confirmed else cfg
    )
    v = next(c for c in ch if c["name"] == cfg["vibration_channel"])
    axis = axes[int(v["axis_index"]) - 1]
    t = np.asarray(axis["Data"], float) * CONVERSIONS.get(
        v["time_unit_reported"].strip().lower(), 1
    )
    q = time_policy(
        t, len(x), settings, measured_duration=length if confirmed else None
    )
    if (
        not confirmed
        or v.get("time_unit_status") not in ("inferred_seconds", "explicit")
        or v.get("axis_raster") != "HostService"
        or v.get("nominal_fs_hz") != settings["fs"]
        or "raster_or_downsampling_mismatch" in v["issues"]
        or v["nonfinite_samples"]
        or v.get("constant")
        or v.get("possible_saturation")
    ):
        q.update(
            qc_status="rejected",
            qc_reason="time_evidence_or_values_failed",
            selected_i0=None,
            selected_i1=None,
            removed_samples=None,
        )
    qc = dict(
        q,
        values=value_qc(x),
        prior_status=row.status,
        prior_timing=row.timing_review_class,
        time_unit_status=v.get("time_unit_status"),
        prior_uniform_dsp=row.uniform_dsp_status,
        original_warnings=v["issues"],
        axis_index=v["axis_index"],
    )
    speed = next(y for y in ys if y["Name"] == "speed")
    meta = dict(
        recording_id=rid,
        source_dataset="Paderborn",
        source_file=path.name,
        file_sha256=digest,
        bearing_id=row.bearing_id,
        grouping_hint="physical_bearing",
        mode=row["mode"],
        rpm=float(np.median(speed["Data"])),
        speed_unit_evidence="native speed near nominal; rpm inferred",
        torque_Nm=cfg["nominal_torque_Nm"],
        radial_N=cfg["nominal_radial_force_N"],
        class_name=item["class_name"],
        class_source="pinned_QC_inventory",
        fs_in=settings["fs"],
        raw_unit=v["unit_reported"] or "unknown",
        raw_mean=qc["values"].get("mean"),
        raw_std=qc["values"].get("std"),
        raw_rms=qc["values"].get("rms"),
        channel=v["name"],
        fs_model="nominal_index_after_QC"
        if q["qc_status"].startswith("accepted")
        else "not_adopted",
        warnings="uncalibrated amplitude; prior QC hold; time in seconds inferred; nominal mode loads",
        **{
            k: q[k]
            for k in (
                "qc_status",
                "qc_reason",
                "n_raw",
                "native_span_s",
                "nominal_duration_s",
                "selected_i0",
                "selected_i1",
                "removed_samples",
            )
        },
    )
    return Source(x, meta, qc, t)
