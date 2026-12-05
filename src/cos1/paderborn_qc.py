"""Conservative QC for Paderborn MAT records; never repairs input data."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .paderborn_io import COHORT, MODE, RECORD, sha256, write_json


def structs(value):
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple, np.ndarray)):
        return [row for item in value for row in structs(item)]
    return []


def vector(value):
    data = np.asarray(value)
    if data.dtype.kind not in "iuf" or np.iscomplexobj(data):
        raise ValueError("Expected real numeric array")
    data = data.squeeze()
    if data.ndim != 1 or data.size < 2:
        raise ValueError("Expected a vector with at least two samples")
    return data.astype(np.float64)


def scalar_text(value):
    if isinstance(value, (str, int, float, np.number)):
        return str(value)
    return ""


def array_hash(data):
    return hashlib.sha256(np.asarray(data, dtype="<f8").tobytes()).hexdigest()


def _axis(channel, axes, n):
    index = channel.get("XIndex")
    if index is not None:
        value = np.asarray(index)
        if value.size != 1:
            raise ValueError("Invalid explicit XIndex")
        i = float(value.item())
        if not i.is_integer() or not 1 <= i <= len(axes):
            raise ValueError("Invalid explicit XIndex")
        candidates = [(int(i), axes[int(i) - 1])]
    else:
        candidates = []
        for i, axis in enumerate(axes, 1):
            try:
                if len(vector(axis.get("Data"))) == n:
                    candidates.append((i, axis))
            except (ValueError, TypeError):
                continue
    if len(candidates) != 1:
        raise ValueError("Missing or ambiguous time axis")
    i, axis = candidates[0]
    time = vector(axis.get("Data"))
    if len(time) != n:
        raise ValueError("Time and channel lengths differ")
    return i, axis, time


CONVERSIONS = {"s": 1.0, "sec": 1.0, "seconds": 1.0,
               "ms": 1e-3, "us": 1e-6, "µs": 1e-6}
RASTERS = {"vibration_1": "HostService", "phase_current_1": "HostService",
           "phase_current_2": "HostService", "speed": "Mech_4kHz", "force": "Mech_4kHz",
           "torque": "Mech_4kHz", "temp_2_bearing_module": "Temp_1Hz"}


def _unit(axis):
    raw = axis.get("Unit", "")
    if np.asarray(raw).size and not isinstance(raw, (str, np.str_)):
        raise ValueError("Time unit not confirmed: malformed Unit")
    return scalar_text(raw)


def axis_for(channel, axes, n):
    """Strict helper for explicit units; inference requires the full MAT record."""
    _, axis, time = _axis(channel, axes, n)
    unit = _unit(axis)
    factor = CONVERSIONS.get(unit.strip().lower())
    if factor is None:
        raise ValueError(f"Time unit not confirmed: {unit!r}")
    return time * factor, unit


def _ranges(mask, time):
    # [i,j) indexes intervals; time[j] is the last endpoint. Full counts even if truncated.
    pairs = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return {"interval_count": int(mask.sum()), "run_count": len(pairs),
            "first_20_runs": [[int(i), int(j), float(time[i]), float(time[j])]
                              for i, j in pairs[:20]]}


def grid_metrics(time, tolerance, nominal=None, short=0.5, long=1.5):
    if not np.isfinite(time).all():
        raise ValueError("Nonfinite time coordinate")
    d = np.diff(time)
    if not len(d) or np.any(d <= 0):
        raise ValueError("Time axis is not strictly increasing")
    span = float(time[-1] - time[0])
    fs = len(d) / span
    q0, q1, median, q99, q100 = map(float, np.percentile(d, [0, 1, 50, 99, 100]))
    err = max(abs(q0 / median - 1), abs(q100 / median - 1))
    out = {"fs_from_grid_hz": fs, "fs_span_hz": fs, "fs_median_hz": 1 / median,
           "dt_s": median, "dt_min_s": q0, "dt_p01_s": q1, "dt_median_s": median,
           "dt_p99_s": q99, "dt_max_s": q100, "grid_relative_error": err,
           "uniform_grid": err <= tolerance, "t0_s": float(time[0]),
           "last_time_s": float(time[-1]), "span_s": span, "n_over_fs_s": len(time) / fs,
           "time_sha256": array_hash(time)}
    if nominal:
        # Residual in periods relative to an anchored nominal clock. No signal is regridded.
        out.update(short_dt=_ranges(d < short / nominal, time),
                   long_dt=_ranges(d > long / nominal, time),
                   max_abs_nominal_phase_samples=float(np.max(np.abs(
                       (time - time[0]) * nominal - np.arange(len(time))))),
                   fs_span_deviation_ppm=(fs / nominal - 1) * 1e6)
    return out


def _time_report(row, channel, axes, n, desc, cfg):
    i, axis, t = _axis(channel, axes, n)
    raster = scalar_text(axis.get("Raster", ""))
    row.update(axis_index=i, axis_raster=raster, time_raw_sha256=array_hash(t),
               axis_metadata={k: scalar_text(v) for k, v in axis.items() if k != "Data"},
               time_unit_status="unconfirmed")
    if np.isfinite(t).all():
        raw_dt = np.diff(t)
        row.update(raw_span=float(t[-1] - t[0]), raw_dt_median=float(np.median(raw_dt)),
                   nonpositive_raw_intervals=int(np.count_nonzero(raw_dt <= 0)))
    unit = row["time_unit_reported"] = _unit(axis)
    policy = cfg.get("time_policy", {})
    matching = (raster and RASTERS.get(row["name"]) == raster
                and scalar_text(channel.get("Raster")) == raster
                and channel.get("DownSampling") == 1)
    nominal = (policy.get("raster_rates_hz", {}).get(raster) if matching else None)
    if row["name"] == cfg["vibration_channel"] and not nominal:
        nominal = cfg["expected_fs_hz"]
    row["nominal_fs_hz"] = nominal
    scale = CONVERSIONS.get(unit.strip().lower())
    if scale is not None:
        if raster and row["name"] in RASTERS and not matching:
            row["issues"].append("raster_or_downsampling_mismatch")
        row.update(time_unit_status="explicit", time_unit_evidence="MAT X.Unit")
    elif unit.strip() or not matching or not nominal or channel.get("XIndex") is None:
        raise ValueError(f"Time unit not confirmed: {unit!r}")
    else:
        # Seconds are an interpretation, never a replacement of the empty Unit.
        m = desc.get("Measurement", {})
        duration = cfg["documented_duration_s"]
        stop = scalar_text(desc.get("Recording", {}).get("StopCondition"))
        stop_value = stop.removeprefix("Time limit: ") if stop.startswith("Time limit: ") else "nan"
        evidence = [m.get("Length"), float(m.get("StopTimestamp", "nan"))
                    - float(m.get("StartTimestamp", "nan")), stop_value]
        if not np.allclose(np.array(evidence, dtype=float), duration, rtol=0, atol=1e-7):
            raise ValueError("Time unit not confirmed: inconsistent recording metadata")
        d = np.diff(t)
        if not np.isfinite(t).all() or np.any(d <= 0):
            raise ValueError("Invalid raw time coordinates: nonfinite or not increasing")
        # A low-rate axis can cover one fewer period than the recording window.
        if (abs(float(np.median(d)) * nominal - 1) > policy["median_scale_relative_tolerance"]
                or abs(float(t[-1] - t[0]) - duration)
                > duration * policy["span_scale_relative_tolerance"] + 1 / nominal):
            raise ValueError("Time unit not confirmed: raw coordinates contradict duration/raster")
        rate_source = policy["host_rate_source"] if raster == "HostService" else f"MAT raster {raster}"
        row.update(time_unit_status="inferred_seconds", time_unit_evidence=(
            f"{policy['duration_source']}; {rate_source}; Recording.StopCondition; "
            "Measurement.Length, StopTimestamp-StartTimestamp; XIndex, X/Y.Raster, "
            "Y.DownSampling, raw span and median interval"))
        scale = 1.0
    row.update(grid_metrics(t * scale, cfg["grid_relative_tolerance"], nominal,
                            policy.get("short_dt_ratio", 0.5), policy.get("long_dt_ratio", 1.5)))
    if not row["uniform_grid"]:
        row["issues"].append("nonuniform_or_missing_time_samples")  # legacy: not proof of missing ADC samples
    for field in ("short_dt", "long_dt"):
        if row.get(field, {}).get("interval_count"):
            row["issues"].append(field + "_relative_to_nominal")
    if nominal and abs(row["fs_span_hz"] / nominal - 1) > cfg["fs_relative_tolerance"]:
        row["issues"].append("unexpected_vibration_sampling_rate" if row["name"] == cfg["vibration_channel"]
                             else "auxiliary_span_rate_off_nominal")


def signal_metrics(data, short_aux=False):
    finite = np.isfinite(data)
    out = {"n": len(data), "nonfinite_samples": int((~finite).sum()),
           "signal_sha256": array_hash(data)}
    if not finite.all():
        return out
    low, high = float(data.min()), float(data.max())
    extreme = (data == low) | (data == high)
    plateau = int(np.count_nonzero(extreme[1:] & extreme[:-1] & (data[1:] == data[:-1])))
    out.update(mean=float(data.mean()), std=float(data.std()), minimum=low, maximum=high,
               constant=low == high, extrema_fraction=float(extreme.mean()),
               adjacent_extrema_pairs=plateau)
    # Two distinct extremes alone occupy >=1% for n<=200.
    skip = short_aux and len(data) <= 200
    out.update(saturation_screen="not_assessable_short_aux" if skip else "heuristic_only",
               possible_saturation=None if skip else bool(plateau >= 2 or extreme.mean() >= 0.01))
    return out


def inspect_mat(path, cfg):
    """Read documented X/Y structure with name-based vibration selection.

    Unsupported MAT layouts/v7.3 are reported, never reinterpreted by position.
    Returns metadata and temporary vibration array for duplicate screening.
    """
    contents = loadmat(path, simplify_cells=True, verify_compressed_data_integrity=True)
    if path.stem not in contents:
        raise ValueError("MAT root variable does not match filename")
    record = contents[path.stem]
    if not isinstance(record, dict):
        raise ValueError("MAT root is not a structure")
    axes, channels = structs(record.get("X")), structs(record.get("Y"))
    if not channels:
        raise ValueError("Missing Y channel structures")
    output, vibration = [], None
    selected = 0
    for number, channel in enumerate(channels, 1):
        name = scalar_text(channel.get("Name", ""))
        row = {"channel_index": number, "name": name,
               "unit_reported": scalar_text(channel.get("Unit", "")),
               "unit_status": "reported_not_calibration_verified",
               "metadata": {k: scalar_text(v) for k, v in channel.items() if k != "Data"},
               "issues": []}
        if not row["unit_reported"]:
            row["unit_status"] = "not_reported"
            row["issues"].append("missing_amplitude_unit")
        primary = name == cfg["vibration_channel"]
        if primary:
            selected += 1
        try:
            data = vector(channel.get("Data"))
            row.update(signal_metrics(data, short_aux=not primary))
            if primary:
                vibration = data  # duplicate screening must not depend on time-unit resolution
                expected = round(cfg["expected_fs_hz"] * cfg["documented_duration_s"])
                delta = len(data) - expected
                margin = cfg.get("time_policy", {}).get("length_review_fraction", 0.01)
                row.update(n_delta_vs_nominal=delta, length_class=(
                    "nominal_count" if delta == 0 else "endpoint_compatible_count" if delta == 1
                    else "large_count_deviation" if abs(delta) > expected * margin else "near_nominal_deviation"))
                if delta:
                    row["issues"].append("length_requires_explicit_duration_policy")
                row["record_metadata"] = {"Info": record.get("Info", {}),
                                          "Description": record.get("Description", {})}
                def plain(v):
                    if isinstance(v, np.ndarray):
                        return v.tolist()
                    if isinstance(v, np.generic):
                        return v.item()
                    raise TypeError("Unsupported MAT metadata")
                row["record_metadata"] = json.loads(json.dumps(row["record_metadata"], default=plain))
            if row["nonfinite_samples"]:
                row["issues"].append("nonfinite_samples")
            if row.get("constant"):
                row["issues"].append("constant_channel")
            if row.get("possible_saturation"):
                row["issues"].append("extrema_pattern_requires_review")
            _time_report(row, channel, axes, len(data), record.get("Description", {}), cfg)
        except (ValueError, TypeError, IndexError) as exc:
            row["issues"].append(str(exc))
        output.append(row)
    if selected != 1:
        raise ValueError(f"Expected one named vibration channel, found {selected}")
    return output, vibration


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


RECORD_METRICS = ["n", "length_class", "n_delta_vs_nominal", "unit_reported", "axis_index",
                  "axis_raster", "time_unit_reported", "time_unit_status", "nominal_fs_hz",
                  "fs_from_grid_hz", "fs_span_hz", "fs_median_hz", "span_s", "n_over_fs_s",
                  "uniform_grid", "dt_min_s", "dt_p01_s", "dt_median_s", "dt_p99_s", "dt_max_s",
                  "short_dt", "long_dt", "max_abs_nominal_phase_samples", "fs_span_deviation_ppm"]


def inventory(root, cfg, output):
    """One row per expected record; absent files are missing, never zero signals."""
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    raw = root / "raw"
    found, unexpected = {}, []
    for path in sorted(raw.rglob("*.mat")) if raw.exists() else []:
        match = RECORD.fullmatch(path.name)
        if not match:
            unexpected.append(str(path.relative_to(root)))
            continue
        mode, bearing, repeat = match.groups()
        if mode != MODE or bearing not in COHORT or not 1 <= int(repeat) <= 20:
            unexpected.append(str(path.relative_to(root)))
            continue
        found.setdefault((bearing, int(repeat)), []).append(path)
    records, channels, duplicates = [], [], []
    file_hashes, signal_hashes, blocks = {}, {}, {}
    for bearing in COHORT:
        for repeat in range(1, 21):
            record_id = f"{MODE}_{bearing}_{repeat}"
            row = {"recording_id": record_id, "bearing_id": bearing, "mode": MODE,
                   "repeat": repeat, "label": "Healthy" if bearing.startswith("K0") else "OR",
                   "session_id": "", "session_status": "not_established", "status": "missing",
                   "relative_path": "", "file_sha256": "", "issues": [],
                   "calibration_status": "not_verified", "archive_link_status": "not_verified"}
            paths = found.get((bearing, repeat), [])
            if len(paths) > 1:
                row.update(status="ambiguous_duplicate_record_id",
                           issues=[str(p.relative_to(root)) for p in paths])
            elif paths:
                path = paths[0]
                row.update(relative_path=str(path.relative_to(root)), file_sha256=sha256(path))
                for digest, registry, kind in [(row["file_sha256"], file_hashes, "file")]:
                    if digest in registry:
                        duplicates.append({"kind": kind, "recording_id": record_id,
                                           "other_recording_id": registry[digest]})
                    registry[digest] = record_id
                extraction = raw / bearing / "extraction.json"
                if extraction.exists():
                    metadata = json.loads(extraction.read_text(encoding="utf-8"))
                    rel = path.relative_to(raw / bearing).as_posix()
                    matching = [e for e in metadata["extracted"] if e["relative_path"] == rel]
                    if len(matching) == 1 and matching[0]["sha256"] == row["file_sha256"]:
                        row["archive_link_status"] = "matches_extraction_manifest"
                    else:
                        row["issues"].append("extraction_hash_mismatch")
                try:
                    summaries, signal = inspect_mat(path, cfg)
                    for channel in summaries:
                        channel.update(recording_id=record_id, bearing_id=bearing)
                        channels.append(channel)
                    vibration = next(c for c in summaries if c["name"] == cfg["vibration_channel"])
                    row.update({k: vibration.get(k, "") for k in
                                RECORD_METRICS})
                    row["issues"] += vibration["issues"]
                    if any(c is not vibration and any(k not in {"missing_amplitude_unit",
                            "nonuniform_or_missing_time_samples"} for k in c["issues"])
                           for c in summaries):
                        row["issues"].append("auxiliary_channel_review")
                    if any(c is not vibration and not c.get("uniform_grid", False) for c in summaries):
                        row["issues"].append("auxiliary_grid_review")
                    if signal is not None:
                        digest = array_hash(signal)
                        if digest in signal_hashes:
                            duplicates.append({"kind": "vibration_array", "recording_id": record_id,
                                               "other_recording_id": signal_hashes[digest]})
                        signal_hashes[digest] = record_id
                        size = cfg["duplicate_block_samples"]
                        matches = set()
                        for start in range(0, len(signal) - size + 1, size):
                            digest = array_hash(signal[start:start + size])
                            if digest in blocks and blocks[digest] != record_id:
                                matches.add(blocks[digest])
                            else:
                                blocks[digest] = record_id
                        for other in sorted(matches):
                            duplicates.append({"kind": "aligned_block", "recording_id": record_id,
                                               "other_recording_id": other})
                    row["status"] = "signal_checks_pass" if not row["issues"] else "review_required"
                except Exception as exc:
                    row.update(status="read_error", issues=row["issues"] + [f"{type(exc).__name__}: {exc}"])
            records.append(row)
    implicated = {r[k] for r in duplicates for k in ("recording_id", "other_recording_id")}
    for row in records:
        if row["recording_id"] in implicated:
            row["issues"].append("duplicate_or_shared_block_requires_review")
            if row["status"] != "read_error":
                row["status"] = "review_required"
    bearings = []
    for bearing in COHORT:
        group = [r for r in records if r["bearing_id"] == bearing]
        bearings.append({"bearing_id": bearing, "label": group[0]["label"],
                         "origin": "undamaged" if group[0]["label"] == "Healthy" else "accelerated_lifetime",
                         "mode": MODE, "expected_records": 20,
                         "present_unique_files": sum(bool(r["file_sha256"]) for r in group),
                         "signal_checks_pass": sum(r["status"] == "signal_checks_pass" for r in group),
                         "missing_records": sum(r["status"] == "missing" for r in group),
                         "review_or_error": sum(r["status"] not in {"missing", "signal_checks_pass"} for r in group),
                         "archive_present": (root / "archives" / f"{bearing}.rar").exists()})
    fingerprints = sorted({(c["name"], c["unit_reported"], round(c.get("fs_from_grid_hz", 0), 5))
                           for c in channels})
    vibration_units = sorted({c["unit_reported"] for c in channels
                              if c["name"] == cfg["vibration_channel"]})
    read = [r for r in records if r["status"] in {"signal_checks_pass", "review_required"}
            and "n" in r]
    for r in read:
        r["finite_vibration_and_valid_axis"] = bool(r.get("fs_span_hz")
            and "nonfinite_samples" not in r["issues"] and r.get("n"))
        if not r["finite_vibration_and_valid_axis"]:
            r["timing_review_class"] = "unresolved_axis_or_nonfinite_signal"
        elif r.get("length_class") == "large_count_deviation":
            r["timing_review_class"] = "large_count_deviation"
        elif any(r.get(k, {}).get("interval_count") for k in ("short_dt", "long_dt")):
            r["timing_review_class"] = "localized_interval_anomalies"
        elif "unexpected_vibration_sampling_rate" in r["issues"]:
            r["timing_review_class"] = "span_rate_review"
        elif not r.get("uniform_grid"):
            r["timing_review_class"] = "nonuniform_without_gross_intervals"
        else:
            r["timing_review_class"] = "uniform_by_configured_tolerance"
        r["uniform_dsp_status"] = ("hold" if not r["finite_vibration_and_valid_axis"]
            or not r.get("uniform_grid") or r["issues"] else "numerical_checks_only")
    summary = {"schema": 2, "read_records": len(read),
               "finite_vibration_and_valid_axis": sum(r["finite_vibration_and_valid_axis"] for r in read),
               "record_status_counts": dict(Counter(r["status"] for r in records)),
               "record_issue_counts": dict(Counter(k for r in records for k in set(r["issues"]))),
               "channel_issue_counts": dict(Counter(k for c in channels for k in set(c["issues"]))),
               "vibration_length_classes": dict(Counter(r.get("length_class") for r in read)),
               "saturation_screen_counts": dict(Counter(c.get("saturation_screen") for c in channels)),
               "timing_review_counts": dict(Counter(r["timing_review_class"] for r in read)),
               "time_unit_status_counts": dict(Counter(c.get("time_unit_status", "unconfirmed") for c in channels)), "expected_records": 220,
               "present_unique_files": sum(bool(r["file_sha256"]) for r in records),
               "missing_records": sum(r["status"] == "missing" for r in records),
               "signal_checks_pass": sum(r["status"] == "signal_checks_pass" for r in records),
               "unexpected_files": unexpected, "duplicates": duplicates,
               "channel_fingerprints_name_unit_fs": fingerprints,
               "vibration_units_observed": vibration_units,
               "different_vibration_unit_labels": len(vibration_units) > 1,
               "channels_with_qc_issues": sum(bool(c["issues"]) for c in channels),
               "ready_for_diagnostic_run": False,
               "readiness_reason": "Requires complete QC, metadata review and explicit diagnostic-run agreement",
               "limitations": ["No independent calibration verification or ADC rail limits",
                               "Session, mounting, gain and lifetime-batch links require documentary review",
                               "Aligned-block screening cannot exclude arbitrary shifted overlaps",
                               "No resampling, segmentation for training, normalization or classification performed"]}
    write_json(output / "summary.json", summary)
    write_json(output / "channels.json", channels)
    write_json(output / "config_snapshot.json", cfg)
    write_csv(output / "recordings.csv", records,
              ["recording_id", "bearing_id", "label", "mode", "repeat", "status", "relative_path",
               "file_sha256", "archive_link_status", *RECORD_METRICS, "finite_vibration_and_valid_axis",
               "timing_review_class", "uniform_dsp_status", "session_id", "session_status", "calibration_status", "issues"])
    write_csv(output / "bearings.csv", bearings, list(bearings[0]))
    fields = list(dict.fromkeys(["recording_id", "bearing_id", "channel_index", "name"] +
                               [k for c in channels for k in c]))
    write_csv(output / "channels.csv", channels, fields)
    manual = [r for r in records if r["status"] not in {"missing", "signal_checks_pass"}]
    write_csv(output / "manual_review.csv", manual,
              ["recording_id", "status", "relative_path", "timing_review_class", *RECORD_METRICS, "issues"])
    report = ["# Paderborn: автоматический входной контроль", "",
              f"Ожидается 220 записей; уникальных файлов найдено: {summary['present_unique_files']}.",
              f"Отсутствует: {summary['missing_records']}; прошли проверки сигнала: {summary['signal_checks_pass']}.",
              "", "Готовность к диагностическому запуску: **не подтверждена**.", "",
              "Статус signal_checks_pass не подтверждает калибровку, происхождение или независимость сессий.",
              "", "| Подшипник | Класс | Найдено | Нет | Сигнал прошёл | Проверить/ошибка |",
              "|---|---|---:|---:|---:|---:|"]
    report += [f"| {b['bearing_id']} | {b['label']} | {b['present_unique_files']} | {b['missing_records']} | {b['signal_checks_pass']} | {b['review_or_error']} |" for b in bearings]
    report += ["", "Полные причины — recordings.csv, каналы — channels.csv/json; дубликаты — summary.json.",
               "Неизвестные пределы АЦП не позволяют доказать отсутствие насыщения.",
               "Паспортные режимы не заменяют проверку фактических вспомогательных каналов."]
    report += ["", f"Прочитано MAT: {len(read)}; конечная вибрация и валидная шкала: "
               f"{summary['finite_vibration_and_valid_axis']}. Это не допуск к равномерной ЦОС.",
               "fs_span_hz=(N−1)/span; fs_median_hz=1/median(dt). Оба относятся к меткам.",
               "inferred_seconds — косвенная интерпретация; фактическое поле Unit не исправляется.",
               "Точные интервалы — short_dt/long_dt; индексы с нуля, правый индекс интервалов исключён.",
               "manual_review.csv — записи для разбора; отсутствующие — recordings.csv.",
               "", "| Причина | Записей (флаг уровня записи) |", "|---|---:|"]
    report += [f"| {k} | {v} |" for k, v in sorted(summary["record_issue_counts"].items())]
    report += ["", "| Причина | Каналов |", "|---|---:|"]
    report += [f"| {k} | {v} |" for k, v in sorted(summary["channel_issue_counts"].items())]
    (output / "QC_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary
