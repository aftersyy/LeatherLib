"""Read-only motion/force/image alignment; estimates clock correspondence, not exposure sync.

Only timing_schema_version=motion_force_image_timing_v1 is accepted.  No /state
fallback, video decoding, force resampling, hardware access or input mutation.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np

SCHEMA = "motion_force_image_timing_v1"
MODULUS = 1 << 32
HALF = 1 << 31
DELAY_NOTE = (
    "NOT absolute sync accuracy: serial receive and image-ready observations include "
    "unknown transport, buffering, SDK and exposure delays. Fit residuals describe "
    "clock-model consistency only; no exposure timestamp or latency calibration is available."
)


class AlignmentError(ValueError):
    pass


def _text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _col(group: h5py.Group, name: str, count: int, default: Any = None) -> np.ndarray:
    if name not in group:
        if default is None:
            raise AlignmentError("missing required dataset: " + group.name + "/" + name)
        return np.full(count, default)
    values = np.asarray(group[name][:])
    if values.ndim < 1 or len(values) != count:
        raise AlignmentError("inconsistent dataset length: " + group.name + "/" + name)
    return values


def _session_from_meta(row: Dict[str, Any]) -> str:
    # The writer wraps record metadata in a meta object; tolerate a second wrapper.
    for _ in range(4):
        if row.get("session_id"):
            return str(row["session_id"])
        row = row.get("meta", {})
        if not isinstance(row, dict):
            break
    return ""


def _read_frames(path: Path) -> Tuple[str, List[Dict[str, Any]]]:
    sessions, frames = set(), []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, TypeError) as exc:
                    raise AlignmentError("invalid JSONL at line %d" % line_number) from exc
                if not isinstance(row, dict):
                    raise AlignmentError("JSONL line %d is not an object" % line_number)
                if row.get("type") == "meta":
                    session = _session_from_meta(row)
                    if session:
                        sessions.add(session)
                elif row.get("type") == "frame":
                    frames.append(row)
    except OSError as exc:
        raise AlignmentError("cannot read frames JSONL: " + str(exc)) from exc
    if len(sessions) > 1:
        raise AlignmentError("conflicting session_id values in frames JSONL")
    if not frames:
        raise AlignmentError("frames JSONL contains no frame records")
    indices = [row.get("video_index") for row in frames]
    if any(not isinstance(value, int) or isinstance(value, bool) for value in indices):
        raise AlignmentError("video_index must be an integer, continuous and unique from zero")
    if indices != list(range(len(frames))):
        raise AlignmentError("video_index must be nonnegative, continuous and unique from zero")
    return next(iter(sessions), ""), frames


def _validate_options(
    max_motion_gap_ms: float,
    max_force_gap_ms: float,
    min_anchors: int,
    max_fit_residual_ms: float,
    max_late_packet_us: int,
) -> None:
    values = (max_motion_gap_ms, max_force_gap_ms, max_fit_residual_ms, max_late_packet_us)
    if any(not np.isfinite(v) or v <= 0 for v in values):
        raise AlignmentError("gap, residual and late-packet limits must be finite and positive")
    if not np.isfinite(min_anchors) or int(min_anchors) != min_anchors or min_anchors < 3:
        raise AlignmentError("min-anchors must be an integer >=3")


def _fit_clock(
    anchors: List[Tuple[int, int]], min_anchors: int, residual_limit_ms: float
) -> Dict[str, Any]:
    result: Dict[str, Any] = {"valid": False, "anchor_count": len(anchors)}
    if len(anchors) < min_anchors:
        result["reason"] = "insufficient_independent_rx_chunks"
        return result
    anchors = sorted(anchors)
    x0, y0 = anchors[0]
    # Subtract integer origins BEFORE converting epoch-scale nanoseconds to float.
    x = np.asarray([int(a) - x0 for a, _ in anchors], dtype=np.float64)
    y = np.asarray([int(b) - y0 for _, b in anchors], dtype=np.float64)
    if np.unique(x).size < min_anchors or np.ptp(x) <= 0:
        result["reason"] = "insufficient_distinct_mcu_times"
        return result
    # Bounded Theil-Sen seed prevents a few buffered reads from dominating OLS.
    select = np.unique(np.linspace(0, len(x) - 1, min(128, len(x))).astype(int))
    xx, yy = x[select], y[select]
    i, j = np.triu_indices(len(xx), 1)
    distinct = xx[j] != xx[i]
    slope = float(
        np.median((yy[j[distinct]] - yy[i[distinct]]) / (xx[j[distinct]] - xx[i[distinct]]))
    )
    intercept = float(np.median(y - slope * x))
    inliers = np.ones(len(x), dtype=bool)
    for _ in range(5):
        residual = y - (slope * x + intercept)
        median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median)))
        inliers = np.abs(residual - median) <= max(100_000.0, 4.0 * 1.4826 * mad)
        if int(inliers.sum()) < min_anchors:
            break
        design = np.column_stack((x[inliers], np.ones(int(inliers.sum()))))
        slope, intercept = map(float, np.linalg.lstsq(design, y[inliers], rcond=None)[0])
    residual = y - (slope * x + intercept)
    good = residual[inliers]
    p95 = float(np.percentile(np.abs(good), 95) / 1e6) if good.size else None
    result.update(
        {
            "mcu_origin_us": int(x0),
            "monotonic_origin_ns": int(y0),
            "slope_ns_per_us": slope,
            "intercept_relative_ns": intercept,
            "inlier_count": int(inliers.sum()),
            "rejected_anchor_count": int((~inliers).sum()),
            "inlier_residual_p95_ms": p95,
            "all_residual_p95_ms": float(np.percentile(np.abs(residual), 95) / 1e6),
            "mcu_span_us": float(np.ptp(x)),
            "host_start_ns": min(int(t) for _, t in anchors),
            "host_stop_ns": max(int(t) for _, t in anchors),
        }
    )
    if int(inliers.sum()) < min_anchors:
        result["reason"] = "insufficient_fit_inliers"
    elif not np.isfinite(slope) or not 500.0 < slope < 1500.0:
        result["reason"] = "implausible_clock_slope"
    elif p95 is None or p95 > residual_limit_ms:
        result["reason"] = "clock_fit_residual_exceeds_limit"
    else:
        result.update(valid=True, reason="ok")
    return result


def _packet_segments(
    timing: Dict[str, np.ndarray],
    min_anchors: int,
    residual_limit_ms: float,
    max_late_packet_us: int,
) -> Tuple[Dict[int, Dict[str, Any]], List[Dict[str, Any]]]:
    packets: Dict[int, Dict[str, Any]] = {}
    segments: List[Dict[str, Any]] = []
    counts = Counter(int(v) for v in timing["packet_ref"])
    current = None
    high = None
    previous_sequences: Dict[int, int] = {}
    previous_type_times: Dict[int, int] = {}
    previous_host: Dict[Tuple[str, str], int] = {}
    seen_chunks: Dict[Tuple[str, str, int], Tuple[int, set]] = {}
    # Writer drains independent queues with force priority: H5 row order is NOT
    # receive order. packet_ref was assigned under the recorder input lock.
    for row in np.argsort(timing["packet_ref"], kind="stable"):
        ref = int(timing["packet_ref"][row])
        clock, connection = (_text(timing[k][row]) for k in ("clock_id", "connection_id"))
        raw = int(timing["last_mcu_time_us"][row])
        first = int(timing["first_mcu_time_us"][row])
        mono, chunk = (int(timing[k][row]) for k in ("rx_monotonic_ns", "rx_chunk_id"))
        if (
            ref <= 0
            or counts[ref] != 1
            or not int(timing["time_valid"][row])
            or not clock
            or not connection
            or mono <= 0
            or chunk <= 0
            or not 0 <= raw < MODULUS
            or not 0 <= first < MODULUS
        ):
            continue
        kind, seq = (int(timing[k][row]) for k in ("packet_type", "packet_seq"))
        boundary, ambiguous = "", False
        if current is None or (clock, connection) != (
            current["clock_id"],
            current["connection_id"],
        ):
            boundary = "clock_or_connection_start"
            previous_sequences = {}
        else:
            prior_seq = previous_sequences.get(kind)
            # Per-type tracking works with both a global and per-type uint32 seq.
            sequence_reset = prior_seq is not None and seq < prior_seq and prior_seq - seq < HALF
            delta = ((raw - (int(high) % MODULUS) + HALF) % MODULUS) - HALF
            if sequence_reset:
                boundary = "packet_sequence_reset"
                previous_sequences = {}
            elif kind in previous_type_times and int(high) + delta < previous_type_times[kind]:
                # Cross-type batches may legitimately arrive a little late. The
                # same stream going backwards without sequence-reset evidence is
                # ambiguous: robust fitting must not hide a timestamp reset.
                boundary, ambiguous = "ambiguous_same_type_time_regression", True
                previous_sequences = {}
            elif delta < -max_late_packet_us:
                boundary, ambiguous = "ambiguous_large_time_regression", True
                previous_sequences = {}
        host_key = (clock, connection)
        if mono < previous_host.get(host_key, mono):
            boundary, ambiguous = "ambiguous_receive_monotonic_regression", True
            previous_sequences = {}
        previous_host[host_key] = max(previous_host.get(host_key, mono), mono)
        if boundary:
            current = {
                "segment_id": len(segments),
                "clock_id": clock,
                "connection_id": connection,
                "boundary": boundary,
                "ambiguous": ambiguous,
                "packet_count": 0,
                "wrap_count": 0,
                "late_packet_count": 0,
                "metadata_errors": [],
                "chunks": {},
            }
            segments.append(current)
            previous_type_times = {}
            high, unwrapped = raw, raw
        else:
            delta = ((raw - (int(high) % MODULUS) + HALF) % MODULUS) - HALF
            unwrapped = int(high) + delta
            if unwrapped < int(high):
                current["late_packet_count"] += 1
            if unwrapped // MODULUS > int(high) // MODULUS:
                current["wrap_count"] += 1
            high = max(int(high), unwrapped)
        previous_sequences[kind] = seq
        previous_type_times[kind] = unwrapped
        chunk_key = (clock, connection, chunk)
        observed = seen_chunks.get(chunk_key)
        if observed is not None:
            if observed[0] != mono:
                for affected in observed[1] | {current["segment_id"]}:
                    segments[affected]["metadata_errors"].append("inconsistent_rx_chunk_timestamp")
            observed[1].add(current["segment_id"])
        else:
            seen_chunks[chunk_key] = (mono, {current["segment_id"]})
        span = (raw - first) % MODULUS
        if span > 10_000_000:  # A >10 s sample batch is ambiguous, not guessed.
            continue
        item = {
            "segment_id": current["segment_id"],
            "last_us": unwrapped,
            "first_us": unwrapped - span,
            "last_raw": raw,
        }
        packets[ref] = item
        current["packet_count"] += 1
        old = current["chunks"].get(chunk)
        # One serial read may complete several packets. Its timestamp observes
        # only the latest completed sample, not each earlier packet independently.
        if old is None or unwrapped >= old[0]:
            current["chunks"][chunk] = (unwrapped, mono)
    for segment in segments:
        candidates = list(segment.pop("chunks").values())
        segment["fit"] = _fit_clock(candidates, min_anchors, residual_limit_ms)
        if segment["ambiguous"]:
            segment["fit"].update(valid=False, reason="ambiguous_reset_boundary")
        if segment["metadata_errors"]:
            segment["metadata_errors"] = sorted(set(segment["metadata_errors"]))
            segment["fit"].update(valid=False, reason="inconsistent_rx_chunk_timestamp")
    return packets, segments


def _sample_times(
    raw: np.ndarray,
    refs: np.ndarray,
    packets: Dict[int, Dict[str, Any]],
    validity: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    times = np.full(len(raw), np.nan, dtype=np.float64)
    segments = np.full(len(raw), -1, dtype=np.int64)
    for index, (tick, ref) in enumerate(zip(raw, refs)):
        item = packets.get(int(ref))
        if item is None or (validity is not None and not int(validity[index])):
            continue
        tick = int(tick)
        if not 0 <= tick < MODULUS:
            continue
        time_us = int(item["last_us"]) - ((int(item["last_raw"]) - tick) % MODULUS)
        if int(item["first_us"]) <= time_us <= int(item["last_us"]):
            times[index], segments[index] = time_us, item["segment_id"]
    return times, segments


def build_alignment(
    input_h5: Path,
    frames_jsonl: Path,
    *,
    max_motion_gap_ms: float = 50.0,
    max_force_gap_ms: float = 20.0,
    min_anchors: int = 3,
    max_fit_residual_ms: float = 5.0,
    max_late_packet_us: int = 1_000_000,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    _validate_options(
        max_motion_gap_ms, max_force_gap_ms, min_anchors, max_fit_residual_ms, max_late_packet_us
    )
    frame_session, frames = _read_frames(frames_jsonl)
    with h5py.File(input_h5, "r") as h5:
        if _text(h5.attrs.get("timing_schema_version", "")) != SCHEMA:
            raise AlignmentError(
                "unsupported or missing timing schema; old H5 cannot be aligned without new raw timing metadata (no /state fallback)"
            )
        for group in ("/motion/raw", "/timing/serial_packets", "/force_sensor/fast"):
            if group not in h5:
                raise AlignmentError("missing timing group: " + group)
        session = _text(h5.attrs.get("session_id", ""))
        tg, mg, fg = (
            h5[name] for name in ("/timing/serial_packets", "/motion/raw", "/force_sensor/fast")
        )
        if "packet_ref" not in tg or "mcu_time_us" not in mg or "mcu_time_us" not in fg:
            raise AlignmentError("new raw timing datasets are incomplete")
        nt, nm, nf = len(tg["packet_ref"]), len(mg["mcu_time_us"]), len(fg["mcu_time_us"])
        timing = {
            name: _col(tg, name, nt)
            for name in (
                "packet_ref",
                "packet_seq",
                "packet_type",
                "first_mcu_time_us",
                "last_mcu_time_us",
                "clock_id",
                "connection_id",
                "rx_chunk_id",
                "rx_monotonic_ns",
                "time_valid",
            )
        }
        dropped_samples = _col(tg, "packet_dropped_samples", nt, 0)
        transport_drops = _col(tg, "transport_drop_count", nt, 0)
        motion_raw, motion_refs = _col(mg, "mcu_time_us", nm), _col(mg, "packet_ref", nm)
        motion_time_valid = _col(mg, "time_valid", nm, 0)
        pose, pose_valid = _col(mg, "sensor_pose", nm), _col(mg, "sensor_pose_valid", nm, 0)
        homed_mask, can_ready = _col(mg, "homed_mask", nm, 0), _col(mg, "can_ready", nm, 0)
        if pose.shape != (nm, 5):
            raise AlignmentError("/motion/raw/sensor_pose must have shape (N, 5)")
        force_raw, force_refs = _col(fg, "mcu_time_us", nf), _col(fg, "packet_ref", nf)
    packets, segments = _packet_segments(
        timing, min_anchors, max_fit_residual_ms, max_late_packet_us
    )
    mt, ms = _sample_times(motion_raw, motion_refs, packets, motion_time_valid)
    ft, fs = _sample_times(force_raw, force_refs, packets)
    count = len(frames)
    arrays: Dict[str, np.ndarray] = {
        "video_index": np.asarray([int(f.get("video_index", -1)) for f in frames], dtype=np.int64),
        "sdk_fid": np.asarray([int(f.get("sdk_fid", -1)) for f in frames], dtype=np.int64),
        "image_monotonic_ns": np.asarray(
            [int(f.get("frame_ready_monotonic_ns", 0)) for f in frames], dtype=np.uint64
        ),
        "image_unix_ns": np.asarray(
            [int(f.get("frame_ready_unix_ns", 0)) for f in frames], dtype=np.uint64
        ),
        "clock_id": np.asarray([str(f.get("clock_id", "")) for f in frames]),
        "image_segment_id": np.full(count, -1, dtype=np.int64),
        "segment_id": np.full(count, -1, dtype=np.int64),
        "mcu_time_us_estimated": np.full(count, np.nan),
        "t_segment_us": np.full(count, np.nan),
        "mapping_valid": np.zeros(count, dtype=np.uint8),
        "motion_valid": np.zeros(count, dtype=np.uint8),
        "force_valid": np.zeros(count, dtype=np.uint8),
        "valid": np.zeros(count, dtype=np.uint8),
        "reason": np.full(count, "missing_frame_timing", dtype="U80"),
        "motion_left_index": np.full(count, -1, dtype=np.int64),
        "motion_right_index": np.full(count, -1, dtype=np.int64),
        "motion_weight": np.full(count, np.nan),
        "motion_gap_us": np.full(count, np.nan),
        "sensor_pose": np.full((count, 5), np.nan),
        "force_start_index": np.full(count, -1, dtype=np.int64),
        "force_stop_index": np.full(count, -1, dtype=np.int64),
        "force_window_start_us": np.full(count, np.nan),
        "force_window_stop_us": np.full(count, np.nan),
        "motion_source_mcu_time_us": mt,
        "motion_source_segment_id": ms,
        "force_source_mcu_time_us": ft,
        "force_source_segment_id": fs,
    }
    session_reason = (
        "missing_session_id"
        if not session or not frame_session
        else ("session_mismatch" if session != frame_session else "")
    )
    previous_clock, image_segment, last_image_time = None, -1, {}
    segment_motion = {}
    segment_force = {}
    for segment in segments:
        sid = segment["segment_id"]
        mi, fi = np.flatnonzero(ms == sid), np.flatnonzero(fs == sid)
        segment_motion[sid] = mi[np.argsort(mt[mi], kind="stable")]
        segment_force[sid] = fi[np.argsort(ft[fi], kind="stable")]
    for index, frame in enumerate(frames):
        clock, mono = arrays["clock_id"][index], int(arrays["image_monotonic_ns"][index])
        if clock != previous_clock:
            image_segment += 1
            previous_clock = clock
        arrays["image_segment_id"][index] = image_segment
        if session_reason:
            arrays["reason"][index] = session_reason
            continue
        required = (
            "video_index",
            "sdk_fid",
            "frame_ready_monotonic_ns",
            "frame_ready_unix_ns",
            "clock_id",
        )
        if (
            any(name not in frame for name in required)
            or not clock
            or mono <= 0
            or int(arrays["image_unix_ns"][index]) <= 0
        ):
            continue
        if mono <= last_image_time.get(clock, -1):
            arrays["reason"][index] = "image_time_not_increasing"
            continue
        last_image_time[clock] = mono
        same_clock = [s for s in segments if s["clock_id"] == clock]
        if not same_clock:
            arrays["reason"][index] = "clock_id_mismatch"
            continue
        candidates = [
            s
            for s in same_clock
            if s["fit"].get("valid")
            and s["fit"]["host_start_ns"] <= mono <= s["fit"]["host_stop_ns"]
        ]
        if len(candidates) != 1:
            failed_here = [
                s
                for s in same_clock
                if not s["fit"].get("valid")
                and s["fit"].get("host_start_ns", mono + 1)
                <= mono
                <= s["fit"].get("host_stop_ns", mono - 1)
            ]
            arrays["reason"][index] = (
                "ambiguous_segment"
                if len(candidates) > 1
                else (
                    failed_here[0]["fit"]["reason"]
                    if failed_here
                    else "no_valid_clock_fit"
                    if not any(s["fit"].get("valid") for s in same_clock)
                    else "outside_clock_segment"
                )
            )
            continue
        segment = candidates[0]
        sid, fit = segment["segment_id"], segment["fit"]
        estimate = (
            fit["mcu_origin_us"]
            + ((mono - fit["monotonic_origin_ns"]) - fit["intercept_relative_ns"])
            / fit["slope_ns_per_us"]
        )
        arrays["segment_id"][index] = sid
        arrays["mcu_time_us_estimated"][index] = estimate
        arrays["t_segment_us"][index] = estimate - fit["mcu_origin_us"]
        arrays["mapping_valid"][index] = 1
        mi = segment_motion[sid]
        if not len(mi) or estimate < mt[mi[0]] or estimate > mt[mi[-1]]:
            arrays["reason"][index] = "outside_motion_range"
            continue
        pos = int(np.searchsorted(mt[mi], estimate, side="left"))
        if pos < len(mi) and abs(mt[mi[pos]] - estimate) < 1e-6:
            left = right = int(mi[pos])
        else:
            left, right = int(mi[pos - 1]), int(mi[pos])
        gap = float(mt[right] - mt[left])
        arrays["motion_left_index"][index], arrays["motion_right_index"][index] = left, right
        arrays["motion_gap_us"][index] = gap
        if gap > max_motion_gap_ms * 1000.0:
            arrays["reason"][index] = "motion_gap_exceeds_limit"
            continue
        if any((int(homed_mask[k]) & 7) != 7 or not int(can_ready[k]) for k in (left, right)):
            arrays["reason"][index] = "motion_not_homed_or_can_not_ready"
            continue
        if (
            not int(pose_valid[left])
            or not int(pose_valid[right])
            or not np.all(np.isfinite(pose[[left, right]]))
        ):
            arrays["reason"][index] = "missing_sensor_pose"
            continue
        weight = (estimate - mt[left]) / gap if gap else 0.0
        delta_pose = pose[right].astype(float) - pose[left].astype(float)
        delta_pose[3:] = (delta_pose[3:] + 180.0) % 360.0 - 180.0
        arrays["sensor_pose"][index] = pose[left] + weight * delta_pose
        arrays["motion_weight"][index], arrays["motion_valid"][index] = weight, 1
        arrays["reason"][index] = "force_window_unavailable"
    # Half-open adjacent image windows keep source force rows intact and allow
    # contiguous slicing. Invalid images and clock/reset boundaries are not bridged.
    for index in range(count):
        if not arrays["mapping_valid"][index]:
            continue
        sid, center = int(arrays["segment_id"][index]), arrays["mcu_time_us_estimated"][index]
        prev_ok = (
            index > 0
            and arrays["mapping_valid"][index - 1]
            and arrays["segment_id"][index - 1] == sid
            and arrays["image_segment_id"][index - 1] == arrays["image_segment_id"][index]
        )
        next_ok = (
            index + 1 < count
            and arrays["mapping_valid"][index + 1]
            and arrays["segment_id"][index + 1] == sid
            and arrays["image_segment_id"][index + 1] == arrays["image_segment_id"][index]
        )
        before = center - arrays["mcu_time_us_estimated"][index - 1] if prev_ok else None
        after = arrays["mcu_time_us_estimated"][index + 1] - center if next_ok else None
        if before is None and after is None:
            continue
        start = center - (before if before is not None else after) / 2.0
        stop = center + (after if after is not None else before) / 2.0
        arrays["force_window_start_us"][index], arrays["force_window_stop_us"][index] = start, stop
        fi = segment_force[sid]
        if not len(fi) or start < ft[fi[0]] or stop > ft[fi[-1]]:
            if arrays["motion_valid"][index]:
                arrays["reason"][index] = "outside_force_range"
            continue
        lo, hi = np.searchsorted(ft[fi], [start, stop], side="left")
        selected = fi[lo:hi]
        if not len(selected):
            if arrays["motion_valid"][index]:
                arrays["reason"][index] = "force_discontinuous_or_gap"
            continue
        contiguous = np.all(np.diff(selected) == 1)
        # Include the bracketing source samples when checking for an acquisition gap.
        support = ft[fi[max(0, lo - 1) : min(len(fi), hi + 1)]]
        gap_ok = len(support) >= 2 and np.all(np.diff(support) <= max_force_gap_ms * 1000.0)
        if not contiguous or not gap_ok:
            if arrays["motion_valid"][index]:
                arrays["reason"][index] = "force_discontinuous_or_gap"
            continue
        arrays["force_start_index"][index], arrays["force_stop_index"][index] = (
            int(selected[0]),
            int(selected[-1]) + 1,
        )
        arrays["force_valid"][index] = 1
        if arrays["motion_valid"][index]:
            arrays["valid"][index], arrays["reason"][index] = 1, "ok"
    report = {
        "schema_version": "offline_alignment_v1",
        "input_timing_schema_version": SCHEMA,
        "input_h5": str(input_h5),
        "frames_jsonl": str(frames_jsonl),
        "session_id": session,
        "frames_session_id": frame_session,
        "image_frames": count,
        "motion_rows": nm,
        "force_rows": nf,
        "timing_packets": nt,
        "valid_timing_packets": len(packets),
        "packet_reported_dropped_samples_sum": sum(int(v) for v in dropped_samples),
        "transport_drop_counter_max": max((int(v) for v in transport_drops), default=0),
        "motion_unhomed_rows": int(np.count_nonzero((homed_mask.astype(np.uint64) & 7) != 7)),
        "motion_can_not_ready_rows": int(np.count_nonzero(can_ready == 0)),
        "mapping_valid_frames": int(arrays["mapping_valid"].sum()),
        "motion_valid_frames": int(arrays["motion_valid"].sum()),
        "force_valid_frames": int(arrays["force_valid"].sum()),
        "valid_frames": int(arrays["valid"].sum()),
        "reason_counts": dict(Counter(str(v) for v in arrays["reason"])),
        "max_motion_gap_ms": max_motion_gap_ms,
        "max_force_gap_ms": max_force_gap_ms,
        "max_fit_residual_ms": max_fit_residual_ms,
        "minimum_independent_anchors": min_anchors,
        "max_late_packet_us": max_late_packet_us,
        "segments": segments,
        "force_index_convention": "zero-based original /force_sensor/fast rows; [start, stop), -1 invalid",
        "pose_columns": ["x_mm", "y_mm", "z_mm", "yaw_deg", "pitch_deg"],
        "pose_interpolation": "linear position; shortest angular difference in degrees",
        "quality_note": DELAY_NOTE,
        "source_files_opened_read_only": True,
    }
    fid_steps = np.diff(arrays["sdk_fid"])
    report["sdk_fid_forward_gap_count"] = int(np.count_nonzero(fid_steps > 1))
    report["sdk_fid_missing_frames_inferred"] = sum(int(v) - 1 for v in fid_steps if v > 1)
    report["sdk_fid_duplicate_count"] = int(np.count_nonzero(fid_steps == 0))
    report["sdk_fid_backward_count"] = int(np.count_nonzero(fid_steps < 0))
    return arrays, report


def align_session(
    input_h5: Path, frames_jsonl: Optional[Path], output_dir: Path, **options: Any
) -> Dict[str, Any]:
    input_h5, output_dir = Path(input_h5).resolve(), Path(output_dir).resolve()
    frames_jsonl = (
        Path(frames_jsonl).resolve()
        if frames_jsonl
        else input_h5.with_name("." + input_h5.stem + ".daimon.frames.jsonl")
    )
    outputs = [output_dir / "alignment.npz", output_dir / "alignment_report.json"]
    if any(path.exists() for path in outputs):
        raise AlignmentError("output already exists; choose a new output directory (no overwrite)")
    arrays, report = build_alignment(input_h5, frames_jsonl, **options)
    output_dir.mkdir(parents=True, exist_ok=True)
    with outputs[0].open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    with outputs[1].open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5", type=Path, required=True)
    parser.add_argument("--frames-jsonl", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-motion-gap-ms", type=float, default=50.0)
    parser.add_argument("--max-force-gap-ms", type=float, default=20.0)
    parser.add_argument("--min-anchors", type=int, default=3)
    parser.add_argument("--max-fit-residual-ms", type=float, default=5.0)
    parser.add_argument("--max-late-packet-us", type=int, default=1_000_000)
    args = parser.parse_args(argv)
    try:
        _validate_options(
            args.max_motion_gap_ms,
            args.max_force_gap_ms,
            args.min_anchors,
            args.max_fit_residual_ms,
            args.max_late_packet_us,
        )
    except AlignmentError as exc:
        parser.error(str(exc))
    try:
        report = align_session(
            args.input_h5,
            args.frames_jsonl,
            args.output_dir,
            max_motion_gap_ms=args.max_motion_gap_ms,
            max_force_gap_ms=args.max_force_gap_ms,
            min_anchors=args.min_anchors,
            max_fit_residual_ms=args.max_fit_residual_ms,
            max_late_packet_us=args.max_late_packet_us,
        )
    except (AlignmentError, OSError, ValueError) as exc:
        print("Alignment unavailable: " + str(exc), file=sys.stderr)
        return 2
    print(
        "Aligned %d/%d frames; outputs: %s"
        % (report["valid_frames"], report["image_frames"], args.output_dir)
    )
    print(DELAY_NOTE)
    return 0 if report["valid_frames"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
