"""Frozen phase detection and 20 ms piecewise-linear integration."""

import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import hashlib
import itertools
import json

import h5py
import numpy as np

from leatherlib.io import clock_report

DT = 0.020
VERSION = "published_phase_detection_v1"
DEST = None


def embedded_times(meta):
    with h5py.File(meta["h5_path"], "r") as h:
        return {
            group + "_source_" + name: h[group + "/" + key][:]
            for group in ("motion", "force")
            for name, key in [("mcu_time_us", "time_us"), ("segment_id", "segment_id")]
        }


def jclean(x):
    if isinstance(x, dict):
        return {str(k): jclean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jclean(v) for v in x]
    if isinstance(x, np.ndarray):
        return jclean(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    return x


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(jclean(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def target_force(c):
    return 0.5 if c in (1, 2, 5, 6, 9, 11) else (4.0 if c <= 12 else 1.0)


def expected(c):
    if c <= 8:
        return [
            ("slide_out", "slide", 0 if c <= 4 else 1, 1),
            ("slide_back", "slide", 0 if c <= 4 else 1, -1),
        ]
    if c in (9, 10):
        return [
            (f"P{p}_{d}", "twist", 3, sign)
            for p in range(1, 4)
            for d, sign in (("out", -1), ("back", 1))
        ]
    if c in (11, 12):
        return [(f"P{p}", "press", 2, 0) for p in range(1, 4)]
    if c == 13:
        return [("S1_slide_X", "slide", 0, 1)]
    if c == 14:
        return [
            ("S1_twist_out", "twist", 3, -1),
            ("S2_twist_back", "twist", 3, 1),
            ("S3_slide_Y", "slide", 1, 1),
        ]
    if c == 15:
        return [
            ("S1_slide_X", "slide", 0, 1),
            ("S2_twist_out", "twist", 3, -1),
            ("S3_twist_back", "twist", 3, 1),
        ]
    raise ValueError(c)


def text(v):
    return v.decode("utf-8") if isinstance(v, bytes) else str(v)


def ordered_unique(t, values):
    order = np.argsort(t, kind="stable")
    t, values = np.asarray(t)[order], np.asarray(values)[order]
    if not len(t):
        return t, values
    keep = np.r_[True, np.diff(t) > 0]
    return t[keep], values[keep]


def integrate_bins(t, values, edges, max_gap):
    """Exact piecewise-linear time integrals; never bridge an unsupported gap."""
    t, values = ordered_unique(t, values)
    values = np.asarray(values, float)
    was_1d = values.ndim == 1
    if was_1d:
        values = values[:, None]
    n, p = len(edges) - 1, values.shape[1]
    result = np.full((n, p), np.nan)
    if len(t) < 2:
        return result[:, 0] if was_1d else result
    good = (np.diff(t) > 0) & (np.diff(t) <= max_gap + 1e-10)
    good &= np.isfinite(values[:-1]).all(axis=1) & np.isfinite(values[1:]).all(axis=1)
    area = (values[:-1] + values[1:]) * 0.5 * np.diff(t)[:, None]
    area[~good] = 0
    primitive = np.vstack((np.zeros((1, p)), np.cumsum(area, axis=0)))
    bad_prefix = np.r_[0, np.cumsum(~good)]
    l = np.searchsorted(t, edges[:-1], side="right") - 1
    r = np.searchsorted(t, edges[1:], side="left") - 1
    # Endpoint equality: the interval ending exactly at t[k] uses edge k-1.
    valid = (l >= 0) & (r >= 0) & (l < len(t) - 1) & (r < len(t) - 1)
    ii = np.flatnonzero(valid)
    if ii.size:
        li, ri = l[ii], r[ii]
        supported = (bad_prefix[ri + 1] - bad_prefix[li]) == 0
        ii = ii[supported]
        li = l[ii]
        ri = r[ii]
        if ii.size:

            def at(x, ix):
                dt = x - t[ix]
                slopes = (values[ix + 1] - values[ix]) / (t[ix + 1] - t[ix])[:, None]
                return primitive[ix] + values[ix] * dt[:, None] + 0.5 * slopes * dt[:, None] ** 2

            result[ii] = (at(edges[ii + 1], ri) - at(edges[ii], li)) / np.diff(edges)[ii, None]
    return result[:, 0] if was_1d else result


def window_means(t, values, a, b, max_gap):
    edges = np.r_[np.arange(a, b, DT), b]
    if len(edges) < 2:
        return np.full(
            np.asarray(values).shape[-1] if np.asarray(values).ndim > 1 else 1, np.nan
        ), 0.0
    bins = integrate_bins(t, values, edges, max_gap)
    if bins.ndim == 1:
        bins = bins[:, None]
    good = np.isfinite(bins).all(axis=1)
    width = np.diff(edges)
    coverage = width[good].sum() / (b - a)
    means = (
        np.average(bins[good], weights=width[good], axis=0)
        if good.any()
        else np.full(bins.shape[1], np.nan)
    )
    return means, float(coverage)


def runs(mask):
    d = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def motion_events(t, pose, sid, axis, kind):
    if len(t) < 5:
        return []
    y = pose[:, axis]
    # A centred 100-ms secant, evaluated on native motion rows.
    left, right = t - 0.050, t + 0.050
    velocity = (np.interp(right, t, y) - np.interp(left, t, y)) / 0.100
    velocity[(left < t[0]) | (right > t[-1])] = np.nan
    # Prevent the secant from spanning a motion-source gap >50 ms.
    for k in np.flatnonzero(np.diff(t) > 0.050):
        velocity[(t >= t[k] - 0.050) & (t <= t[k + 1] + 0.050)] = np.nan
    threshold, min_amp, min_duration = (0.2, 20.0, 5.0) if kind == "slide" else (1.0, 15.0, 1.0)
    out = []
    for sign in (1, -1):
        rr = runs(sign * velocity > threshold)
        merged = []
        for a, b in rr:
            if merged and t[a] - t[merged[-1][1]] <= 0.080 + 1e-10:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        for a, b in merged:
            duration, amplitude = float(t[b] - t[a]), float(y[b] - y[a])
            if duration > min_duration and sign * amplitude > min_amp:
                out.append(
                    {
                        "segment_id": sid,
                        "kind": kind,
                        "axis": axis,
                        "sign": sign,
                        "t0_s": float(t[a]),
                        "t1_s": float(t[b]),
                        "duration_s": duration,
                        "motion_amplitude": abs(amplitude),
                        "signed_amplitude": amplitude,
                        "motion_start_value": float(y[a]),
                        "motion_stop_value": float(y[b]),
                        "mean_speed": abs(amplitude) / duration,
                        "window_method": "native_motion_event",
                    }
                )
    return sorted(out, key=lambda q: q["t0_s"])


def translation_command_events(t, pose, step_pos, step_target, source_rows, sid, axis):
    """Keep one complete recorded step command together despite pauses/source gaps.

    Step counts locate the command's actual-motion envelope only.  Reported
    geometry and curve values remain the recorded sensor_pose coordinates.
    """
    if len(t) < 3:
        return []
    actual, target = step_pos[:, axis], step_target[:, axis]
    changes = np.flatnonzero(np.diff(target) != 0) + 1
    events = []
    for number, begin in enumerate(changes):
        stop = int(changes[number + 1]) if number + 1 < len(changes) else len(t)
        # The first delta can occur on the same native row as the new target.
        moving = np.flatnonzero(np.diff(actual[begin - 1 : stop]) != 0) + begin
        if not len(moving):
            continue
        first, last = int(moving[0]), int(moving[-1])
        start = first - 1
        attained = np.flatnonzero(actual[begin:stop] == target[begin]) + begin
        reached = bool(len(attained))
        end = int(attained[0]) if reached else last
        if end <= start:
            continue
        duration = float(t[end] - t[start])
        amplitude = float(pose[end, axis] - pose[start, axis])
        # These distinguish major scripted translations from setup/repositioning.
        # Neither target attainment nor force enters this inclusion decision.
        if duration <= 5.0 or abs(amplitude) <= 20.0:
            continue
        events.append(
            {
                "segment_id": sid,
                "kind": "slide",
                "axis": axis,
                "sign": int(np.sign(amplitude)),
                "t0_s": float(t[start]),
                "t1_s": float(t[end]),
                "duration_s": duration,
                "motion_amplitude": abs(amplitude),
                "signed_amplitude": amplitude,
                "motion_start_value": float(pose[start, axis]),
                "motion_stop_value": float(pose[end, axis]),
                "mean_speed": abs(amplitude) / duration,
                "window_method": "step_target_actual_step_motion_envelope",
                "source_motion_start_index": int(source_rows[start]),
                "source_motion_stop_index": int(source_rows[end]),
                "command_source_index": int(source_rows[begin]),
                "command_epoch_stop_source_index": int(source_rows[stop - 1]),
                "step_position_start": int(actual[start]),
                "step_position_stop": int(actual[end]),
                "step_target_previous": int(target[begin - 1]),
                "step_target_new": int(target[begin]),
                "command_direction_sign": int(np.sign(target[begin] - target[begin - 1])),
                "reached_target": reached,
            }
        )
    return events


def command_bridge(group, report, unix_seconds):
    """Local Unix-to-monotonic bridge followed by the valid same-clock fit inverse."""
    mono = np.asarray(group["rx_monotonic_ns"][:], np.int64)
    unix = np.asarray(group["rx_unix_ns"][:], np.int64)
    clocks = np.asarray([text(x) for x in group["clock_id"][:]])
    conn = np.asarray([text(x) for x in group["connection_id"][:]])
    chunk = np.asarray(group["rx_chunk_id"][:], np.int64)
    # Integer epoch subtraction avoids loss of precision at Unix-ns scale.
    command_unix = int(Decimal(str(unix_seconds)) * Decimal(1000000000))
    candidates = []
    for segment in report["segments"]:
        fit = segment["fit"]
        if not fit.get("valid"):
            continue
        clock = segment["clock_id"]
        good = (
            (clocks == clock)
            & (conn == str(segment["connection_id"]))
            & (mono > 0)
            & (unix > 0)
            & (chunk > 0)
        )
        ix = np.flatnonzero(good)
        unique = {}
        for i in ix:
            key = int(chunk[i])
            pair = (int(mono[i]), int(unix[i]))
            if key in unique and unique[key] != pair:
                raise ValueError("inconsistent_rx_chunk_bridge")
            unique[key] = pair
        pairs = sorted(unique.values())
        if len(pairs) < 2:
            continue
        mm = np.asarray([p[0] for p in pairs], np.int64)
        uu = np.asarray([p[1] for p in pairs], np.int64)
        jj = np.flatnonzero(
            (uu[:-1] <= command_unix)
            & (command_unix <= uu[1:])
            & (uu[1:] > uu[:-1])
            & (mm[1:] > mm[:-1])
        )
        mapped = []
        for j in jj:
            m = int(mm[j]) + (command_unix - int(uu[j])) * (int(mm[j + 1]) - int(mm[j])) / (
                int(uu[j + 1]) - int(uu[j])
            )
            if fit["host_start_ns"] <= m <= fit["host_stop_ns"]:
                us = (
                    fit["mcu_origin_us"]
                    + ((m - fit["monotonic_origin_ns"]) - fit["intercept_relative_ns"])
                    / fit["slope_ns_per_us"]
                )
                mapped.append(
                    (int(segment["segment_id"]), float(us / 1e6), float(m), int(uu[j + 1] - uu[j]))
                )
        # Exact command equality with an anchor gives the same result from two adjacent intervals.
        unique_map = {(s, round(ts, 9)): (s, ts, m, span) for s, ts, m, span in mapped}
        candidates.extend(unique_map.values())
    if len(candidates) != 1:
        raise ValueError("command_bridge_not_unique_or_outside_support")
    return candidates[0]


def press_events(execution, packets, report):
    messages = execution.get("messages", [])
    opened, windows = None, []
    for m in sorted(messages, key=lambda v: v.get("ts", 0)):
        if m.get("source") != "tx":
            continue
        s = m.get("text", "").strip()
        if s == "FORCE HYBRID":
            if opened is not None:
                raise ValueError("unpaired_hybrid")
            opened = m
        elif s == "FORCE STOP" and opened is not None:
            sa, a, ma, ba = command_bridge(packets, report, opened["ts"])
            sb, b, mb, bb = command_bridge(packets, report, m["ts"])
            if sa != sb or b <= a:
                raise ValueError("press_command_cross_segment_or_nonpositive")
            windows.append(
                {
                    "segment_id": sa,
                    "kind": "press",
                    "axis": 2,
                    "sign": 0,
                    "t0_s": a,
                    "t1_s": b,
                    "duration_s": b - a,
                    "motion_amplitude": np.nan,
                    "signed_amplitude": np.nan,
                    "motion_start_value": np.nan,
                    "motion_stop_value": np.nan,
                    "mean_speed": np.nan,
                    "hybrid_tx_unix": opened["ts"],
                    "stop_tx_unix": m["ts"],
                    "hybrid_mono_ns": ma,
                    "stop_mono_ns": mb,
                    "bridge_max_anchor_span_ms": max(ba, bb) / 1e6,
                    "window_method": "host_command_hybrid_to_stop",
                }
            )
            opened = None
    return windows


def process_record(meta, force=False):
    rid = meta["record_id"]
    folder = DEST / "records" / rid
    folder.mkdir(parents=True, exist_ok=True)
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fingerprint = hashlib.sha256(
        json.dumps([VERSION, code_hash, DT, meta["h5_sha256"]]).encode()
    ).hexdigest()
    cached = folder / "stages.json"
    if cached.exists() and not force:
        j = json.loads(cached.read_text(encoding="utf-8"))
        if j.get("fingerprint") == fingerprint:
            return j
    c = int(meta["source_protocol_ordinal"])
    with h5py.File(meta["h5_path"], "r") as h:
        report = clock_report(h)
    aa = embedded_times(meta)
    fit_ids = [int(s["segment_id"]) for s in report["segments"] if s["fit"].get("valid")]
    mt = np.asarray(aa["motion_source_mcu_time_us"], float) / 1e6
    ms = np.asarray(aa["motion_source_segment_id"], int)
    ft = np.asarray(aa["force_source_mcu_time_us"], float) / 1e6
    fs = np.asarray(aa["force_source_segment_id"], int)
    base = {
        k: meta.get(k)
        for k in (
            "record_id",
            "material_id",
            "material_name",
            "source_protocol_ordinal",
            "attempt",
            "selected",
            "accepted_repeat_index",
            "script_state",
            "execution_status",
        )
    }
    base.update(target_force_n=target_force(c))
    with h5py.File(meta["h5_path"], "r") as container:
        h = container
        mg, fg = h["motion"], h["force"]
        pose = np.asarray(mg["pose"][:], float)
        step_pos = np.asarray(mg["control/step_pos"][:], np.int64)
        step_target = np.asarray(mg["control/step_target"][:], np.int64)
        mv = (
            np.isfinite(mt)
            & np.isin(ms, fit_ids)
            & (mg["time_valid"][:] != 0)
            & (mg["pose_valid"][:] != 0)
            & np.isfinite(pose).all(axis=1)
        )
        world = np.asarray(fg["world"][:], float)
        fv = np.isfinite(ft) & np.isin(fs, fit_ids) & np.isfinite(world).all(axis=1)
        yaw_check = np.abs(pose[mv, 3] + np.asarray(mg["control/can_pos"][:], float)[mv, 2] / 100.0)
        motion_by_segment, force_by_segment, candidates = {}, {}, []
        for sid in fit_ids:
            im = mv & (ms == sid)
            iff = fv & (fs == sid)
            mt_s, pp = ordered_unique(mt[im], pose[im])
            _, step_rows = ordered_unique(
                mt[im], np.column_stack((step_pos[im], step_target[im], np.flatnonzero(im)))
            )
            ft_s, ww = ordered_unique(ft[iff], world[iff])
            motion_by_segment[sid] = (mt_s, pp)
            force_by_segment[sid] = (ft_s, ww)
            specs = expected(c)
            for kind, axis in sorted(set((x[1], x[2]) for x in specs if x[1] != "press")):
                if kind == "slide":
                    candidates.extend(
                        translation_command_events(
                            mt_s,
                            pp,
                            step_rows[:, :3],
                            step_rows[:, 3:6],
                            step_rows[:, 6],
                            sid,
                            axis,
                        )
                    )
                else:
                    candidates.extend(motion_events(mt_s, pp, sid, axis, kind))
        candidates.sort(key=lambda x: (x["segment_id"], x["t0_s"]))
        error = ""
        if c in (11, 12):
            try:
                execution = json.loads(Path(meta["execution_path"]).read_text(encoding="utf-8"))
                candidates = press_events(execution, h["frames/clock/packets"], report)
            except Exception as e:
                error = str(e)
                candidates = []
        specs = expected(c)
        sequence_complete = len(candidates) == len(specs)
        rows, arrays = [], {}
        for index, (stage_name, kind, axis, sign) in enumerate(specs):
            row = {
                **base,
                "stage": stage_name,
                "stage_index": index + 1,
                "kind": kind,
                "axis": axis,
                "expected_sign": sign,
                "motion_target": 45.0 if kind == "twist" else (40.0 if kind == "slide" else np.nan),
                "motion_unit": "deg" if kind == "twist" else "mm",
                "detected": False,
                "reason": "",
            }
            if not sequence_complete:
                row["reason"] = (
                    error
                    or f"event_count_{len(candidates)}_expected_{len(specs)}_ordinal_ambiguous"
                )
                rows.append(row)
                continue
            event = candidates[index]
            if event["kind"] != kind or event["axis"] != axis or event["sign"] != sign:
                row["reason"] = "event_kind_axis_or_direction_mismatch"
                rows.append(row)
                continue
            row.update(event)
            row["detected"] = True
            sid, a, b = event["segment_id"], event["t0_s"], event["t1_s"]
            tt, pp = motion_by_segment[sid]
            tf, ww = force_by_segment[sid]
            force_values = np.column_stack(
                (-ww[:, 2], np.hypot(ww[:, 0], ww[:, 1]), np.abs(ww[:, 5]))
            )
            means, support = window_means(tf, force_values, a, b, 0.020)
            row.update(
                mean_fn_n=float(means[0]),
                mean_ft_n=float(means[1]),
                mean_abs_mz=float(means[2]),
                force_support_fraction=support,
            )
            n = int(np.floor((b - a + 1e-10) / DT))
            edges = a + np.arange(n + 1) * DT
            fbin = integrate_bins(tf, force_values[:, 0], edges, 0.020)
            mrelative = pp[:, axis] - np.interp(a, tt, pp[:, axis])
            mbin = (
                integrate_bins(tt, mrelative, edges, 0.050)
                if kind != "press"
                else np.full(n, np.nan)
            )
            row.update(
                full_bins=n,
                force_valid_bins=int(np.isfinite(fbin).sum()),
                motion_valid_bins=int(np.isfinite(mbin).sum()),
            )
            # A low coverage curve remains visible; means are not treated as valid across >5% unsupported time.
            row["feature_valid"] = support >= 0.95
            if not row["feature_valid"]:
                row["reason"] = "force_time_support_below_95pct"
            arrays[f"{stage_name}__fn"] = fbin
            arrays[f"{stage_name}__motion"] = mbin
            arrays[f"{stage_name}__time"] = (np.arange(n) + 0.5) * DT
            rows.append(row)
    result = {
        "fingerprint": fingerprint,
        "meta": base,
        "rows": rows,
        "candidates": candidates,
        "yaw_motor_sign_max_abs_diff_deg": float(np.max(yaw_check)) if yaw_check.size else None,
        "fit_valid_segments": fit_ids,
        "valid_motion_rows": int(mv.sum()),
        "valid_force_rows": int(fv.sum()),
    }
    np.savez_compressed(folder / "curves.npz", **arrays)
    write_json(cached, result)
    return result


def basic_summary(values, target=None):
    a = np.asarray(values, float)
    out = {"n": len(a), "mean": np.nan, "sd": np.nan, "cv_pct": np.nan, "sd_target_pct": np.nan}
    if len(a) >= 2 and np.isfinite(a).all():
        out["mean"], out["sd"] = float(a.mean()), float(a.std(ddof=1))
        if np.all(a > 0) and a.mean() > 0:
            out["cv_pct"] = 100 * out["sd"] / out["mean"]
        if target:
            out["sd_target_pct"] = 100 * out["sd"] / target
    return out


def rms_pairs(curves):
    if len(curves) < 3:
        return np.nan, 0, 0
    n = min(map(len, curves))
    if n == 0:
        return np.nan, 0, 0
    cc = np.vstack([x[:n] for x in curves])
    good = np.isfinite(cc).all(axis=0)
    if not good.any():
        return np.nan, n, 0
    squared = [
        np.mean((cc[i, good] - cc[j, good]) ** 2)
        for i, j in itertools.combinations(range(len(cc)), 2)
    ]
    return float(np.sqrt(np.mean(squared))), n, int(good.sum())
