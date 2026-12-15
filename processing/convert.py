"""Lossless projection of the LeatherLib 4 acquisition layout onto the public HDF5 schema."""

import csv
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np

CONTROL = (
    "step_pos step_target can_pos can_target can_vel can_torque can_cmd_torque "
    "force_iq_bias force_iq_feedforward force_iq_normal force_iq_pitch force_iq_sensor"
).split()
MOTION = (
    "packet_ref homed_mask can_ready frame_seq sensor_status sensor_type tick_ms time_valid".split()
)
FORCE = "raw world status packet_ref seq package_no packet_dropped_samples".split()
PACKETS = (
    "packet_ref packet_seq packet_type first_mcu_time_us last_mcu_time_us "
    "rx_chunk_id rx_monotonic_ns rx_unix_ns time_valid packet_dropped_samples "
    "transport_drop_count sample_count packet_version"
).split()
FRAME = (
    "video_index sdk_fid image_monotonic_ns image_unix_ns image_segment_id segment_id "
    "mcu_time_us_estimated t_segment_us mapping_valid valid motion_valid force_valid reason "
    "motion_left_index motion_right_index motion_weight motion_gap_us force_start_index "
    "force_stop_index force_window_start_us force_window_stop_us"
).split()
PARAMS = (
    "max_motion_gap_ms max_force_gap_ms max_fit_residual_ms minimum_independent_anchors max_late_packet_us"
).split()
FITS = (
    "valid mcu_origin_us monotonic_origin_ns slope_ns_per_us intercept_relative_ns "
    "host_start_ns host_stop_ns anchor_count inlier_count rejected_anchor_count "
    "inlier_residual_p95_ms all_residual_p95_ms mcu_span_us"
).split()
SCAN = {
    "xyz_mm": ("point_cloud_xyz_mm", "point_cloud_xyz_mm"),
    "grid/x_axis_mm": ("profile/x_axis_mm", "x_mm"),
    "grid/x_lines_mm": ("profile/x_mm", "x_lines_mm"),
    "grid/y_axis_mm": ("profile/y_mm", "y_mm"),
    "grid/z_mm": ("profile/height_mm", "z_mm"),
    "grid/sdk_y_mm": ("profile/sdk_y_mm", "sdk_y_mm"),
}
for (
    key
) in "valid_mask brightness_u8 brightness_line_valid device_time_ms frame_id frame_valid".split():
    SCAN["grid/" + key] = ("profile/" + key, key)


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


def readcsv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def readjson(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def key(row):
    return f"{row['specimen_id']}_{row['condition_code']}_r{int(row['repeat_index']):02d}"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require_equal(x, y, field):
    check(x.shape == y.shape and np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"), field)


def put(g, k, v):
    data = np.asarray(v)
    if data.dtype.kind in "OU":
        data = np.asarray(data, dtype="S")
    if k.split("/")[-1].endswith("valid"):
        check(np.all((data == 0) | (data == 1)), k)
        data = data.astype(bool)
    opt = (
        {"compression": "gzip", "compression_opts": 2, "shuffle": True, "fletcher32": True}
        if data.nbytes >= 1024
        else {}
    )
    return g.create_dataset(k, data=data, **opt)


def as_text(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def trial_h5(raw, frames_data, report, r):
    out = io.BytesIO()
    with h5py.File(io.BytesIO(raw), "r") as h, h5py.File(out, "w") as g:
        n, m, f = (int(r[k]) for k in ("image_frames", "motion_rows", "force_rows"))
        check(
            str(h.attrs["source_session_id"])
            == report["session_id"]
            == report["frames_session_id"]
            == r["source_session_id"],
            "mixed input sessions",
        )
        check(h.attrs["specimen_id"] == r["specimen_id"], "specimen mismatch")
        g.attrs.update(
            schema_version="1.0",
            specimen_id=r["specimen_id"],
            condition_code=r["condition_code"],
            repeat_index=int(r["repeat_index"]),
        )
        a = h["timestamps/alignment"]
        u = h["motion/native"]
        b = h["force/native"]
        c = h["timestamps/serial_packets"]
        names = {}

        def label(field, v):
            token = as_text(v)
            table = names.setdefault(field, {})
            return table.setdefault(token, field[0] + str(len(table))) if token else ""

        for group, source, fields, length in [
            ("force", b, FORCE, f),
            ("motion", u, MOTION, m),
            ("motion/control", u, CONTROL, m),
            ("frames", a, FRAME, n),
            ("frames/clock/packets", c, PACKETS, len(c["packet_ref"])),
        ]:
            for name in fields:
                check(len(source[name]) == length, (group, name))
                put(g, group + "/" + name, source[name][:])
        for group, source in [("motion", u), ("force", b)]:
            put(g, group + "/tick_us", source["mcu_time_us"][:])
            put(g, group + "/time_us", a[group + "_source_mcu_time_us"][:])
            put(g, group + "/segment_id", a[group + "_source_segment_id"][:])
        put(g, "motion/pose", u["sensor_pose"][:])
        put(g, "motion/pose_valid", u["sensor_pose_valid"][:])
        put(g, "frames/pose", a["sensor_pose"][:])
        for name in ("clock_id", "connection_id"):
            put(g, "frames/clock/packets/" + name, [label(name, x) for x in c[name][:]])
        put(g, "frames/clock_id", [label("clock_id", x) for x in a["clock_id"][:]])
        seq = []
        for line in frames_data.decode("utf-8-sig").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("type") == "frame":
                check(obj["video_index"] == len(seq), "frame index")
                seq.append(obj["frame_seq"] if obj.get("frame_seq") is not None else -1)
        check(len(seq) == n, "frame count")
        put(g, "frames/frame_seq", np.asarray(seq, dtype="i8"))
        params = g["frames/clock"].attrs
        params["timing_schema_version"] = h["acquisition"].attrs["timing_schema_version"]
        for k in PARAMS:
            params[k] = report[k]
        seg = report["segments"]
        check(len(seg) > 0, "no clock segment")
        for k in ["clock_id", "connection_id"]:
            put(g, "frames/clock/" + k, [label(k, row[k]) for row in seg])
        put(g, "frames/clock/segment_id", [x["segment_id"] for x in seg])
        put(g, "frames/clock/boundary", [x.get("boundary", "unspecified") for x in seg])
        for k in FITS:
            default = False if k == "valid" else np.nan
            put(
                g,
                "frames/clock/" + k,
                [x["fit"].get(k, default) if x["fit"].get(k) is not None else default for x in seg],
            )
        g["motion/control"].attrs.update(
            row_axis="/motion/time_us", step_units="raw steps", can_units="native controller units"
        )
        g["motion/pose"].attrs["columns"] = "x_mm,y_mm,z_mm,yaw_deg,pitch_deg"
        g["frames/pose"].attrs["columns"] = "x_mm,y_mm,z_mm,yaw_deg,pitch_deg"
        g["force"].attrs["columns"] = "Fx_N,Fy_N,Fz_N,Mx_Nm,My_Nm,Mz_Nm"
        g["frames"].attrs["force_slice"] = "zero-based [start,stop), exclusive stop"
        g["frames"].attrs["image_time"] = "software image-ready observation"
        for k in CONTROL:
            d = g["motion/control/" + k]
            check(d.dtype == u[k].dtype, k)
            require_equal(u[k][:], d[:], k)
        for dst, original in [
            ("force/world", b["world"]),
            ("force/raw", b["raw"]),
            ("motion/pose", u["sensor_pose"]),
            ("frames/pose", a["sensor_pose"]),
        ]:
            require_equal(original[:], g[dst][:], dst)
        check(
            g["motion/pose"].shape == (m, 5)
            and g["frames/pose"].shape == (n, 5)
            and g["force/world"].shape == (f, 6),
            "shape",
        )
        for k in ("step_pos", "step_target", "can_pos"):
            check(g["motion/control/" + k].shape == (m, 3), k)
        check(np.array_equal(g["frames/video_index"][:], np.arange(n)), "frame order")
        ok = g["frames/valid"][:]
        check(ok.sum() == int(r["time_valid_frames"]), "time support")
        lo, hi = g["frames/force_start_index"][:][ok], g["frames/force_stop_index"][:][ok]
        check(np.all((lo >= 0) & (lo < hi) & (hi <= f)), "force interval")
        lft, rgt = g["frames/motion_left_index"][:][ok], g["frames/motion_right_index"][:][ok]
        check(np.all((lft >= 0) & (lft <= rgt) & (rgt < m)), "motion interval")
    return out.getvalue()


def scan_h5(raw, npz_bytes, sid, idx):
    out = io.BytesIO()
    with (
        h5py.File(io.BytesIO(raw), "r") as native,
        np.load(io.BytesIO(npz_bytes), allow_pickle=False) as arrays,
        h5py.File(out, "w") as g,
    ):
        g.attrs.update(
            schema_version="1.0",
            specimen_id=sid,
            scan_index=idx,
            coordinate_frame="profiler",
            length_unit="mm",
        )
        for dst, (src, public) in SCAN.items():
            value = native["profiler/" + src][:]
            require_equal(value, arrays[public], sid + "/" + dst)
            put(g, dst, value)
        check(g["xyz_mm"].shape[1] == 3, "XYZ")
        check(g["grid/valid_mask"].shape == g["grid/z_mm"].shape, "mask")
    return out.getvalue()
