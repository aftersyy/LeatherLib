"""Synthetic end-to-end fixtures. All temporary inputs are generated in memory."""

import io
import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from leatherlib import frame
from processing.align_session import SCHEMA, build_alignment
from processing.build_release import paths, select, trial_row
from processing.convert import CONTROL, FORCE, MOTION, PACKETS, SCAN, scan_h5, trial_h5
from processing.recompute_alignment import compare


def synthetic():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        native = root / "in.h5"
        lines = root / "frames.jsonl"
        size = 85
        refs = np.arange(1, size + 1, dtype=np.uint64)
        us = refs * 1000
        mono = us * 1000 + 900000000
        origin = 1700000000000000000
        obs = [dict(type="meta", session_id="unit-test")]
        for i, j in enumerate((0, 15, 35, 55, 75)):
            t = int(mono[j]) + 200000
            obs.append(
                dict(
                    type="frame",
                    frame_seq=i,
                    sdk_fid=i,
                    video_index=i,
                    frame_ready_monotonic_ns=t,
                    frame_ready_unix_ns=origin + t,
                    clock_id="test-clock",
                )
            )
        lines.write_text("".join(json.dumps(r) + "\n" for r in obs), encoding="utf8")
        with h5py.File(native, "w") as x:
            x.attrs.update(timing_schema_version=SCHEMA, session_id="unit-test")
            m = x.create_group("motion/raw")
            b = x.create_group("force_sensor/fast")
            p = x.create_group("timing/serial_packets")
            for k in PACKETS:
                p[k] = {
                    "packet_ref": refs,
                    "packet_seq": refs,
                    "first_mcu_time_us": us,
                    "last_mcu_time_us": us,
                    "rx_chunk_id": refs,
                    "rx_monotonic_ns": mono,
                    "rx_unix_ns": origin + mono,
                }.get(k, np.ones(size, dtype=np.uint8))
            p["connection_id"] = [b"device-x"] * size
            p["clock_id"] = [b"test-clock"] * size
            for k in MOTION:
                m[k] = (
                    refs
                    if k == "packet_ref"
                    else np.full(size, 7 if k == "homed_mask" else 1, dtype="u1")
                )
            for k in CONTROL:
                cols = 2 if k.startswith("force_iq") else 3
                m[k] = np.arange(size * cols, dtype="i8").reshape(size, cols)
            for k in FORCE:
                b[k] = np.ones((size, 6), dtype=np.float32) if k in ("raw", "world") else refs
            m["mcu_time_us"] = us
            b["mcu_time_us"] = us
            m["sensor_pose"] = np.arange(size * 5, dtype=float).reshape(size, 5)
            m["sensor_pose_valid"] = np.ones(size, dtype="u1")
        a, report = build_alignment(native, lines)
        data = io.BytesIO()
        with h5py.File(data, "w") as h, h5py.File(native, "r") as x:
            h.attrs.update(source_session_id="unit-test", specimen_id="Leather_001")
            ac = h.create_group("acquisition")
            ac.attrs.update(x.attrs)
            for k in x:
                x.copy(x[k], ac, name=k)
            h["timestamps/serial_packets"] = ac["timing/serial_packets"]
            h["force/native"] = ac["force_sensor/fast"]
            h["motion/native"] = ac["motion/raw"]
            for k, v in a.items():
                h["timestamps/alignment/" + k] = v.astype("S") if v.dtype.kind == "U" else v
        trial = dict(
            specimen_id="Leather_001",
            condition_code="P02",
            repeat_index=1,
            source_session_id="unit-test",
            motion_rows=size,
            force_rows=size,
            image_frames=len(obs) - 1,
            time_valid_frames=int(a["valid"].sum()),
        )
        return data.getvalue(), lines.read_bytes(), report, trial


class PublicLayout(unittest.TestCase):
    def test_trial(self):
        raw, lines, report, r = synthetic()
        out = trial_h5(raw, lines, report, r)
        with h5py.File(io.BytesIO(out), "r") as h:
            self.assertEqual(set(h), {"force", "motion", "frames"})
            self.assertEqual(compare(h)["checked"], 27)
            self.assertNotIn("test-clock", h["frames/clock_id"].asstr()[:])
            j = frame(h, 2)
            self.assertEqual(j["force_world"].shape[1], 6)
            self.assertEqual(j["pose"].shape, (5,))
            for k in ("step_pos", "step_target", "can_pos"):
                np.testing.assert_array_equal(
                    j["controls"][k], np.arange(85 * 3).reshape(85, 3)[j["motion_rows"]]
                )
                self.assertEqual(h["motion/control/" + k].dtype, np.dtype("int64"))
            with self.assertRaises(ValueError):
                frame(h, 0)
            with self.assertRaises(IndexError):
                frame(h, -1)
        with self.assertRaises(ValueError):
            trial_h5(raw, lines, report, dict(r, source_session_id="mismatch"))

    def test_scan(self):
        raw, aux = io.BytesIO(), io.BytesIO()
        data = {}
        with h5py.File(raw, "w") as h:
            for k, (name, npz) in SCAN.items():
                a = np.ones((6, 3)) if k == "xyz_mm" else np.ones((2, 3))
                if k.endswith("valid") or k.endswith("valid_mask"):
                    a = a.astype(bool)
                if k == "grid/x_axis_mm":
                    a = np.arange(3)
                if k == "grid/y_axis_mm":
                    a = np.arange(2)
                h["profiler/" + name] = a
                data[npz] = a
        np.savez(aux, **data)
        out = scan_h5(raw.getvalue(), aux.getvalue(), "Leather_001", 1)
        with h5py.File(io.BytesIO(out), "r") as h:
            self.assertEqual(h["grid/x_axis_mm"].shape, (3,))
            self.assertEqual(h["grid/x_lines_mm"].shape, (2, 3))
            self.assertEqual(h["xyz_mm"].shape, (6, 3))

    def test_names(self):
        self.assertEqual(select("1,3-4"), ["Leather_001", "Leather_003", "Leather_004"])
        with self.assertRaises(ValueError):
            select("100-101")
        self.assertEqual(
            paths("Leather_001")["rgb_path"], "data/Leather_001/Static/Leather_001_rgb.bmp"
        )
        trial = trial_row(
            dict(
                specimen_id="Leather_002",
                condition_code="L1",
                repeat_index=3,
                image_frames=1,
                motion_rows=2,
                force_rows=3,
            )
        )
        self.assertEqual(trial["video_path"], "data/Leather_002/Dynamic/L1/Leather_002_L1_r03.mp4")


if __name__ == "__main__":
    unittest.main()
