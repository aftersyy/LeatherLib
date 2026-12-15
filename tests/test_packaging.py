"""Build a complete specimen ZIP with generated in-memory inputs and check the public reader."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import h5py
import numpy as np
from test_public import synthetic

from leatherlib import Dataset, frame
from leatherlib.verify import manifest
from processing.build_release import csvbytes, package_one, paths, trial_row
from processing.convert import SCAN, digest


def prepare(root):
    raw, lines, report, template = synthetic()
    source = root / "input"
    source.mkdir()
    out = root / "unpacked"
    out.mkdir()

    def put(name, data):
        (source / name).write_bytes(data)

    put("example.h5", raw)
    put("frames.jsonl", lines)
    put("report.json", json.dumps(report).encode("utf8"))
    ip = np.zeros((48, 64, 3), dtype=np.uint8)
    put("surface.bmp", cv2.imencode(".bmp", ip)[1].tobytes())
    writer = cv2.VideoWriter(
        str(source / "test.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (64, 48)
    )
    if not writer.isOpened():
        raise RuntimeError("MP4 support required")
    for i in range(5):
        writer.write(ip + i * 30)
    writer.release()
    data = {}
    with h5py.File(source / "scan.h5", "w") as h:
        for k, (name, n) in SCAN.items():
            array = np.zeros((3, 3), dtype=np.float32)
            if k.endswith("valid") or k.endswith("valid_mask"):
                array = array.astype(bool)
            elif k.endswith("axis_mm"):
                array = np.arange(3, dtype=np.float32)
            h["profiler/" + name] = array
            data[n] = array
    np.savez(source / "scan.npz", **data)
    sums = {f.name: digest(f.read_bytes()) for f in source.iterdir()}
    sid = "Leather_001"
    assets = [dict(observation_id="rgb", asset_type="rgb_image", file_path="surface.bmp")]
    for i in (1, 2):
        for kind, f in [("profile_scan_h5", "scan.h5"), ("point_cloud_npz", "scan.npz")]:
            assets.append(dict(observation_id=sid + f"_scan_{i:02}", asset_type=kind, file_path=f))
    codes = ["P01", "P02", "T01", "T02", "L1", "L2", "L3"] + [f"S0{i}" for i in range(1, 9)]
    records = [
        dict(
            template,
            condition_code=c,
            repeat_index=i,
            h5_path="example.h5",
            frames_jsonl_path="frames.jsonl",
            alignment_report_path="report.json",
            video_path="test.mp4",
        )
        for c in codes
        for i in (1, 2, 3)
    ]
    (out / "trials.csv").write_bytes(csvbytes([trial_row(x) for x in records]))
    (out / "specimens.csv").write_bytes(csvbytes([dict(specimen_id=sid, **paths(sid))]))
    (out / "conditions.json").write_text(json.dumps({c: {} for c in codes}), encoding="utf-8")
    part = root / (sid + ".zip")
    package_one(source, sid, records, assets, part, sums)
    return out, part


class SpecimenZip(unittest.TestCase):
    def test_extracted_specimen(self):
        with tempfile.TemporaryDirectory() as temp:
            out, part = prepare(Path(temp))
            with zipfile.ZipFile(part) as z:
                self.assertEqual(len(z.namelist()), 94)
                sums = manifest(z.read("checksums/Leather_001.sha256").decode())
                self.assertEqual(len(sums), 93)
                for rel, value in sums.items():
                    self.assertEqual(digest(z.read(rel)), value)
                z.extractall(out)
            ds = Dataset(out)
            self.assertEqual(len(ds.trials), 45)
            r = ds.trial("Leather_001", "P02", 1)
            with ds.open(r) as h:
                self.assertEqual(frame(h, 2)["pose"].shape, (5,))
                self.assertEqual(len(h["motion/control"]), 12)
            self.assertEqual(len(list((out / "data/Leather_001/Dynamic").iterdir())), 15)
            self.assertEqual(len(list((out / "data/Leather_001/Static").iterdir())), 3)


if __name__ == "__main__":
    unittest.main()
