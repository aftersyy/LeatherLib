"""Read a surface photograph and one profiler scan."""

import argparse
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leatherlib import Dataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--specimen", default="Leather_001")
    p.add_argument("--scan", type=int, choices=[1, 2], default=1)
    a = p.parse_args()
    ds = Dataset(a.root)
    s = ds.specimens[a.specimen]
    img = cv2.imdecode(np.fromfile(ds.path(s, "rgb_path"), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(s["rgb_path"])
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with h5py.File(ds.path(s, f"scan_{a.scan:02}_path"), "r") as scan:
        cloud = scan["xyz_mm"][:]
        measured = scan["grid/valid_mask"][:].astype(bool)
        z_mm = scan["grid/z_mm"][:]
    print("RGB", rgb.shape, "XYZ", cloud.shape, "Measured grid", z_mm.shape, int(measured.sum()))


if __name__ == "__main__":
    main()
