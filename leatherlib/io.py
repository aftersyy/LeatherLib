"""Read the public LeatherLib catalogs and HDF5 groups. No acquisition SDK is needed."""

import csv
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np


def table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def trial_id(row):
    return f"{row['specimen_id']}_{row['condition_code']}_r{int(row['repeat_index']):02d}"


def trial_table(root):
    rows = table(Path(root) / "trials.csv")
    for r in rows:
        for k in ("image_frames", "motion_rows", "force_rows", "repeat_index"):
            r[k] = int(r[k])
        r["record_id"] = trial_id(r)
    return rows


def resolve(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or Path(relative).is_absolute():
        raise ValueError("Paths must be relative to the dataset root")
    return path


class Dataset:
    def __init__(self, root):
        self.root = Path(root).resolve()
        specimens = table(self.root / "specimens.csv")
        self.specimens = {r["specimen_id"]: r for r in specimens}
        self.conditions = json.loads((self.root / "conditions.json").read_text(encoding="utf-8"))
        rows = trial_table(self.root)
        self.trials = {(r["specimen_id"], r["condition_code"], r["repeat_index"]): r for r in rows}
        if len(self.trials) != len(rows) or len(self.specimens) != len(specimens):
            raise ValueError("Catalog keys must be unique")

    def trial(self, specimen, condition, repeat):
        return self.trials[specimen, condition, repeat]

    def path(self, row, field):
        return resolve(self.root, row[field])

    def open(self, row):
        return h5py.File(self.path(row, "h5_path"), "r")


def frame(h, i):
    """Return aligned arrays with the complete force interval and native control rows."""
    f = h["frames"]
    if not 0 <= i < len(f["valid"]):
        raise IndexError(i)
    if not bool(f["valid"][i]):
        raise ValueError(f["reason"].asstr()[i])
    start, stop = int(f["force_start_index"][i]), int(f["force_stop_index"][i])
    left, right = int(f["motion_left_index"][i]), int(f["motion_right_index"][i])
    if not (
        0 <= start < stop <= len(h["force/world"]) and 0 <= left <= right < len(h["motion/pose"])
    ):
        raise ValueError("Invalid signal interval")
    rows = sorted({left, right})
    return dict(
        video_index=int(f["video_index"][i]),
        time_us=float(f["mcu_time_us_estimated"][i]),
        pose=f["pose"][i],
        force_world=h["force/world"][start:stop],
        force_range=(start, stop),
        motion_rows=rows,
        weight=float(f["motion_weight"][i]),
        controls={name: ds[rows] for name, ds in h["motion/control"].items()},
    )


def scalar(ds, i):
    x = ds[i]
    if isinstance(x, bytes):
        return x.decode("utf-8")
    return x.item() if hasattr(x, "item") else x


def clock_report(h):
    g = h["frames/clock"]
    output = {k: v.item() if isinstance(v, np.generic) else v for k, v in g.attrs.items()}
    segments = []
    for j in range(len(g["segment_id"])):
        meta = {k: scalar(g[k], j) for k in ("segment_id", "clock_id", "connection_id")}
        fit = {
            k: scalar(v, j) for k, v in g.items() if k not in meta and isinstance(v, h5py.Dataset)
        }
        boundary = fit.pop("boundary", "unspecified")
        segments.append(dict(**meta, fit=fit, boundary=boundary))
    valid = h["frames/valid"][:].astype(bool)
    return dict(
        **output,
        segments=segments,
        image_frames=len(valid),
        valid_frames=int(valid.sum()),
        reason_counts=dict(Counter(h["frames/reason"].asstr()[:].tolist())),
    )
