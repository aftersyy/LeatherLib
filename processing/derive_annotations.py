"""Regenerate contact intervals, repeatability action segments and measured scan support."""

import argparse
import csv
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from leatherlib.io import trial_table


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def intervals(valid, t, s):
    step = np.diff(t)
    join = valid[:-1] & valid[1:] & (s[:-1] == s[1:]) & (step > 0) & (step <= 0.05)
    return zip(
        np.flatnonzero(valid & ~np.r_[False, join]), np.flatnonzero(valid & ~np.r_[join, False])
    )


def record(job):
    root, r, stages = job
    with h5py.File(root / r["h5_path"], "r") as h:
        a = h["frames"]
        t = a["mcu_time_us_estimated"][:] / 1e6
        seg = a["segment_id"][:]
        ix = a["video_index"][:]
        valid = a["valid"][:].astype(bool)
        left, right = a["force_start_index"][:], a["force_stop_index"][:]
        z = h["force/world"][:, 2].astype(float)
        ft = h["force/time_us"][:] / 1e6
        fs = h["force/segment_id"][:]
        assert h.attrs["specimen_id"] == r["specimen_id"] and np.array_equal(
            ix, np.arange(int(r["image_frames"]))
        )
        assert len(valid) == len(ix) and np.isfinite(z).all()
    first = np.flatnonzero(np.isfinite(ft))[0]
    use = (fs == fs[first]) & (ft >= ft[first]) & (ft < ft[first] + 0.5)
    ref = z[use]
    bias = float(np.median(ref))
    sd = float(ref.std())
    span = float(np.ptp(ft[use]))
    ok = bool(len(ref) >= 200 and span >= 0.45 and abs(bias) <= 0.5 and sd <= 0.1)
    good = valid & np.isfinite(t) & (left >= 0) & (right > left) & (right <= len(z))
    assert np.array_equal(valid, good) and len(np.unique(seg[good])) == 1
    assert (np.diff(t[good]) > 0).all()
    cs = np.r_[0.0, np.cumsum(z)]
    fn = np.full(len(t), np.nan)
    fn[good] = bias - (cs[right[good]] - cs[left[good]]) / (right[good] - left[good])
    ids = np.flatnonzero(good)
    for j in ids[np.linspace(0, len(ids) - 1, 7, dtype=int)]:
        assert abs(fn[j] - (bias - z[left[j] : right[j]].mean())) < 1e-7
    key = {k: r[k] for k in ("record_id", "specimen_id", "condition_code", "repeat_index")}
    contact = np.zeros(len(ix), bool)
    runs = []
    for i, j in intervals(good & (fn > 0.2), t, seg):
        if t[j] - t[i] < 0.1 - 1e-9:
            continue
        contact[i : j + 1] = True
        runs.append(
            dict(
                **key,
                interval_index=len(runs) + 1,
                reference_ok=str(ok).lower(),
                clock_segment_id=seg[i],
                start_video_index=i,
                stop_video_index=j + 1,
                first_frame_mcu_s=t[i],
                last_frame_mcu_s=t[j],
                frame_count=j - i + 1,
            )
        )
    summary = dict(
        **key,
        reference_ok=str(ok).lower(),
        reference_samples=len(ref),
        reference_span_s=span,
        reference_fz_median_n=bias,
        reference_fz_sd_n=sd,
        interval_count=len(runs),
        candidate_frames=int(contact.sum()),
        reference_checked_frames=int(contact.sum()) if ok else "",
    )
    actions = []
    for x in stages:
        c = r["condition_code"]
        n = int(x["stage_index"])
        order = {"L1": [2], "L2": [2, 2, 3], "L3": [1, 2, 2]}[c][n - 1] if c.startswith("L") else 1
        name = x["stage"]
        loc = re.match(r"P(\d+)", name)
        detected = x["upstream_detected"] == "True"
        lo, hi = x["stage_t0_mcu_s"], x["stage_t1_mcu_s"]
        match = np.array([], int)
        if detected:
            assert float(hi) > float(lo)
            match = np.flatnonzero(good & (t >= float(lo)) & (t < float(hi)))
        else:
            lo = hi = ""
        actions.append(
            dict(
                **key,
                action_segment_index=n,
                protocol_phase_index=order,
                site_index=loc[1] if loc else "",
                stage=name,
                action_type=x["kind"],
                motion_direction=name.split("_")[-1] if name.endswith(("_out", "_back")) else "",
                target_normal_force_n=x["target_force_n"],
                segment_detected=str(detected).lower(),
                segmentation_method=x["phase_source"],
                detection_note=x["upstream_reason"],
                start_mcu_s=lo,
                stop_mcu_s=hi,
                start_video_index=match[0] if len(match) else "",
                stop_video_index=match[-1] + 1 if len(match) else "",
                valid_frame_count=len(match) if detected else "",
                candidate_frames=int(contact[match].sum()) if detected else "",
                reference_ok=str(ok).lower(),
                stable_window_found=x["found"].lower() if detected else "",
            )
        )
    return summary, runs, actions


def scan(job):
    root, r = job
    with h5py.File(root / r["primary_file_path"], "r") as data:
        mask = data["grid/valid_mask"][:].astype(bool)
        points = data["xyz_mm"][:]
        assert mask.ndim == 2 and points.shape[1] == 3
        return dict(
            observation_id=r["observation_id"],
            specimen_id=r["specimen_id"],
            scan_index=int(r["observation_id"][-2:]),
            grid_rows=mask.shape[0],
            grid_columns=mask.shape[1],
            valid_grid_cells=int(mask.sum()),
            valid_grid_fraction=float(mask.mean()),
            exported_point_count=len(points),
            finite_point_count=int(np.isfinite(points).all(1).sum()),
        )


def write(folder, name, items):
    with (folder / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(items)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--task", choices=["all", "scans", "records"], default="all")
    args = p.parse_args()
    root = args.dataset_root.resolve()
    out = args.output_dir.resolve()
    if out.is_relative_to(root):
        raise ValueError("Choose a directory outside the dataset")
    out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.task != "scans":
            stages = defaultdict(list)
            for x in rows(
                Path(__file__).resolve().parents[1]
                / "validation/repeatability/reference/record_stage_windows.csv"
            ):
                stages[x["record_id"]].append(x)
            records = trial_table(root)
            jobs = [(root, r, stages[r["record_id"]]) for r in records]
            summary, runs, actions = [], [], []
            for i, (a, b, c) in enumerate(pool.map(record, jobs), 1):
                summary.append(a)
                runs.extend(b)
                actions.extend(c)
                if i % 250 == 0:
                    print("records", i, flush=True)
            assert len(summary) == 4500 and len(actions) == 12300
            write(out, "contact_summary", summary)
            write(out, "contact_intervals", runs)
            write(out, "action_segments", actions)
        if args.task != "records":
            jobs = [
                (
                    root,
                    dict(
                        specimen_id=s["specimen_id"],
                        observation_id=s["specimen_id"] + f"_scan_{i:02}",
                        primary_file_path=s[f"scan_{i:02}_path"],
                    ),
                )
                for s in rows(root / "specimens.csv")
                for i in (1, 2)
            ]
            scans = list(pool.map(scan, jobs))
            assert len(scans) == 200
            write(out, "scan_support", scans)
            print("scans", len(scans))


if __name__ == "__main__":
    main()
