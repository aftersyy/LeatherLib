"""Read an alignment index and export per-image pose plus optional force summaries.

This is a downstream example, not part of clock fitting. Raw H5 and video are never
modified. Means/std are derived features, not newly acquired force measurements.
"""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-h5", type=Path, required=True)
    ap.add_argument("--output-csv", type=Path, required=True)
    args = ap.parse_args()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.input_h5, "r") as h:
        a = h["frames"]
        data = {
            k: a[k][:]
            for k in (
                "video_index",
                "sdk_fid",
                "valid",
                "segment_id",
                "mcu_time_us_estimated",
                "image_monotonic_ns",
                "force_start_index",
                "force_stop_index",
            )
        }
        data["sensor_pose"] = a["pose"][:]
        data["reason"] = a["reason"].asstr()[:]
        world = h["force/world"][:]
        status = h["force/status"][:]
    axes = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
    fields = [
        "video_index",
        "sdk_fid",
        "valid",
        "reason",
        "segment_id",
        "mcu_time_us_estimated",
        "frame_ready_monotonic_ns",
        "force_start_index",
        "force_stop_index",
        "force_samples",
        "x_mm",
        "y_mm",
        "z_mm",
        "yaw_deg",
        "pitch_deg",
    ]
    fields += (
        ["mean_world_" + x for x in axes]
        + ["std_world_" + x for x in axes]
        + ["force_status_values"]
    )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        for i in range(len(data["video_index"])):
            good = bool(data["valid"][i])
            row = dict(
                video_index=int(data["video_index"][i]),
                sdk_fid=int(data["sdk_fid"][i]),
                valid=int(good),
                reason=str(data["reason"][i]),
                segment_id=int(data["segment_id"][i]),
                mcu_time_us_estimated=float(data["mcu_time_us_estimated"][i]),
                frame_ready_monotonic_ns=int(data["image_monotonic_ns"][i]),
                force_start_index=int(data["force_start_index"][i]),
                force_stop_index=int(data["force_stop_index"][i]),
                force_samples=0,
            )
            row.update(
                zip(("x_mm", "y_mm", "z_mm", "yaw_deg", "pitch_deg"), data["sensor_pose"][i])
            )
            if good:
                a, b = row["force_start_index"], row["force_stop_index"]
                if not 0 <= a < b <= len(world):
                    raise ValueError("invalid force slice for a valid image")
                values = world[a:b].astype(float)
                row["force_samples"] = b - a
                row.update(zip(("mean_world_" + x for x in axes), values.mean(axis=0)))
                row.update(zip(("std_world_" + x for x in axes), values.std(axis=0)))
                row["force_status_values"] = ";".join(map(str, np.unique(status[a:b]).tolist()))
            writer.writerow(row)
    print("Exported", len(data["video_index"]), "image records;", int(data["valid"].sum()), "valid")
    print("Force means/std are optional derived features; raw force remains in H5.")


if __name__ == "__main__":
    main()
