"""Refit the timing model from a single public trial and compare the shipped alignment."""

import argparse
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np

from leatherlib.io import clock_report

from .align_session import build_alignment
from .convert import as_text, check


def refit(h):
    frames = h["frames"]
    report = clock_report(h)
    sid = "_".join(
        [str(h.attrs["specimen_id"]), str(h.attrs["condition_code"]), str(h.attrs["repeat_index"])]
    )
    # Reconstruct just the acquisition interface expected by the original fitting routine.
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "native.h5"
        index = Path(tmp) / "frames.jsonl"
        with h5py.File(source, "w") as raw:
            raw.attrs.update(timing_schema_version=report["timing_schema_version"], session_id=sid)
            for src, dst in [("force", "force_sensor/fast"), ("motion", "motion/raw")]:
                raw[dst + "/mcu_time_us"] = h[src + "/tick_us"][:]
                raw[dst + "/packet_ref"] = h[src + "/packet_ref"][:]
            for k in ("pose", "pose_valid", "time_valid", "homed_mask", "can_ready"):
                raw["motion/raw/" + ("sensor_" + k if k.startswith("pose") else k)] = h[
                    "motion/" + k
                ][:]
            for k, v in frames["clock/packets"].items():
                raw["timing/serial_packets/" + k] = v[:]
        with index.open("w", encoding="utf-8") as stream:
            print(json.dumps(dict(type="meta", session_id=sid)), file=stream)
            cols = ("video_index", "sdk_fid", "image_monotonic_ns", "image_unix_ns", "clock_id")
            for j, fid, mono, utc, clock in zip(*(frames[c][:] for c in cols), strict=True):
                print(
                    json.dumps(
                        dict(
                            type="frame",
                            video_index=int(j),
                            sdk_fid=int(fid),
                            frame_ready_monotonic_ns=int(mono),
                            frame_ready_unix_ns=int(utc),
                            clock_id=as_text(clock),
                        )
                    ),
                    file=stream,
                )
        opts = {
            k: report[k]
            for k in (
                "max_motion_gap_ms",
                "max_force_gap_ms",
                "max_fit_residual_ms",
                "max_late_packet_us",
            )
        }
        return build_alignment(
            source, index, min_anchors=report["minimum_independent_anchors"], **opts
        )


def public_path(k):
    for name in ("motion", "force"):
        if k == name + "_source_mcu_time_us":
            return name + "/time_us"
        if k == name + "_source_segment_id":
            return name + "/segment_id"
    return "frames/" + ("pose" if k == "sensor_pose" else k)


def compare(h):
    result, info = refit(h)
    check(len(result) == 27, "Unexpected alignment schema")
    for k, values in result.items():
        ds = h[public_path(k)]
        orig = ds.asstr()[:] if ds.dtype.kind in "SO" else ds[:]
        if values.dtype.kind == "f":
            tol = 1e-4 if k.endswith("_us") or k.endswith("_us_estimated") else 1e-7
            np.testing.assert_allclose(values, orig, rtol=0, atol=tol, equal_nan=True, err_msg=k)
        else:
            np.testing.assert_array_equal(values, orig, err_msg=k)
    return dict(checked=len(result), frames=info["image_frames"], supported=info["valid_frames"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    with h5py.File(args.file, "r") as h:
        print(json.dumps(compare(h)))


if __name__ == "__main__":
    main()
