"""Summarize software temporal-association fit residuals, coverage and failure reasons.

This inspects published associations; use code/processing/recompute_alignment.py to refit.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
import json
from collections import Counter

import pandas as pd

from leatherlib.io import clock_report, trial_table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    root = args.dataset_root.resolve()
    out = args.output_dir.resolve()
    if out.is_relative_to(root):
        raise ValueError("Output must be outside the release")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    segments = []
    reasons = Counter()
    import h5py

    for r in trial_table(root):
        with h5py.File(root / r["h5_path"], "r") as h:
            p = clock_report(h)
        assert r["image_frames"] == p["image_frames"]
        counts = p["reason_counts"]
        assert sum(counts.values()) == p["image_frames"]
        reasons.update(counts)
        records.append(
            dict(
                record_id=r["record_id"],
                specimen_id=r["specimen_id"],
                condition_code=r["condition_code"],
                image_frames=p["image_frames"],
                time_valid_frames=p["valid_frames"],
                coverage=p["valid_frames"] / p["image_frames"],
                reason_counts=json.dumps(counts),
                max_motion_gap_ms=p["max_motion_gap_ms"],
                max_force_gap_ms=p["max_force_gap_ms"],
                max_fit_residual_ms=p["max_fit_residual_ms"],
            )
        )
        for s in p["segments"]:
            fit = s["fit"]
            segments.append(
                dict(
                    record_id=r["record_id"],
                    segment_id=s["segment_id"],
                    boundary=s["boundary"],
                    **fit,
                )
            )
            if fit["valid"]:
                assert fit["inlier_residual_p95_ms"] <= p["max_fit_residual_ms"]
    pd.DataFrame(records).to_csv(out / "time_record_quality.csv", index=False)
    pd.DataFrame(segments).to_csv(out / "time_segment_quality.csv", index=False)
    total = sum(r["image_frames"] for r in records)
    valid = sum(r["time_valid_frames"] for r in records)
    summary = dict(
        records=len(records),
        segments=len(segments),
        image_frames=total,
        valid_frames=valid,
        invalid_frames=total - valid,
        frame_weighted_coverage=valid / total,
        reason_counts=dict(reasons),
        scope="Published software clock-model residuals and association gaps/coverage; not physical exposure or force-sampling absolute synchronization accuracy",
    )
    (out / "time_quality_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
