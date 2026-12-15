"""Fit reported St/Sz features from the frozen per-frame optical responses and QA."""

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import h5py
import numpy as np
import pandas as pd
from feature_rules import qualify, slope

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument(
        "--loading-sites",
        type=Path,
        default=HERE / "reference/loading_sites.json",
        help="Frozen responses, or freshly regenerated optical output",
    )
    ap.add_argument(
        "--check-source-anchors",
        action="store_true",
        help="Read all 300 HDF5 files and verify frame/time/pose/net-force values",
    )
    args = ap.parse_args()
    root = args.dataset_root.resolve()
    out = args.output_dir.resolve()
    if out.is_relative_to(root) or out.is_relative_to(HERE):
        raise ValueError("Output must be outside the release")
    out.mkdir(parents=True, exist_ok=True)
    raw = json.loads(args.loading_sites.read_text(encoding="utf8"))
    assert len(raw) == 900
    ix = pd.read_csv(root / "trials.csv")
    ix.index = ix["h5_path"].map(lambda p: Path(p).stem)
    anchors = []
    if args.check_source_anchors:
        for i, rid in enumerate(dict.fromkeys(r["record_id"] for r in raw), 1):
            with h5py.File(root / ix.loc[rid].h5_path, "r") as h:
                a = h["frames"]
                vt = a["mcu_time_us_estimated"][:] / 1e6
                pose = a["pose"][:]
                valid = a["valid"][:].astype(bool)
                lookup = {int(v): j for j, v in enumerate(a["video_index"][:])}
                ft = h["force/time_us"][:] / 1e6
                world = h["force/world"][:, 2]
                offset = np.median(world[(ft >= ft[0]) & (ft <= ft[0] + 2)])
                fn = -(world - offset)
                left = a["force_start_index"][:]
                right = a["force_stop_index"][:]
            count = 0
            for s in [r for r in raw if r["record_id"] == rid]:
                for f in s.get("frames", []):
                    j = lookup[f["video_index"]]
                    assert valid[j]
                    aa, bb = int(left[j]), int(right[j])
                    assert 0 <= aa < bb <= len(fn)
                    np.testing.assert_allclose(
                        [vt[j], -pose[j, 2], np.mean(fn[aa:bb])],
                        [f["time_s"], f["displacement"], f["force"]],
                        atol=5e-6,
                        rtol=0,
                    )
                    count += 1
                for key in ["reference_indices", "noise_indices", "calibration_indices"]:
                    assert all(valid[lookup[v]] for v in s.get(key, []))
            anchors.append(dict(record_id=rid, frames=count))
            if i % 50 == 0:
                print("Source anchors", i, flush=True)
    passes = []
    eligibility = []
    for r in raw:
        ok, reason, used = qualify(r, 0.5)
        if "eligible_at_50pct" in r:
            assert r["eligible_at_50pct"] == ok
        z = dict(
            specimen_id=ix.loc[r["record_id"]].specimen_id,
            record_id=r["record_id"],
            site_index=r["site_index"],
            repeat_index=r["repeat_index"],
            eligible=ok,
            reason=reason,
            all_frames=len(r.get("frames", [])),
            good_frames=len(used),
        )
        if ok:
            z.update(
                q_time_slope=slope([f["time_s"] for f in used], [f["q"] for f in used]),
                q_displacement_slope=slope(
                    [f["displacement"] for f in used], [f["q"] for f in used]
                ),
            )
            passes.append(z)
        eligibility.append(z)
    good = pd.DataFrame(passes)
    physical = pd.read_csv(root / "specimens.csv").set_index("specimen_id")
    values = physical[[f"shore_a_{i:02}" for i in range(1, 8)]].to_numpy(float)
    physical["trimmed_mean"] = np.sort(values, axis=1)[:, 1:-1].mean(axis=1)
    order = pd.read_csv(
        HERE / "reference/material_coverage.csv",
        dtype={"specimen_id": str},
        float_precision="round_trip",
    )
    materials = []
    for _, r in order.iterrows():
        g = good[good.specimen_id == r.specimen_id]
        pos = g.groupby("site_index")[["q_time_slope", "q_displacement_slope"]].mean()
        hardness = float(physical.loc[r.specimen_id].trimmed_mean)
        hardness_class_code = 0 if hardness < 80 else (1 if hardness <= 85 else 2)
        row = dict(
            specimen_id=r.specimen_id,
            specimen_group_id=r.specimen_id,
            shore_a=hardness,
            hardness_class_code=hardness_class_code,
            eligible=bool(len(pos)),
            n_valid_loading_segments=len(g),
            n_valid_sites=len(pos),
            good_frames=int(g.good_frames.sum()),
        )
        row.update(
            {
                k: float(pos[k].mean()) if len(pos) else np.nan
                for k in ["q_time_slope", "q_displacement_slope"]
            }
        )
        materials.append(row)
    allmat = pd.DataFrame(materials)
    inputs = allmat[allmat.eligible]
    ref = pd.read_csv(
        HERE / "reference/inputs.csv", dtype={"specimen_id": str}, float_precision="round_trip"
    ).set_index("specimen_id")
    values = [
        "shore_a",
        "hardness_class_code",
        "n_valid_loading_segments",
        "n_valid_sites",
        "good_frames",
        "q_time_slope",
        "q_displacement_slope",
    ]
    assert set(inputs.specimen_id) == set(ref.index)
    np.testing.assert_allclose(
        inputs.set_index("specimen_id").loc[ref.index, values].to_numpy(float),
        ref[values].to_numpy(float),
        atol=1e-12,
        rtol=0,
    )
    pd.DataFrame(eligibility).to_csv(out / "loading_eligibility.csv", index=False)
    allmat.to_csv(out / "material_coverage.csv", index=False)
    inputs.to_csv(out / "inputs.csv", index=False)
    report = dict(
        passed=True,
        qualified_specimens=len(inputs),
        qualified_loadings=len(passes),
        used_frames=int(good.good_frames.sum()),
        source_anchor_records=len(anchors),
        source_anchor_frames=sum(r["frames"] for r in anchors),
        optical_response_recomputed=False,
    )
    (out / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
