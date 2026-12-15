"""Recompute phases, 20 ms curves, motion and stable-force metrics from released HDF5."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
import csv
import json
import sys
import time

from leatherlib.io import clock_report, trial_table

sys.dont_write_bytecode = True
from collections import Counter

import h5py
import motion
import numpy as np
from press_proxy import phase_bounds, stage_curve

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def rows(p):
    return list(csv.DictReader(p.open(encoding="utf-8-sig", newline="")))


def process(root, out, r, current, commands):
    rid = r["record_id"]
    path = root / current["h5_path"]
    import hashlib

    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    with h5py.File(path, "r") as h:
        report = clock_report(h)
    args = dict(
        r,
        h5_path=str(path),
        h5_sha256=sha,
        execution_path=str(out / "command_events" / f"{rid}.json"),
        material_name="",
        selected=1,
        script_state="source_selected",
        execution_status="source_selected",
    )
    if rid in commands:
        motion.write_json(Path(args["execution_path"]), commands[rid])
    result = motion.process_record(args, force=True)
    recovered = False
    c = int(r["source_protocol_ordinal"])
    if c in (11, 12) and not all(x["detected"] for x in result["rows"]):
        with h5py.File(path, "r") as h:
            a = h["frames"]
            m = h["motion"]
            t = m["time_us"][:] / 1e6
            sid = m["segment_id"][:]
            ok = (
                np.isfinite(t)
                & np.isin(sid, [s["segment_id"] for s in report["segments"] if s["fit"]["valid"]])
                & (m["time_valid"][:] != 0)
                & (m["pose_valid"][:] != 0)
                & np.isfinite(m["pose"][:]).all(1)
            )
            try:
                bounds = phase_bounds(t[ok], m["control/step_target"][:][ok], sid[ok], c)
            except ValueError as exc:
                for row in result["rows"]:
                    row["reason"] = "press_motion_localization_failed_" + str(exc)
            else:
                world = h["force/world"][:]
                fz = np.where(np.isfinite(world).all(1), -world[:, 2], np.nan)
                ft = h["force/time_us"][:] / 1e6
                fs = h["force/segment_id"][:]
                arrays = {}
                for row, (start, end, segment, retract) in zip(result["rows"], bounds, strict=True):
                    fn = stage_curve(start, end, segment, ft, fs, fz)
                    name = row["stage"]
                    arrays.update(
                        {
                            name + "__fn": fn,
                            name + "__motion": np.full(len(fn), np.nan),
                            name + "__time": (np.arange(len(fn)) + 0.5) * 0.02,
                        }
                    )
                    row.update(
                        detected=True,
                        reason="",
                        t0_s=start,
                        t1_s=end,
                        duration_s=end - start,
                        segment_id=segment,
                        full_bins=len(fn),
                        window_method="motion_retraction_inner_interval",
                        retract_mcu_s=retract,
                    )
                np.savez_compressed(out / "metrics/records" / rid / "curves.npz", **arrays)
                recovered = True
        motion.write_json(out / "metrics/records" / rid / "stages.json", result)
    with h5py.File(path, "r") as h:
        a = h["frames"]
        valid = a["valid"][:].astype(bool)
        reason = a["reason"].asstr()[:]
        assert len(valid) == int(current["image_frames"]) and valid.sum() == report["valid_frames"]
        timing = dict(
            record_id=rid,
            specimen_id=current["specimen_id"],
            condition_code=current["condition_code"],
            image_frames=len(valid),
            time_valid_frames=int(valid.sum()),
            invalid_reason_counts=dict(Counter(reason[~valid])),
            segments=report["segments"],
            physical_sync_accuracy="not_established",
        )
    motion.write_json(out / "time_association" / f"{rid}.json", timing)
    return dict(
        record_id=rid, status="ok", execution_log=rid in commands, press_recovered=recovered
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--specimen-id",
        action="append",
        help="Optional subset; omit to recompute all 4500 records.",
    )
    p.add_argument(
        "--summarize-only",
        action="store_true",
        help="Reuse this output directory's regenerated curves.",
    )
    args = p.parse_args()
    root = args.dataset_root.resolve()
    out = args.output_dir.resolve()
    if out.is_relative_to(root) or out.is_relative_to(HERE):
        raise ValueError("Output must be outside the dataset/code package")
    out.mkdir(parents=True, exist_ok=True)
    from protocol_codes import CONDITION_CODES

    order = {v: k for k, v in CONDITION_CODES.items()}
    index = {r["record_id"]: r for r in trial_table(root)}
    records = [
        dict(
            record_id=k,
            specimen_id=r["specimen_id"],
            material_id=r["specimen_id"],
            condition_code=r["condition_code"],
            source_protocol_ordinal=order[r["condition_code"]],
            accepted_repeat_index=r["repeat_index"],
            attempt=r["repeat_index"],
        )
        for k, r in index.items()
    ]
    if args.specimen_id:
        records = [r for r in records if r["specimen_id"] in args.specimen_id]
    if not records:
        raise ValueError("No matching specimens")
    for r in records:
        cur = index[r["record_id"]]
        assert (r["specimen_id"], r["condition_code"], int(r["accepted_repeat_index"])) == (
            cur["specimen_id"],
            cur["condition_code"],
            int(cur.get("repeat_index", cur.get("archive_repeat_index"))),
        )
        r["material_name"] = ""
        r["condition_folder"] = cur["condition_code"]
    if not args.summarize_only:
        commands = read(HERE / "reference/press_command_events.json")
        statuses = []
        motion.DEST = out / "metrics"
        started = time.time()
        for i, r in enumerate(records, 1):
            statuses.append(process(root, out, r, index[r["record_id"]], commands))
            if i % 50 == 0:
                print(
                    f"Phases and time QC: {i}/{len(records)} ({time.time() - started:.0f} s)",
                    flush=True,
                )
        motion.write_json(out / "statuses.json", statuses)
    motion.write_json(out / "selected_records.json", records)
    import summarize

    summarize.run(out, records, read(out / "statuses.json"))


if __name__ == "__main__":
    main()
