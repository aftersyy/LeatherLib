"""Compute the frozen motion and stable-force metrics for the selected cohort."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import motion as MOTION
import numpy as np
import pandas as pd
import stable_force as FORCE


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


OUT = Path()
METRICS = Path()
from protocol_codes import CONDITION_CODES

RULES = FORCE.rules()
PRIMARY = next(r for r in RULES if r["primary"])
DATA = OUT / "results"
EMPTY = np.array([], dtype=float)
PLAN = {
    c: [
        dict(stage=s, kind=k, stage_index=i) for i, (s, k, _, _) in enumerate(MOTION.expected(c), 1)
    ]
    for c in range(1, 16)
}


def write(name, rows):
    frame = pd.DataFrame(rows)
    if "source_protocol_ordinal" in frame:
        frame.insert(
            frame.columns.get_loc("source_protocol_ordinal") + 1,
            "condition_code",
            frame.source_protocol_ordinal.map(CONDITION_CODES),
        )
    frame.to_csv(DATA / name, index=False, encoding="utf-8-sig")


def phase_inputs(record, status, recovered=None):
    rid = record["record_id"]
    c = int(record["source_protocol_ordinal"])
    folder = METRICS / "records" / rid
    recovery_folder = recovered / rid if recovered is not None else None
    if recovery_folder is not None and recovery_folder.is_dir():
        folder = recovery_folder
    cache = (
        json.loads((folder / "stages.json").read_text(encoding="utf-8"))
        if status["status"] == "ok"
        else None
    )
    cached = {r["stage"]: r for r in cache["rows"]} if cache else {}
    with (
        np.load(folder / "curves.npz")
        if cache
        else __import__("contextlib").nullcontext({}) as arrays
    ):
        for stage in PLAN[c]:
            name = stage["stage"]
            row = cached.get(name, {})
            detected = bool(row.get("detected", False))
            reason = row.get("reason") if row else "alignment_or_processing_unavailable"
            if (
                not detected
                and c in (11, 12)
                and not status.get("execution_log")
                and cache
                and not str(reason).startswith("press_motion_localization_failed")
            ):
                reason = "press_execution_log_unavailable"
            if detected:
                fn = arrays[f"{name}__fn"]
                motion = arrays[f"{name}__motion"]
                assert len(fn) == len(motion) == row["full_bins"]
            else:
                fn = motion = EMPTY
            meta = dict(
                record_id=rid,
                material_id=record["material_id"],
                material_name=record["material_name"],
                source_protocol_ordinal=c,
                repeat_index=int(record["accepted_repeat_index"]),
                target_force_n=MOTION.target_force(c),
                upstream_detected=detected,
                upstream_reason=reason or "",
                phase_source=row.get("window_method", ""),
                stage_t0_mcu_s=row.get("t0_s", np.nan),
                stage_t1_mcu_s=row.get("t1_s", np.nan),
                stage_duration_s=row.get("duration_s", np.nan),
                **stage,
            )
            yield meta, fn, motion


def support(n, k):
    return n > 0 and k / n >= 0.95


def trajectory(stages, ids, curves, key):
    rows = []
    for stage in stages:
        name, kind = stage["stage"], stage["kind"]
        if kind == "press":
            continue
        fn = [curves[(rid, name)][0] for rid in ids]
        motion = [curves[(rid, name)][1] for rid in ids]
        _, n, good_force = MOTION.rms_pairs(fn)
        rms, n_motion, good_motion = MOTION.rms_pairs(motion)
        assert n == n_motion
        ok = support(n, good_force) and support(n, good_motion) and np.isfinite(rms)
        durations = [curves[(rid, name)][2] for rid in ids]
        amp = 40 if kind == "slide" else 45
        rows.append(
            dict(
                **key,
                **stage,
                n_common_bins=n,
                n_valid_motion_bins=good_motion,
                n_valid_force_bins=good_force,
                evaluated=ok,
                reference_amplitude=amp,
                unit="mm" if kind == "slide" else "deg",
                motion_rms=rms if ok else np.nan,
                motion_nrms_pct=100 * rms / amp if ok else np.nan,
                common_duration_ratio=min(durations) / max(durations) if ok else np.nan,
            )
        )
    return rows


def force_condition(stages, ids, by_window, rule, key, keep_stages=False):
    group = dict(cohort="selected", **key)
    qs = []
    for stage in stages:
        ww = [by_window[(r, stage["stage"])] for r in ids]
        unknown = any(not w["upstream_detected"] for w in ww)
        q = FORCE.group_stage(group, stage, ids, by_window, rule)
        q.update(
            evaluable=not unknown,
            n_phase_identified=sum(w["upstream_detected"] for w in ww),
            n_motion_recovered=sum(
                w["phase_source"] == "motion_retraction_inner_interval" for w in ww
            ),
        )
        qs.append(q)
    common = [q for q in qs if q["all_found"]]
    unknown = [q for q in qs if not q["evaluable"]]
    if common:
        chosen = common[0]
        # The first common phase must be identifiable in the original order.
        if any(q["stage_index"] < chosen["stage_index"] for q in unknown):
            chosen = None
    else:
        chosen = None
    complete = not unknown
    availability = 3 if common else (max(q["n_found"] for q in qs) if complete else np.nan)
    return dict(
        **key,
        target_force_n=qs[0]["target_force_n"],
        evaluated=complete,
        motion_recovered=any(q["n_motion_recovered"] for q in qs),
        expected_stages=len(qs),
        evaluable_stages=len(qs) - len(unknown),
        common_stage=True if common else (False if complete else None),
        fixed_first_stage=qs[0]["all_found"] if qs[0]["evaluable"] else None,
        all_stages=False
        if any(q["evaluable"] and not q["all_found"] for q in qs)
        else (True if complete else None),
        max_found_records=availability,
        chosen_stage=chosen["stage"] if chosen else "",
        record_ids="|".join(ids),
        **{k: chosen[k] if chosen else np.nan for k in FORCE.STAT_FIELDS},
    ), qs if keep_stages else None


def quant(g, field):
    return FORCE.weighted_quantiles(g.to_dict("records"), field)


def summarize(g):
    summary = dict(groups=len(g), evaluable=int(g.evaluated.sum()))
    for key in ("common_stage", "fixed_first_stage", "all_stages"):
        count = int(g[key].eq(True).sum())
        known = int(g[key].notna().sum())
        summary[key] = dict(
            found=count,
            evaluated=known,
            unknown=len(g) - known,
            fraction=count / known if known else np.nan,
        )
    for field in (
        "between_mean_cv_pct",
        "between_mean_sd_n",
        "within_sd_rms_target_pct",
        "translation_nrms_pct",
        "rotation_nrms_pct",
    ):
        summary[field] = quant(g, field)
    return summary


def verify_windows(windows):
    # Independent, direct implementation of the primary rule on cached bins.
    count = 0
    for meta, f, m in windows:
        row = meta["result"]
        if not row["upstream_detected"]:
            assert not row["found"]
            continue
        indices = []
        target = row["target_force_n"]
        tolerance = 1e-12 * target
        band = 0.10 * target + tolerance
        limit = 0.05 * target + tolerance
        if len(f) >= 50:
            samples = np.lib.stride_tricks.sliding_window_view(f, 50)
            # Compute every candidate using centered sums of squares.
            avg = samples.sum(axis=1) / 50
            sd = np.sqrt(((samples - avg[:, None]) ** 2).sum(axis=1) / 49)
            inside = (abs(samples - target) <= band).sum(axis=1)
            drift = abs((samples[:, -10:] - samples[:, :10]).sum(axis=1) / 10)
            indices = np.flatnonzero(
                np.isfinite(samples).all(axis=1)
                & (abs(avg - target) <= band)
                & (sd <= limit)
                & (inside >= 48)
                & (drift <= limit)
            )
        assert bool(len(indices)) == row["found"], (row["record_id"], row["stage"])
        if len(indices):
            assert indices[0] == row["window_bin_i"]
            np.testing.assert_allclose(
                f[indices[0] : indices[0] + 50].mean(), row["mean_fn_n"], rtol=1e-12, atol=1e-12
            )
        count += 1
    return dict(
        independently_checked_detected_phase_windows=count,
        segmentation_sha256=digest(Path(MOTION.__file__)),
        stable_window_sha256=digest(Path(FORCE.__file__)),
    )


def run(output, selected, status_list):
    global DATA, METRICS, OUT
    OUT = Path(output)
    METRICS = OUT / "metrics"
    DATA = OUT / "results"
    DATA.mkdir(exist_ok=True)
    recovery = None
    revision = None
    statuses = {r["record_id"]: r for r in status_list}
    records = pd.DataFrame(selected)
    for key in ("source_protocol_ordinal", "attempt", "accepted_repeat_index"):
        records[key] = records[key].astype(int)
    by_window = {r["rule_id"]: {} for r in RULES}
    curves, audit_windows = {}, []
    for record in records.to_dict("records"):
        for meta, fn, motion in phase_inputs(record, statuses[record["record_id"]], recovery):
            key = (meta["record_id"], meta["stage"])
            curves[key] = (fn, motion, meta["stage_duration_s"])
            for seconds in (0.5, 1.0, 2.0):
                feature = FORCE.rolling_features(fn, meta["target_force_n"], seconds)
                for rule in [r for r in RULES if r["window_seconds"] == seconds]:
                    row = FORCE.choose(meta, fn, motion, feature, rule)
                    by_window[rule["rule_id"]][key] = row
                    if rule["primary"]:
                        audit_windows.append(({"result": row}, fn, motion))
    windows = by_window[PRIMARY["rule_id"]]
    write("record_stage_windows.csv", windows.values())
    stable_stages, motion_stages, joined, record_coverage = [], [], [], []
    sensitivity = defaultdict(list)
    for (mid, c), g in records.groupby(["material_id", "source_protocol_ordinal"]):
        ids = g.sort_values("accepted_repeat_index").record_id.tolist()
        assert len(ids) == 3
        stages = PLAN[c]
        key = dict(material_id=mid, source_protocol_ordinal=c)
        trajectory_rows = trajectory(stages, ids, curves, key)
        motion_stages.extend(trajectory_rows)
        for rule in RULES:
            rid = rule["rule_id"]
            condition, ss = force_condition(stages, ids, by_window[rid], rule, key, rule["primary"])
            sensitivity[rid].append(condition)
            if rule["primary"]:
                primary = condition
                stable_stages.extend(ss)
        for kind, field in [("slide", "translation_nrms_pct"), ("twist", "rotation_nrms_pct")]:
            applicable = [s for s in trajectory_rows if s["kind"] == kind]
            valid = bool(applicable and all(s["evaluated"] for s in applicable))
            values = np.asarray([s["motion_nrms_pct"] for s in applicable], float)
            primary[field] = float(np.sqrt(np.mean(values**2))) if valid else np.nan
            primary[field + "_applicable"] = bool(applicable)
        joined.append(
            dict(
                **primary,
                material_name=g.iloc[0].material_name,
                condition_folder=g.iloc[0].condition_folder,
            )
        )
        for rid in ids:
            ww = [windows[(rid, s["stage"])] for s in stages]
            any_found = any(w["found"] for w in ww)
            n_known = sum(w["upstream_detected"] for w in ww)
            record_coverage.append(
                dict(
                    **key,
                    record_id=rid,
                    phase_count=len(ww),
                    phases_evaluable=n_known,
                    any_found=True if any_found else (False if n_known == len(ww) else None),
                )
            )
    write("motion_stage_repeatability.csv", motion_stages)
    write("force_stage_repeatability.csv", stable_stages)
    write("condition_repeatability.csv", joined)
    write("record_coverage.csv", record_coverage)
    merged = pd.DataFrame(joined)
    mats = [
        {**summarize(g), "material_id": m, "material_name": g.iloc[0].material_name}
        for m, g in merged.groupby("material_id")
    ]
    conds = [
        {
            **summarize(g),
            "source_protocol_ordinal": int(c),
            "condition_folder": g.iloc[0].condition_folder,
            "target_force_n": float(g.iloc[0].target_force_n),
        }
        for c, g in merged.groupby("source_protocol_ordinal")
    ]
    summaries = []
    for rule in RULES:
        frame = pd.DataFrame(sensitivity[rule["rule_id"]])
        for label, subset in [
            ("all_evaluable", frame),
            ("complete_protocol_grid", frame[frame.evaluated]),
        ]:
            cv = quant(subset, "between_mean_cv_pct")
            summaries.append(
                dict(
                    **rule,
                    scope=label,
                    found=int(subset.common_stage.eq(True).sum()),
                    assessed=int(subset.common_stage.notna().sum()),
                    groups=len(subset),
                    cv_median_pct=cv["median"],
                    cv_p90_pct=cv["p90"],
                )
            )
    write("rule_sensitivity.csv", summaries)
    rec = pd.DataFrame(record_coverage)
    stats = dict(
        overall=summarize(merged),
        by_material=mats,
        by_condition=conds,
        record_coverage=dict(
            found=int(rec.any_found.eq(True).sum()),
            evaluated=int(rec.any_found.notna().sum()),
            total=len(rec),
        ),
        primary_rule=PRIMARY,
        force_outcomes=merged.groupby("source_protocol_ordinal").evaluated.sum().to_dict(),
    )
    if revision is not None:
        stats["press_recovery"] = json.loads(
            (revision / "press_recovery_summary.json").read_text(encoding="utf-8")
        )
        assert int(merged.motion_recovered.sum()) == stats["press_recovery"]["recovered_groups"]
        assert merged.evaluated.all()
    qa = verify_windows(audit_windows)
    FORCE.write_json(DATA / "summary.json", stats)
    FORCE.write_json(DATA / "numeric_audit.json", qa)
    print(json.dumps(FORCE.clean(stats["overall"]), ensure_ascii=False, indent=2))
