import motion as MOTION
import numpy as np
import stable_force as FORCE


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
