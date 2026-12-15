"""Frozen earliest-qualified stable-force windows and equal-specimen summaries."""

import itertools
import json
import math

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

DT = 0.020
VERSION = "stable-load-v1-earliest-independent-window"
NAN = float("nan")
STAT_FIELDS = [
    "between_mean_fn_n",
    "between_mean_sd_n",
    "between_mean_cv_pct",
    "mean_fn_min_n",
    "mean_fn_max_n",
    "mean_fn_spread_n",
    "mean_fn_spread_target_pct",
    "between_mean_bias_target_pct",
    "between_mean_sd_target_pct",
    "within_sd_rms_n",
    "within_sd_min_n",
    "within_sd_max_n",
    "within_sd_spread_n",
    "within_sd_rms_target_pct",
    "within_sd_min_target_pct",
    "within_sd_max_target_pct",
    "within_sd_spread_target_pct",
    "window_start_min_s",
    "window_start_max_s",
    "window_start_spread_s",
]


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def write_json(path, obj):
    path.write_text(
        json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def rules():
    out = []
    for length, band, sd in itertools.product(
        (0.5, 1.0, 2.0), (0.05, 0.10, 0.15), (0.025, 0.05, 0.075)
    ):
        token = lambda v: f"{v:g}".replace(".", "p")
        out.append(
            {
                "rule_id": f"L{int(length * 1000)}ms_B{token(100 * band)}pct_SD{token(100 * sd)}pct",
                "window_seconds": length,
                "window_bins": int(round(length / DT)),
                "band_fraction": band,
                "sd_fraction": sd,
                "drift_fraction": 0.05,
                "minimum_inband_count": int(math.ceil(0.95 * round(length / DT))),
                "primary": length == 1.0 and band == 0.10 and sd == 0.05,
            }
        )
    return out


def rolling_features(fn, target, length):
    n = int(round(length / DT))
    if len(fn) < n:
        return None
    windows = sliding_window_view(fn, n)
    complete = np.isfinite(windows).all(axis=1)
    mean = np.mean(windows, axis=1)
    sd = np.std(windows, axis=1, ddof=1)
    drift = np.mean(windows[:, -10:], axis=1) - np.mean(windows[:, :10], axis=1)
    inband = {
        band: np.count_nonzero(np.abs(windows - target) <= band * target + 1e-12 * target, axis=1)
        for band in (0.05, 0.10, 0.15)
    }
    return {"complete": complete, "mean": mean, "sd": sd, "drift": drift, "inband": inband}


def choose(meta, fn, motion, feature, rule):
    n = rule["window_bins"]
    target = meta["target_force_n"]
    tol = 1e-12 * target
    row = {
        **meta,
        "rule_id": rule["rule_id"],
        "window_seconds": rule["window_seconds"],
        "window_bins": n,
        "band_fraction": rule["band_fraction"],
        "sd_fraction": rule["sd_fraction"],
        "found": False,
        "reason": "",
        "total_candidates": max(0, len(fn) - n + 1),
        "complete_candidates": 0,
        "qualified_candidates": 0,
        "fail_source": 0,
        "fail_mean_band": 0,
        "fail_inband": 0,
        "fail_sd": 0,
        "fail_drift": 0,
        "window_bin_i": NAN,
        "window_start_phase_elapsed_s": NAN,
        "window_end_phase_elapsed_s": NAN,
        "window_start_mcu_s": NAN,
        "window_end_mcu_s": NAN,
        "mean_fn_n": NAN,
        "within_sd_n": NAN,
        "within_cv_pct": NAN,
        "mean_bias_target_pct": NAN,
        "within_sd_target_pct": NAN,
        "drift_n": NAN,
        "drift_target_pct": NAN,
        "drift_abs_target_pct": NAN,
        "inband_count": NAN,
        "inband_fraction": NAN,
        "maximum_bin_abs_deviation_target_pct": NAN,
        "motion_valid_bin_count": NAN,
        "motion_support_fraction": NAN,
        "motion_first_relative_bin_mean": NAN,
        "motion_last_relative_bin_mean": NAN,
    }
    if not meta["upstream_detected"]:
        row["reason"] = "upstream_stage_not_detected"
        return row
    if feature is None:
        row["reason"] = "stage_shorter_than_window"
        return row
    complete = feature["complete"]
    mean_good = np.abs(feature["mean"] - target) <= rule["band_fraction"] * target + tol
    band_good = feature["inband"][rule["band_fraction"]] >= rule["minimum_inband_count"]
    sd_good = feature["sd"] <= rule["sd_fraction"] * target + tol
    drift_good = np.abs(feature["drift"]) <= rule["drift_fraction"] * target + tol
    good = complete & mean_good & band_good & sd_good & drift_good
    row.update(
        complete_candidates=int(complete.sum()),
        qualified_candidates=int(good.sum()),
        fail_source=int((~complete).sum()),
        fail_mean_band=int((complete & ~mean_good).sum()),
        fail_inband=int((complete & ~band_good).sum()),
        fail_sd=int((complete & ~sd_good).sum()),
        fail_drift=int((complete & ~drift_good).sum()),
    )
    if not good.any():
        row["reason"] = (
            "no_complete_source_window" if not complete.any() else "no_window_meeting_all_criteria"
        )
        return row
    index = int(np.flatnonzero(good)[0])
    values = fn[index : index + n]
    mm = motion[index : index + n]
    mean, sd, drift = (
        float(feature["mean"][index]),
        float(feature["sd"][index]),
        float(feature["drift"][index]),
    )
    start, end = index * DT, (index + n) * DT
    row.update(
        found=True,
        window_bin_i=index,
        window_start_phase_elapsed_s=start,
        window_end_phase_elapsed_s=end,
        window_start_mcu_s=meta["stage_t0_mcu_s"] + start,
        window_end_mcu_s=meta["stage_t0_mcu_s"] + end,
        mean_fn_n=mean,
        within_sd_n=sd,
        within_cv_pct=100 * sd / mean,
        mean_bias_target_pct=100 * (mean - target) / target,
        within_sd_target_pct=100 * sd / target,
        drift_n=drift,
        drift_target_pct=100 * drift / target,
        drift_abs_target_pct=100 * abs(drift) / target,
        inband_count=int(feature["inband"][rule["band_fraction"]][index]),
        inband_fraction=float(feature["inband"][rule["band_fraction"]][index] / n),
        maximum_bin_abs_deviation_target_pct=float(100 * np.max(np.abs(values - target)) / target),
        motion_valid_bin_count=int(np.isfinite(mm).sum()),
        motion_support_fraction=float(np.isfinite(mm).sum() / n),
        motion_first_relative_bin_mean=float(mm[0]),
        motion_last_relative_bin_mean=float(mm[-1]),
    )
    return row


def sample_statistics(values):
    a = np.asarray(values, float)
    if len(a) < 3 or not np.isfinite(a).all():
        return NAN, NAN, NAN
    mean, sd = float(a.mean()), float(a.std(ddof=1))
    return mean, sd, float(100 * sd / mean) if np.all(a > 0) else NAN


def group_stage(group, stage, records, lookup, rule):
    cohort, material, cid = (
        group["cohort"],
        group["material_id"],
        int(group["source_protocol_ordinal"]),
    )
    rows = [lookup[(rid, stage["stage"])] for rid in records]
    target = rows[0]["target_force_n"]
    all_found = all(r["found"] for r in rows) and len(rows) >= 3
    means = [r["mean_fn_n"] if r["found"] else NAN for r in rows]
    sds = [r["within_sd_n"] if r["found"] else NAN for r in rows]
    starts = [r["window_start_phase_elapsed_s"] if r["found"] else NAN for r in rows]
    q = {
        "rule_id": rule["rule_id"],
        "cohort": cohort,
        "material_id": material,
        "material_name": rows[0]["material_name"],
        "source_protocol_ordinal": cid,
        "stage": stage["stage"],
        "stage_index": stage["stage_index"],
        "kind": stage["kind"],
        "target_force_n": target,
        "n_records": len(rows),
        "n_found": sum(r["found"] for r in rows),
        "all_found": all_found,
        "record_ids": "|".join(records),
        "mean_fn_values_json": json.dumps(clean(means)),
        "within_sd_values_json": json.dumps(clean(sds)),
        "window_start_elapsed_values_json": json.dumps(clean(starts)),
        **{name: NAN for name in STAT_FIELDS},
    }
    for i, (mean, sd, start) in enumerate(zip(means, sds, starts), 1):
        q[f"mean_fn_{i}_n"] = mean
        q[f"within_sd_{i}_n"] = sd
        q[f"window_start_{i}_s"] = start
    if all_found:
        mean, sd, cv = sample_statistics(means)
        q.update(
            between_mean_fn_n=mean,
            between_mean_sd_n=sd,
            between_mean_cv_pct=cv,
            mean_fn_min_n=min(means),
            mean_fn_max_n=max(means),
            mean_fn_spread_n=max(means) - min(means),
            mean_fn_spread_target_pct=100 * (max(means) - min(means)) / target,
            between_mean_bias_target_pct=100 * (mean - target) / target,
            between_mean_sd_target_pct=100 * sd / target,
            within_sd_rms_n=float(np.sqrt(np.mean(np.asarray(sds) ** 2))),
            within_sd_min_n=min(sds),
            within_sd_max_n=max(sds),
            within_sd_spread_n=max(sds) - min(sds),
            window_start_min_s=min(starts),
            window_start_max_s=max(starts),
            window_start_spread_s=max(starts) - min(starts),
        )
        for suffix in ("rms", "min", "max", "spread"):
            q[f"within_sd_{suffix}_target_pct"] = 100 * q[f"within_sd_{suffix}_n"] / target
    return q


def weighted_quantiles(rows, field):
    g = pd.DataFrame(rows)
    g = g[np.isfinite(g[field])]
    if g.empty:
        return {"n_valid": 0, "n_materials": 0, "median": NAN, "p90": NAN, "maximum": NAN}
    weights = 1 / g.groupby("material_id")[field].transform("count").to_numpy(float)
    ix = np.argsort(g[field].to_numpy(float), kind="stable")
    values, weights = g[field].to_numpy(float)[ix], weights[ix]
    cumulative = np.cumsum(weights) / weights.sum()
    quantile = lambda p: float(values[min(np.searchsorted(cumulative, p - 1e-12), len(values) - 1)])
    return {
        "n_valid": len(g),
        "n_materials": g.material_id.nunique(),
        "median": quantile(0.5),
        "p90": quantile(0.9),
        "maximum": float(values[-1]),
    }
