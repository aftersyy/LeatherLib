"""Motion-supported press fallback, used only if command localization fails."""

import motion as MOTION
import numpy as np

DT = 0.020
PRESS_OFFSETS = {11: (6.20, 0.03), 12: (6.80, 0.70)}


def phase_bounds(t, steps, segment, c):
    prior_z, next_z = steps[:-1, 2], steps[1:, 2]
    indices = np.flatnonzero((prior_z == 1280) & (next_z == 2347)) + 1
    if len(indices) != 3:
        raise ValueError(f"Expected three retract transitions, found {len(indices)}")
    bounds = []
    xy_positions = []
    from_retract_start, from_retract_stop = PRESS_OFFSETS[c]
    for i in indices:
        sid = int(segment[i])
        a, b = float(t[i] - from_retract_start), float(t[i] - from_retract_stop)
        support = (segment == sid) & (t >= a) & (t < t[i])
        ii = np.flatnonzero(support)
        if (
            len(ii) < 2
            or segment[i - 1] != sid
            or t[i] - t[i - 1] > 0.05
            or t[ii[0]] - a > 0.05
            or np.max(np.diff(t[ii])) > 0.05
            or not np.all(steps[ii, 2] == 1280)
            or not np.all(steps[ii, :2] == steps[i, :2])
        ):
            raise ValueError(
                "Motion samples do not support a same-position pre-retraction interval"
            )
        xy_positions.append(tuple(steps[i, :2]))
        bounds.append((a, b, sid, float(t[i])))
    if len(set(xy_positions)) != 3 or not all(a[1] < b[0] for a, b in zip(bounds, bounds[1:])):
        raise ValueError("The three ordered presses must be at separate XY positions")
    return bounds


def stage_curve(a, b, sid, t, fs, f):
    mask = (fs == sid) & np.isfinite(t) & np.isfinite(f)
    tt, ff = MOTION.ordered_unique(t[mask], f[mask])
    n = int(np.floor((b - a + 1e-10) / DT))
    edges = a + np.arange(n + 1) * DT
    fn = MOTION.integrate_bins(tt, ff, edges, 0.020)
    return fn
