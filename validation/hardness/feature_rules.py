import numpy as np


def qualify(row, ratio):
    frames = row.get("frames", [])
    used = [f for f in frames if f["pass_qa"]]
    if not frames:
        return False, row["reason"], used
    if not row.get("background_pass", False):
        return False, "background_QA_failed", used
    if any(f["fb"] > 1.5 for f in frames):
        return False, "tracking_failed", used
    if len(used) < 4:
        return False, "fewer_than4_accepted", used
    if len(used) < ratio * len(frames):
        return False, "accepted_fraction", used
    t = np.array([f["time_s"] for f in used])
    force = np.array([f["force"] for f in used])
    z = np.array([f["displacement"] for f in used])
    if max(np.diff(t)) > 0.075:
        return False, "accepted_gap", used
    if np.ptp(force) < 1:
        return False, "accepted_force_span", used
    if z[-1] - z[0] < 0.02:
        return False, "accepted_travel", used
    return True, "", used


def slope(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    return float(((x - x.mean()) @ (y - y.mean())) / np.sum((x - x.mean()) ** 2))
