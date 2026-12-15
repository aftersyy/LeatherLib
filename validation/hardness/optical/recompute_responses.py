"""Regenerate loading-frame optical responses with the original vendor-backed method.
The extractor records its historical 80% eligibility; extract_features.py applies the reported 50% rule.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import cv2
import h5py
import numpy as np
import pandas as pd
import quality_tools as qa
from scipy.ndimage import binary_erosion
from sdk_backend import NativeDepth

ARGS = None
ROOT = None


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def mean_window(t, y, half=0.05):
    out = np.full(len(t), np.nan)
    for ix in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 0.02) + 1):
        if len(ix) < 2:
            continue
        tx = t[ix]
        yy = y[ix]
        dt = np.diff(tx)
        integ = np.r_[0, np.cumsum((yy[1:] + yy[:-1]) * 0.5 * dt)]
        ok = (tx - half >= tx[0]) & (tx + half <= tx[-1])

        def at(q):
            j = np.clip(np.searchsorted(tx, q, side="right") - 1, 0, len(tx) - 2)
            d = q - tx[j]
            return integ[j] + yy[j] * d + 0.5 * (yy[j + 1] - yy[j]) / dt[j] * d * d

        q = tx[ok]
        out[ix[ok]] = (at(q + half) - at(q - half)) / (2 * half)
    return out


def slope(x, y):
    return float(np.polyfit(np.asarray(x) - np.mean(x), y, 1)[0])


def main():
    engine = NativeDepth(ARGS.sdk_dir)
    mask = engine.mask
    pixel = binary_erosion(mask, iterations=5)
    pixel[:48] = False
    pixel[208:] = False
    pixel[:, :48] = False
    pixel[:, 272:] = False
    edge = pixel & (cv2.distanceTransform(pixel.astype(np.uint8), cv2.DIST_L2, 5) <= 5)
    source = ARGS.dataset_root
    index = pd.read_csv(source / "trials.csv")
    index = index[index.condition_code == "P02"].copy()
    index["record_id"] = index.h5_path.map(lambda p: Path(p).stem)
    if ARGS.record_id:
        index = index[index.record_id.isin(ARGS.record_id)]
    if not len(index):
        raise ValueError("No matching P02 record")
    (ROOT / "cache").mkdir(exist_ok=True)
    allrows = []
    start = time.time()

    def flow(image, ref):
        engine.tracker.setBaseFrame(np.ascontiguousarray(ref[engine.sl]))
        local = np.array(
            engine.tracker.t(np.ascontiguousarray(image[engine.sl])), np.float32, copy=True
        )
        local[~engine.roi_mask] = 0
        full = np.zeros((240, 320, 2), np.float32)
        full[engine.sl] = local
        full[~mask] = 0
        return full

    for n, (_, r) in enumerate(index.iterrows(), 1):
        path = ROOT / "cache" / f"{r.record_id}.json"
        if path.exists() and ARGS.reuse_cache:
            allrows += json.loads(path.read_text(encoding="utf8"))["sites"]
            continue
        base = dict(
            record_id=r.record_id,
            specimen_id=r.specimen_id,
            repeat_index=int(r.repeat_index),
            h5_path=r.h5_path,
            video_path=r.video_path,
        )
        with h5py.File(source / r.h5_path, "r") as h:
            a = h["frames"]
            vt = a["mcu_time_us_estimated"][:] / 1e6
            valid = a["valid"][:].astype(bool)
            pose = a["pose"][:]
            vi = a["video_index"][:].astype(int)
            ft = h["force/time_us"][:] / 1e6
            force = h["force/world"][:, 2]
            st = h["motion/time_us"][:] / 1e6
            native = h["motion/pose"][:]
            force_left = a["force_start_index"][:]
            force_right = a["force_stop_index"][:]
        good = np.flatnonzero(valid & np.isfinite(vt) & np.isfinite(pose).all(1))
        lo = vt[good[0]]
        offset = np.median(force[(ft >= ft[0]) & (ft <= ft[0] + 2)])
        fn = -(force - offset)
        smooth = mean_window(ft, fn)
        vf = np.full(len(vt), np.nan)
        for k in good:
            aa = int(force_left[k])
            bb = int(force_right[k])
            if 0 <= aa < bb <= len(fn):
                vf[k] = float(np.mean(fn[aa:bb]))
        initial = pose[good[0], :2]
        centers = [initial, initial + [20, 0], initial + [20, 20]]
        found = None
        tier = None
        velocity = np.column_stack(
            [
                (np.interp(vt + 0.1, st, native[:, c]) - np.interp(vt - 0.1, st, native[:, c]))
                / 0.2
                for c in range(3)
            ]
        )
        first_contact = good[vf[good] > 0.2]
        if len(first_contact):
            k = int(first_contact[0])
            low = (
                valid
                & np.isfinite(vt)
                & (vt < vt[k] - 0.3)
                & (abs(vf) < 0.15)
                & (pose[:, 2] > pose[k, 2] + 2)
            )
            for tier_name, gate in [
                ("XYZ_stationary", np.linalg.norm(velocity, axis=1) < 0.1),
                ("Z_only_stationary", abs(velocity[:, 2]) < 0.1),
                ("low_force_moving", np.ones(len(vt), bool)),
            ]:
                ids = np.flatnonzero(low & gate)
                groups = np.split(
                    ids, np.flatnonzero((np.diff(ids) > 1) | (np.diff(vt[ids]) > 0.06)) + 1
                )
                groups = [g for g in groups if len(g) >= 12 and vt[g[-1]] - vt[g[0]] >= 0.3]
                if groups:
                    g = max(groups, key=lambda a: vt[a[-1]] - vt[a[0]])
                    found = np.unique(g[np.linspace(0, len(g) - 1, min(24, len(g))).astype(int)])
                    tier = tier_name
                    break
        sites = []
        windows = []
        for si in [1, 2, 3]:
            b = {
                **base,
                "site_index": si,
                "eligible": False,
                "reason": "",
                "q_time_slope": None,
                "q_displacement_slope": None,
            }
            zone = (
                valid
                & np.isfinite(vt)
                & (np.linalg.norm(pose[:, :2] - centers[si - 1], axis=1) <= 1)
            )
            z = np.flatnonzero(zone)
            reason = ""
            if found is None:
                reason = "no_lowload_static_reference"
            elif not len(z):
                reason = "no_site_frames"
            else:
                ids = np.flatnonzero((ft >= vt[z[0]]) & (ft <= vt[z[-1]]))
                c0 = ids[smooth[ids] >= 0.5]
                c1 = ids[smooth[ids] >= 3]
                if not len(c0) or not len(c1):
                    reason = "missing_first_crossing"
                else:

                    def crossing(j, level):
                        k = j - 1
                        return (
                            float(
                                ft[k]
                                + (level - smooth[k]) / (smooth[j] - smooth[k]) * (ft[j] - ft[k])
                            )
                            if k >= 0 and smooth[k] < level < smooth[j]
                            else float(ft[j])
                        )

                    t0 = crossing(int(c0[0]), 0.5)
                    t1 = crossing(int(c1[0]), 3)
                    ids = np.flatnonzero(zone & (vt >= t0) & (vt <= t1) & (vf <= 3.25))
                    mi = np.flatnonzero((st >= t0) & (st <= t1))
                    b.update(start_s=t0, end_s=t1, all_frames=len(ids))
                    if len(ids) < 4 or len(mi) < 4:
                        reason = "fewer_than4_loading_frames_or_motion_rows"
                    elif t1 - t0 < 0.04 or np.ptp(vf[ids]) < 1 or np.max(np.diff(vt[ids])) > 0.075:
                        reason = "duration_force_span_or_frame_gap"
                    else:
                        travel = np.diff(-native[mi, 2])
                        forward = np.maximum(travel, 0).sum()
                        back = np.maximum(-travel, 0).sum()
                        if (
                            -native[mi[-1], 2] + native[mi[0], 2] < 0.02
                            or back / max(forward, 1e-12) > 0.1
                        ):
                            reason = "travel_or_reversal"
                    if not reason:
                        windows.append((len(sites), ids))
            b["reason"] = reason
            sites.append(b)
        if windows:
            request = set(vi[found].tolist())
            request.update(int(vi[k]) for _, ids in windows for k in ids)
            cap = cv2.VideoCapture(str(source / r.video_path))
            decoded = {}
            raws = {}
            for ix in sorted(request):
                cap.set(cv2.CAP_PROP_POS_FRAMES, ix)
                ok, bgr = cap.read()
                if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - ix - 1) > 0.5:
                    raise RuntimeError(("decode", r.record_id, ix))
                raw = cv2.resize(
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (320, 240), interpolation=cv2.INTER_AREA
                )
                raws[ix] = raw
                decoded[ix] = engine.sdk.DMV1._DMV1__transform(engine.context, raw)
            cap.release()
            rawstack = np.array([raws[int(vi[k])] for k in found])
            stack = np.array([decoded[int(vi[k])] for k in found])
            choice = int(
                np.argmin(
                    np.mean(abs(rawstack.astype(float) - np.median(rawstack, axis=0)), axis=(1, 2))
                )
            )
            ref = stack[choice]
            remaining = np.delete(found, choice)
            calids = remaining[::2]
            checkids = remaining[1::2]
            cal = np.array([decoded[int(vi[k])] for k in calids])
            bg = np.array([decoded[int(vi[k])] for k in checkids])
            tau = max(5.0, float(np.quantile(abs(cal[:, pixel].astype(float) - ref[pixel]), 0.995)))
            bgmass = (
                np.maximum(abs(bg[:, pixel].astype(float) - ref[pixel]) - tau, 0).sum(axis=1).max()
            )
            background = []
            for k in [remaining[0], remaining[len(remaining) // 2], remaining[-1]]:
                im = decoded[int(vi[k])]
                f = flow(im, ref)
                ph = qa.brightness_affine(ref[pixel], im[pixel])
                background.append(
                    dict(
                        flow_p95=float(np.percentile(np.linalg.norm(f[pixel], axis=1), 95)),
                        gain=float(ph["gain"]),
                        offset=float(ph["offset"]),
                    )
                )
            bgpass = bool(
                np.max(np.mean(abs(bg[:, pixel].astype(float) - ref[pixel]) > tau, axis=1)) <= 0.02
                and all(
                    b["flow_p95"] <= 0.5 and 0.95 <= b["gain"] <= 1.05 and abs(b["offset"]) <= 3
                    for b in background
                )
            )
            for j, ids in windows:
                frames = []
                for k in ids:
                    image = decoded[int(vi[k])]
                    f = flow(image, ref)
                    d = engine.depth(f)
                    back = flow(ref, image)
                    fb = qa.backward_forward_consistency(f, back, pixel)["p95_px"]
                    w = np.maximum(abs(image.astype(float) - ref.astype(float)) - tau, 0)
                    w[~pixel] = 0
                    mass = w.sum()
                    boundary = float(w[edge].sum() / mass) if mass else 1.0
                    contact = mask & (d > 0.1)
                    frames.append(
                        dict(
                            video_index=int(vi[k]),
                            time_s=float(vt[k]),
                            displacement=float(-pose[k, 2]),
                            force=float(vf[k]),
                            fb=float(fb),
                            boundary=boundary,
                            q=float(np.mean(abs(d[contact]))) if contact.sum() >= 25 else None,
                            pass_qa=bool(
                                mass > bgmass
                                and boundary <= 0.2
                                and fb <= 1.5
                                and contact.sum() >= 25
                            ),
                        )
                    )
                accepted = [f for f in frames if f["pass_qa"]]
                b = sites[j]
                b.update(
                    frames=frames,
                    reference_indices=[int(vi[found[choice]])],
                    reference_tier=tier,
                    noise_indices=vi[checkids].tolist(),
                    calibration_indices=vi[calids].tolist(),
                    gray_threshold=tau,
                    accepted_frames=len(accepted),
                )
                b.update(background_pass=bgpass, background_checks=background)
                if not bgpass:
                    b["reason"] = "background_QA_failed"
                elif any(f["fb"] > 1.5 for f in frames):
                    b["reason"] = "tracking_failed"
                elif len(accepted) < max(4, 0.8 * len(frames)):
                    b["reason"] = "fewer_than4_or80percent_QA"
                elif (
                    max(np.diff([f["time_s"] for f in accepted])) > 0.075
                    or np.ptp([f["force"] for f in accepted]) < 1
                    or accepted[-1]["displacement"] - accepted[0]["displacement"] < 0.02
                ):
                    b["reason"] = "accepted_span_gap_or_travel"
                else:
                    b.update(
                        eligible=True,
                        q_time_slope=slope(
                            [f["time_s"] for f in accepted], [f["q"] for f in accepted]
                        ),
                        q_displacement_slope=slope(
                            [f["displacement"] for f in accepted], [f["q"] for f in accepted]
                        ),
                    )
            np.savez_compressed(
                ROOT / "cache" / f"{r.record_id}_reference.npz", reference=ref, noise=bg
            )
        save(path, dict(sites=sites))
        allrows += sites
        print(
            n,
            len(index),
            r.specimen_id,
            "initial_80pct_gate",
            sum(s["eligible"] for s in sites),
            "seconds",
            round(time.time() - start),
            flush=True,
        )
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from feature_rules import qualify

    for item in allrows:
        item["eligible_at_80pct"] = item.pop("eligible")
        item["eligible_at_50pct"] = bool(qualify(item, 0.5)[0])
    pd.DataFrame([{k: v for k, v in r.items() if k != "frames"} for r in allrows]).to_csv(
        ROOT / "new_sites.csv", index=False, encoding="utf-8-sig"
    )
    engine.close()
    save(ROOT / "loading_sites.json", allrows)
    print(
        "DONE",
        len(allrows),
        "segments; apply extract_features.py for the reported 50% gate",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--sdk-dir", type=Path, required=True)
    ap.add_argument("--record-id", action="append")
    ap.add_argument(
        "--reuse-cache",
        action="store_true",
        help="Explicitly reuse this output directory only when source data and method are unchanged",
    )
    ARGS = ap.parse_args()
    ARGS.dataset_root = ARGS.dataset_root.resolve()
    ROOT = ARGS.output_dir.resolve()
    if ROOT.is_relative_to(ARGS.dataset_root):
        raise ValueError("Output must be outside the released dataset")
    ROOT.mkdir(parents=True, exist_ok=True)
    main()
