"""Figure 8. Forward displacement on the reference image of Leather_006."""

import cv2
import numpy as np
from .fields import geometry, flow, read_images, vector_quality, write_table, setup
from .plot8 import create

# Times in seconds for the individual recordings in this example.
plan = {
    "L2": [
        (
            "Loading + twist",
            ["Approach", "Load onset", "Loading I", "Loading II", "Loading III", "Loaded"],
            [18.35, 18.71, 18.77, 18.83, 18.93, 19.12],
        ),
        (
            "Torsion",
            ["Early twist", "Mid-twist", "Peak angle", "Return I", "Return II", "Near start"],
            [19.65, 22.4, 28.0, 32.0, 35.7, 39.65],
        ),
        (
            "Y sliding",
            [
                "Before slide",
                "Early slide",
                "Mid-slide",
                "Late slide",
                "End of slide",
                "After lift",
            ],
            [44.3, 46.2, 56.9, 66.4, 69.16, 71.15],
        ),
    ],
    "P02": [
        (
            "Indentation",
            ["Approach", "Initial load", "Peak load", "Hold", "Unloading", "After lift"],
            [15.5, 15.75, 16.05, 19, 22.4, 23.0],
        )
    ],
    "S07": [
        (
            "Y sliding",
            ["Preload", "Slide onset", "Early slide", "Mid-slide", "Near end", "After lift"],
            [17.55, 18.72, 20.0, 33.47, 48.38, 53.62],
        )
    ],
    "T02": [
        (
            "Torsion",
            ["Preload", "Twist onset", "Mid-twist", "Peak angle", "Return twist", "Near start"],
            [16.47, 16.89, 18.86, 21.44, 24.08, 26.25],
        )
    ],
}


def analyze(data, out, condition, rows, vectors, references):
    r = data.trial("Leather_006", condition, 1)
    rid = r["record_id"]
    with data.open(r) as h:
        a = h["frames"]
        ft = h["force/time_us"][:] / 1e6
        fz = h["force/world"][:, 2].astype(float)
        time = a["mcu_time_us_estimated"][:] / 1e6
        host = a["image_monotonic_ns"][:]
        valid = a["valid"][:].astype(bool)
        pose = a["pose"][:]
        aa, bb = a["force_start_index"][:], a["force_stop_index"][:]
        seg, fs = h["force/segment_id"][:], a["segment_id"][:]
        if not np.array_equal(a["video_index"][:], np.arange(r["image_frames"])):
            raise ValueError("Unexpected video indexing")
    start = max(time[np.isfinite(time)][0], ft[0])
    bias = np.median(fz[(ft >= start) & (ft <= start + 2)])
    valid &= np.isfinite(time) & np.isfinite(pose).all(1) & (aa >= 0) & (bb > aa) & (bb <= len(fz))
    fn = np.full(len(time), np.nan)
    cs = np.r_[0.0, np.cumsum(fz)]
    fn[valid] = bias - (cs[bb[valid]] - cs[aa[valid]]) / (bb[valid] - aa[valid])
    valid &= np.isfinite(fn)
    t = time - start
    early = np.flatnonzero(host - host[0] <= 2_000_000_000)
    refs = early[np.linspace(0, len(early) - 1, min(24, len(early))).astype(int)]
    stages = []
    for label, titles, targets in plan[condition]:
        for title, target in zip(titles, targets):
            i = np.argmin(np.where(valid, abs(t - target), np.inf))
            if title == "Peak load":
                ix = np.flatnonzero(valid & (t > 15.7) & (t < 21.56))
                i = ix[np.argmax(fn[ix])]
            if not valid[i] or abs(t[i] - target) >= 0.025:
                raise ValueError(f"Missing frame for {rid} at {target} s")
            stages.append((i, label, title, target))
    indices = [s[0] for s in stages]
    ref, scores, raw, images = read_images(data.path(r, "video_path"), refs, indices)
    if not valid[ref] or np.max(abs(fn[early[valid[early]]])) >= 0.2:
        raise ValueError("Expected an unloaded reference")
    references.extend(
        dict(
            record=rid,
            video_index=i,
            t_s=t[i],
            mean_abs_gray_difference=val,
            selected=int(i == ref),
        )
        for i, val in zip(refs, scores)
    )
    mask, support = geometry()
    yy, xx = np.mgrid[52:208:8, 52:272:8]
    keep = support[yy, xx]
    yy, xx = yy[keep], xx[keep]
    reference = images[ref]
    collected = []
    for i, label, title, target in stages:
        k = np.searchsorted(ft, time[i])
        if not (
            0 < k < len(ft) and 0 < ft[k] - ft[k - 1] <= 0.02 and seg[k - 1] == fs[i] == seg[k]
        ):
            raise ValueError(f"Missing force support at frame {i}")
        force = bias - np.interp(time[i], ft[k - 1 : k + 1], fz[k - 1 : k + 1])
        current = images[i]
        forward = flow(reference, current, mask)
        reverse = flow(current, reference, mask)
        err, s0, s1, end, ok = vector_quality(reference, current, forward, reverse, support)
        collected.append((current, forward, reverse, err, ok))
        image = f"raw/{rid}_{i:04d}.png"
        cv2.imencode(".png", raw[i])[1].tofile(out / image)
        rows.append(
            dict(
                record=rid,
                action=label,
                label=title,
                video_index=i,
                target_time_s=target,
                t_s=t[i],
                Fn_N=force,
                Fn_frame_mean_N=fn[i],
                ref_index=ref,
                valid_arrows=int(ok[yy, xx].sum()),
                image=image,
            )
        )
        for x, y in zip(xx, yy):
            vectors.append(
                dict(
                    record=rid,
                    video_index=i,
                    x_px=x,
                    y_px=y,
                    dx_px=forward[y, x, 0],
                    dy_px=forward[y, x, 1],
                    norm_px=np.linalg.norm(forward[y, x]),
                    closure_px=err[y, x],
                    sd_ref=s0[y, x],
                    sd_frame=s1[y, x],
                    endpoint_ok=int(end[y, x]),
                    valid=int(ok[y, x]),
                )
            )
    np.savez_compressed(
        out / "fields" / f"{rid}.npz",
        frame=indices,
        reference=reference,
        rectified=[q[0] for q in collected],
        forward=[q[1] for q in collected],
        reverse=[q[2] for q in collected],
        fb_error=[q[3] for q in collected],
        valid=[q[4] for q in collected],
        sensor_mask=mask,
        support=support,
        grid_x=xx,
        grid_y=yy,
    )


def main():
    data, out, args = setup(__doc__, continuous=True)
    (out / "raw").mkdir()
    (out / "fields").mkdir()
    rows, vectors, references = [], [], []
    for c in ["L2"] if args.continuous else ["P02", "S07", "T02"]:
        analyze(data, out, c, rows, vectors, references)
    write_table(out / "frames.csv", rows)
    write_table(out / "vectors.csv", vectors)
    write_table(out / "references.csv", references)
    create(out, args.continuous)


if __name__ == "__main__":
    main()
