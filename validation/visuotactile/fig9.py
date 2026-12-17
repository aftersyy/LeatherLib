"""Figure 9. Displacement-gradient eigenvalues during Leather_002_L2_r02."""

from pathlib import Path
import cv2
import numpy as np
from leatherlib.io import frame, table
from .fields import flow, geometry, grid_fields, read_images, setup, write_table

WINDOWS = Path(__file__).resolve().parents[1] / "repeatability/reference/record_stage_windows.csv"


def first_run(q, t, after, duration=0.15):
    """First uninterrupted run at least duration seconds long."""
    yes = q & (t >= after)
    changes = np.diff(np.r_[False, yes, False].astype(int))
    for i, j in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        if t[j - 1] - t[i] >= duration and np.diff(t[i:j]).max() < 0.020:
            return float(t[i])
    raise ValueError(f"Missing sustained force event after {after} s")


def select_nodes(rid, origin, ft, fn, vt, valid):
    rows = sorted(
        (r for r in table(WINDOWS) if r["record_id"] == rid), key=lambda r: int(r["stage_index"])
    )
    out, back, slide = [
        (float(r["stage_t0_mcu_s"]) - origin, float(r["stage_t1_mcu_s"]) - origin) for r in rows
    ]
    load = first_run(fn > 0.2, ft, 0)
    established = first_run(fn > 0.8, ft, load)
    release = first_run(fn < 0.15, ft, slide[1])
    targets = [
        ("Approach", max(0.1, load - 0.65)),
        ("Load + twist", established + 0.1),
        ("Twist out", np.mean(out)),
        ("Hold", (out[1] + back[0]) / 2),
        ("Twist back", np.mean(back)),
        ("Early slide", slide[0] + 1),
        ("Late slide", slide[0] + 0.75 * (slide[1] - slide[0])),
        ("Released", min(release + 0.6, vt[valid].max() - 0.1)),
    ]
    indices = [int(np.argmin(np.where(valid, abs(vt - t), np.inf))) for _, t in targets]
    if any(abs(vt[i] - t) > 0.04 for i, (_, t) in zip(indices, targets)):
        raise ValueError("No valid image within 40 ms of a target")
    phases = [
        ("Approach", 0),
        ("Twist out", out[0]),
        ("Hold", out[1]),
        ("Return", back[0]),
        ("Transition", back[1]),
        ("Y slide", slide[0]),
        ("Lift", slide[1]),
    ]
    return targets, indices, phases


def analyze(data, out):
    row = data.trial("Leather_002", "L2", 2)
    with data.open(row) as h:
        f = h["frames"]
        vt = f["mcu_time_us_estimated"][:] / 1e6
        valid = f["valid"][:].astype(bool) & np.isfinite(vt)
        if not np.array_equal(f["video_index"][:], np.arange(row["image_frames"])):
            raise ValueError("Unexpected video indexing")
        if len(np.unique(f["segment_id"][:][valid])) != 1:
            raise ValueError("Expected a single clock segment")
        mt = h["motion/time_us"][:] / 1e6
        pose = h["motion/pose"][:].astype(float)
        mv = h["motion/time_valid"][:].astype(bool) & h["motion/pose_valid"][:].astype(bool)
        mv &= np.isfinite(mt) & np.isfinite(pose).all(axis=1)
        mt, pose = mt[mv], pose[mv]
        ft = h["force/time_us"][:] / 1e6
        world = h["force/world"][:].astype(float)
        fv = np.isfinite(ft) & np.isfinite(world).all(axis=1)
        ft, world = ft[fv], world[fv]
        origin = min(mt.min(), ft.min(), vt[valid].min())
        mt -= origin
        ft -= origin
        vt -= origin
        baseline = np.median(world[(ft >= 0) & (ft < 2)], axis=0)
        net = world - baseline
        fn = -net[:, 2]
        targets, indices, phases = select_nodes(row["record_id"], origin, ft, fn, vt, valid)
        nodes = []
        for n, (i, (name, t)) in enumerate(zip(indices, targets), 1):
            sample = frame(h, i)
            force = sample["force_world"].astype(float).mean(axis=0) - baseline
            nodes.append(
                dict(
                    node=n,
                    name=name,
                    target_s=t,
                    time_s=vt[i],
                    video_index=i,
                    Fn_N=-force[2],
                    Ft_vector_mean_N=np.hypot(*force[:2]),
                    force_start_index=sample["force_range"][0],
                    force_stop_index=sample["force_range"][1],
                    **dict(zip(["X_mm", "Y_mm", "Z_mm", "Yaw_deg", "Pitch_deg"], sample["pose"])),
                )
            )
    ids = np.flatnonzero(valid)
    early = ids[(vt[ids] >= vt[ids][0]) & (vt[ids] < vt[ids][0] + 2)]
    refs = early[
        np.unique(np.rint(np.linspace(0, len(early) - 1, min(24, len(early)))).astype(int))
    ]
    ref, scores, raw, images = read_images(data.path(row, "video_path"), refs, indices)
    mask, support = geometry()
    (out / "raw").mkdir()
    fields = []
    for i in indices:
        cv2.imencode(".png", raw[i])[1].tofile(out / "raw" / f"{i:04d}.png")
        inverse = flow(images[i], images[ref], mask)
        fields.append(grid_fields(inverse, support))
    masks, disp, grad, high, low = map(np.stack, zip(*fields))
    valid_cells = masks[0]
    limit = np.quantile(np.abs(np.concatenate([high[:, valid_cells], low[:, valid_cells]])), 0.995)
    x, y = np.meshgrid(
        47.5 + (np.arange(40) + 0.5) * 224 / 40, 47.5 + (np.arange(30) + 0.5) * 160 / 30
    )
    np.savez_compressed(
        out / "figure_data.npz",
        motion_time_s=mt,
        pose=pose,
        force_time_s=ft,
        world_raw=world,
        world_net=net,
        Fn=fn,
        Ft=np.hypot(net[:, 0], net[:, 1]),
        video_time_s=vt,
        image_joint_valid=valid,
        grid_mask=valid_cells,
        points=np.stack([x, y], axis=-1),
        flow=disp,
        gradient=grad,
        lambda_max=high,
        lambda_min=low,
        baseline_world=baseline,
        reference_video_index=ref,
        reference_corrected=images[ref],
        lambda_limit=limit,
        video_index=indices,
        origin_mcu_s=origin,
    )
    write_table(out / "key_nodes.csv", nodes)
    write_table(out / "phases.csv", [dict(stage=name, start_s=t) for name, t in phases])
    write_table(
        out / "references.csv",
        [
            dict(video_index=i, t_s=vt[i], mean_abs_gray_difference=s, selected=int(i == ref))
            for i, s in zip(refs, scores)
        ],
    )
    print(f"Reference {ref}, frames {indices}, {valid_cells.sum()} cells, limit {limit}")


def main():
    data, out, _ = setup(__doc__)
    analyze(data, out)
    from .plot9 import create

    create(out)


if __name__ == "__main__":
    main()
