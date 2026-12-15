"""Plot three image frames, normal force and Z displacement without joining gaps."""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leatherlib import Dataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--specimen", default="Leather_001")
    p.add_argument("--condition", default="P02")
    p.add_argument("--repeat", type=int, default=1)
    a = p.parse_args()
    ds = Dataset(a.root)
    if (
        a.output.resolve().is_relative_to(ds.root)
        or a.output.exists()
        or a.output.suffix.lower() not in [".png", ".pdf", ".svg"]
    ):
        p.error("Choose a new output figure outside the dataset (.png, .pdf or .svg)")
    r = ds.trial(a.specimen, a.condition, a.repeat)
    with ds.open(r) as h:
        fr = h["frames"]
        valid = fr["valid"][:].astype(bool)
        ix = np.flatnonzero(valid)
        if len(ix) < 3:
            raise ValueError("At least three supported frames required")
        where = ix[len(ix) // 2]
        sid = fr["segment_id"][where]
        ix = ix[fr["segment_id"][:][ix] == sid]
        x = fr["mcu_time_us_estimated"][:][ix] / 1e6
        x -= x[0]
        z = fr["pose"][:, 2][ix]
        force = h["force/world"][:, 2]
        start = fr["force_start_index"][:][ix]
        stop = fr["force_stop_index"][:][ix]
        fn = np.array([-force[l:u].mean(dtype=float) for l, u in zip(start, stop)])
        video_index = fr["video_index"][:][ix]
    fig = plt.figure(figsize=(10, 6), layout="constrained")
    grid = fig.add_gridspec(3, 3)
    cap = cv2.VideoCapture(str(ds.path(r, "video_path")))
    chosen = np.linspace(0, len(ix) - 1, 5, dtype=int)[1:4]
    colors = ["#147264", "#B95528", "#6249A3"]
    try:
        for col, j in enumerate(chosen):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(video_index[j]))
            ok, img = cap.read()
            if not ok:
                raise OSError("Video decode failed")
            ax = fig.add_subplot(grid[0, col])
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(f"Frame {video_index[j]}   {x[j]:.2f} s", color=colors[col])
            ax.axis("off")
    finally:
        cap.release()
    cuts = np.flatnonzero((np.diff(ix) > 1) | (np.diff(x) > 0.05) | (np.diff(x) <= 0)) + 1
    for row, (series, label) in enumerate([(fn, "Mean −Fz (N)"), (z - z[0], "Relative Z (mm)")], 1):
        ax = fig.add_subplot(grid[row, :])
        for part in np.split(np.arange(len(x)), cuts):
            ax.plot(x[part], series[part], color="#163952", linewidth=1.1)
        for j, c in zip(chosen, colors):
            ax.axvline(x[j], color=c, ls="--", lw=1)
        ax.set_ylabel(label)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    ax.set_xlabel("Seconds since first supported frame in this clock segment")
    fig.suptitle(r["record_id"])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
