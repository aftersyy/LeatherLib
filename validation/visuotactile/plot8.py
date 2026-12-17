"""Render the measured vector fields from exported arrays. Python 3.11."""

import csv
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt, colors
from matplotlib.lines import Line2D
from PIL import Image

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 6.3,
        "text.color": "#152a38",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.linewidth": 0.35,
        "axes.unicode_minus": True,
        "svg.hashsalt": "ll8",
        "image.composite_image": False,
    }
)
navy = "#142937"
muted = "#40586a"
teal = "#20778a"
line = "#c2d1d9"
C = colors.LinearSegmentedColormap.from_list(
    "magnitude", ["#cf450e", "#e6621d", "#eb8d24", "#edae32", "#ebc638", "#f3dc53", "#ffef88"]
)
W = 183
H = 100


def create(D, single):
    gain, top = 16, 6
    variant = "L2" if single else "4N"
    stem = "Fig8_" + variant
    with open(D / "frames.csv", encoding="utf-8-sig") as f:
        allrows = list(csv.DictReader(f))
    rows = [r for r in allrows if ("_L2_" in r["record"]) == single]
    assert len(rows) == 18
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor="white")

    def label(x, y, txt, size=6.2, bold=False, ha="left", color=navy, **kw):
        return fig.text(
            x / W,
            1 - y / H,
            txt,
            fontsize=size,
            weight="bold" if bold else "normal",
            ha=ha,
            va="center",
            color=color,
            **kw,
        )

    def rule(x1, y1, x2, y2, color=line, lw=0.38, ls="solid"):
        fig.add_artist(
            Line2D(
                [x1 / W, x2 / W],
                [1 - y1 / H, 1 - y2 / H],
                lw=lw,
                color=color,
                ls=ls,
                transform=fig.transFigure,
            )
        )

    def axes(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    title = "Fingertip-pad displacement fields"
    label(10.4, 3.8, title, 10, True)
    label(
        10.4,
        8.25,
        (
            "Leather_006_L2_r01    /    Continuous interaction    /    1 N target"
            if single
            else "Leather_006    /    Independent trials    /    4 N target    /    Repeat 01"
        ),
        6.6,
        color=muted,
    )
    rule(137.6, 4.0, 144.2, 4.0, teal, 0.79, (0, (2.1, 1.6)))
    label(145.6, 4.0, "Fixed pad boundary", 6.25)
    label(137.6, 8.25, f"8 px grid     /     {gain}× arrow length", 6.3, color=muted)
    rule(2.2, 11.45, 180.8, 11.45)
    x0 = 10.35
    width = 21.28
    gap = 1.08
    h = 16.38
    norm = colors.Normalize(0, top, clip=True)
    n = 0
    clipped = 0
    alltxt = []
    for k in range(3):
        rr = rows[k * 6 : k * 6 + 6]
        r0 = rr[0]
        name = r0["record"]
        with np.load(D / "fields" / (name + ".npz")) as z:
            xx, yy, mask = z["grid_x"], z["grid_y"], z["sensor_mask"]
            y = 14.65 + 26.55 * k
            label(2.5, y - 0.02, "abc"[k], 8.7, True, "center")
            label(5.5, y + 10.78, r0["action"], 7.15, True, "center", rotation=90)
            label(x0 + width / 2, y, "Raw frame", 6.65, True, "center")
            label(
                x0 + width / 2,
                y + 3.21,
                ("First time point" if single else name.split("_")[2] + "  /  First shown"),
                5.55,
                False,
                "center",
                muted,
            )
            ax = axes(x0, y + 5.04, width, h)
            with Image.open(D / r0["image"]) as raw:
                ax.imshow(raw, interpolation="lanczos", aspect="equal")
            ax.set_axis_off()
            label(
                x0 + width / 2,
                y + 20.62,
                "Frame " + r0["video_index"],
                5.45,
                False,
                "center",
                muted,
            )
            for j, r in enumerate(rr):
                x = x0 + (j + 1) * (width + gap)
                ix = np.flatnonzero(z["frame"] == int(r["video_index"])).item()
                q = z["valid"][ix, yy, xx]
                u, v = z["forward"][ix, yy[q], xx[q]].T
                X, Y = xx[q], yy[q]
                assert len(X) == int(r["valid_arrows"])
                n += len(X)
                label(x + width / 2, y, r["label"], 6.32, True, "center")
                ts = float(r["t_s"])
                fn = float(r["Fn_N"])
                lab = f"{ts:.2f} s  |  {fn:.2f} N".replace("-", "−")
                alltxt.append(label(x + width / 2, y + 3.21, lab, 5.62, False, "center", muted))
                ax = axes(x, y + 5.04, width, h)
                for sp in ax.spines.values():
                    sp.set_edgecolor(line)
                    sp.set_linewidth(0.42)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_xlim(11, 309)
                ax.set_ylim(253.4, 24.0)
                ax.set_aspect("equal", adjustable="box")
                ax.contour(
                    mask.astype(float),
                    levels=[0.5],
                    colors=[teal],
                    linewidths=0.46,
                    linestyles=[(0, (2.45, 1.75))],
                    zorder=1,
                )
                mag = np.hypot(u, v)
                # Arrow tails are fixed in the reference frame. Omit no accepted vectors.
                ax.quiver(
                    X,
                    Y,
                    u,
                    v,
                    mag,
                    angles="xy",
                    scale_units="xy",
                    scale=1 / gain,
                    pivot="tail",
                    width=0.00393,
                    headwidth=3.1,
                    headlength=3.7,
                    headaxislength=3.35,
                    minlength=0,
                    minshaft=1,
                    cmap=C,
                    norm=norm,
                    edgecolors="none",
                    zorder=2,
                )
                clipped += int(
                    np.count_nonzero(
                        (X + gain * u < 11)
                        | (X + gain * u > 309)
                        | (Y + gain * v < 24.0)
                        | (Y + gain * v > 253.4)
                    )
                )
    ca = axes(169, 19.69, 2.55, 69.48)
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=C), cax=ca, ticks=np.arange(0, top + 0.01, 1)
    )
    cb.set_ticklabels(["0", "1", "2", "3", "4", "5", "≥6"])
    cb.solids.set_rasterized(False)
    cb.outline.set_edgecolor("#605841")
    cb.outline.set_linewidth(0.36)
    ca.tick_params(labelsize=5.8, length=1.7, pad=1.6, color=navy, labelcolor=navy, width=0.42)
    label(180, 54.48, "Displacement (px)", 6.65, False, "center", rotation=90)
    rule(2.2, 92.3, 180.8, 92.3)
    label(
        x0,
        95.98,
        (
            "All fields share one unloaded reference. Loading overlaps the start of torsion."
            if single
            else "Each trial uses its own unloaded reference. Time starts when both streams are available."
        ),
        6.05,
        False,
        "left",
        muted,
    )
    label(180.3, 95.98, "Time (s)  |  Normal force (N)", 6.05, False, "right", muted)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert all(a.get_window_extent(renderer).width <= width * fig.dpi / 25.4 for a in alltxt)
    for t in fig.findobj(mpl.text.Text):
        if t.get_text() and t.get_visible():
            box = t.get_window_extent(renderer)
            if box.width > 0 and box.height > 0:
                assert (
                    box.x0 >= -1
                    and box.y0 >= -1
                    and box.x1 <= fig.bbox.width + 1
                    and box.y1 <= fig.bbox.height + 1
                ), (box, t.get_text())
    dest = D / "figures"
    dest.mkdir(exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(dest / f"{stem}.{ext}", dpi=600, facecolor="white")
    plt.close(fig)
    print(f"{stem}: {n} accepted arrows, {clipped} tips outside the axes")
    return dict(
        figure=stem, arrows=n, tips_outside_plot=clipped, arrow_gain=gain, colour_limit_px=top
    )
