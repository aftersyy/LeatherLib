"""Plot aligned signals, raw frames and eigenvalue maps on one shared scale."""

import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from leatherlib.io import table


def create(out):
    with np.load(out / "figure_data.npz") as z, mpl.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 6.3,
            "axes.linewidth": 0.4,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": "#172c3a",
            "svg.hashsalt": "ll9",
        }
    ):
        nodes = table(out / "key_nodes.csv")
        phases = table(out / "phases.csv")
        mt, ft = z["motion_time_s"], z["force_time_s"]
        end = max(mt.max(), ft.max(), np.nanmax(z["video_time_s"][z["image_joint_valid"]]))
        delta = z["pose"] - z["pose"][0]
        fig = plt.figure(figsize=(7.35, 4.7))
        fig.text(0.053, 0.969, "a   Motion trajectories and normal force", size=8.2, weight="bold")
        fig.text(
            0.053,
            0.506,
            "b   Visuotactile frames and displacement-gradient eigenvalues",
            size=8.2,
            weight="bold",
        )
        band = fig.add_axes([0.078, 0.925, 0.832, 0.026], xlim=(0, end))
        band.set_axis_off()
        axes = [
            fig.add_axes([0.078, 0.842 - 0.078 * j, 0.832, 0.066], xlim=(0, end)) for j in range(4)
        ]
        edges = [float(p["start_s"]) for p in phases] + [end]
        for p, start, stop, color in zip(
            phases,
            edges,
            edges[1:],
            ["#edf2f4", "#e0d8f2", "#f0edf6", "#e0d8f2", "#e7eced", "#d2e8ee", "#e7eced"],
        ):
            band.axvspan(start, stop, color=color, lw=0)
            band.text((start + stop) / 2, 0.5, p["stage"], ha="center", va="center", size=5.0)
            for ax in axes:
                ax.axvspan(start, stop, color=color, lw=0, alpha=0.47)
        for j, (ax, title, signal, color) in enumerate(
            zip(
                axes,
                ["ΔY (mm)", "ΔZ (mm)", "ΔYaw (°)", "Fn (N)"],
                [delta[:, 1], delta[:, 2], delta[:, 3], z["Fn"]],
                ["#245dad", "#137887", "#6847a5", "#116965"],
            )
        ):
            ax.plot(ft if j == 3 else mt, signal, color=color, lw=0.5 if j != 3 else 0.28)
            ax.set_ylabel(title, color=color)
            ax.yaxis.set_label_coords(-0.065, 0.5)
            ax.spines[["right", "top", "bottom"]].set_visible(False)
            ax.tick_params(length=1.8, width=0.4, labelsize=5.7, pad=1.6, labelbottom=j == 3)
            for n in nodes:
                ax.axvline(float(n["time_s"]), color="#526478", ls=":", lw=0.42)
            if j in (0, 2):
                right = ax.twinx()
                right.spines[["left", "top", "bottom"]].set_visible(False)
                right.plot(mt, delta[:, 0 if j == 0 else 4], ls="--", lw=0.48, color="#4e5668")
                right.set_ylabel("ΔX (mm)" if j == 0 else "ΔPitch (°)", color="#4e5668")
                right.yaxis.set_label_coords(1.067, 0.5)
                right.tick_params(length=1.8, width=0.4, labelsize=5.7, pad=1.6)
                ax.text(
                    0.012, 0.76, "Solid · left     Dashed · right", transform=ax.transAxes, size=5.4
                )
        axes[-1].axhline(1, color="#536175", ls="--", lw=0.48)
        axes[-1].set_xlabel("Aligned time (s)", labelpad=1)
        for j, n in enumerate(nodes):
            axes[-1].annotate(
                str(j + 1),
                (float(n["time_s"]), 2.5),
                xytext=(-6 if j == 0 else 2, 0),
                textcoords="offset points",
                size=5.8,
                weight="bold",
            )
        limit = float(z["lambda_limit"])
        for j, n in enumerate(nodes):
            x = 0.078 + j * 0.105
            mid = x + 0.048
            fig.text(
                mid,
                0.464,
                str(j + 1),
                ha="center",
                size=6.6,
                weight="bold",
                bbox=dict(boxstyle="circle", fc="white", ec="#64798c", lw=0.5),
            )
            fig.text(mid, 0.432, n["name"], ha="center", size=6.0)
            fig.text(mid, 0.407, f"{float(n['time_s']):.2f} s", ha="center", size=5.65)
            raw = plt.imread(out / "raw" / f"{int(n['video_index']):04d}.png")
            ax = fig.add_axes([x, 0.309, 0.096, 0.089])
            ax.imshow(raw, interpolation="lanczos")
            ax.set_axis_off()
            normal = float(n["Fn_N"])
            fig.text(
                mid,
                0.294,
                f"{0 if abs(normal)<.005 else normal:.2f} / {float(n['Ft_vector_mean_N']):.2f}",
                ha="center",
                size=5.7,
            )
            for y, key in zip([0.154, 0.026], ["lambda_max", "lambda_min"]):
                ax = fig.add_axes([x, y, 0.096, 0.115])
                plot = ax.imshow(
                    z[key][j],
                    interpolation="nearest",
                    cmap="RdBu_r",
                    vmin=-limit,
                    vmax=limit,
                    aspect=160 * 40 / (224 * 30),
                )
                ax.set_axis_off()
        for y, label in zip(
            [0.353, 0.298, 0.211, 0.083],
            ["Raw", "Fn / Ft (N)", r"$\lambda_{\max}$", r"$\lambda_{\min}$"],
        ):
            fig.text(0.04, y, label, ha="center", va="center", size=6.25)
        cb = fig.colorbar(
            plot, cax=fig.add_axes([0.926, 0.03, 0.012, 0.236]), ticks=[-0.06, -0.03, 0, 0.03, 0.06]
        )
        cb.ax.tick_params(labelsize=5.7, length=2, pad=2, width=0.45)
        dest = out / "figures"
        dest.mkdir(exist_ok=True)
        for ext in ("png", "pdf", "svg"):
            fig.savefig(dest / f"Fig9_L2.{ext}", dpi=600, facecolor="white")
        plt.close(fig)
