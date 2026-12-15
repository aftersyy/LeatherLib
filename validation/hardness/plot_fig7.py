"""Reproduce the reported 97-specimen figure and post-hoc Split 19 example.
Contract: 180 x 70 mm; editable SVG/PDF and PNG; source tables accompany every panel.
Panel a: association, not physical causality. Panel b: overlapping 50-split distributions.
Panel c: best observed Sz example selected after evaluation, not a typical/external test.
"""

import argparse
import json
import math
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = None
COL = ["#52A675", "#4A77A8", "#D9823B"]
FAMS = ["KNN", "SVM", "RF", "GB", "MLP"]
FEATURES = ["time", "displacement", "both"]
LABELS = ["Low\n(<80)", "Medium\n(80–85)", "High\n(>85)"]
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.size": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "savefig.facecolor": "white",
    }
)

QA = []


def save(fig, name, w, h):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fw, fh = fig.canvas.get_width_height()
    bad = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text():
            continue
        z = t.get_window_extent(r)
        # Ignore only invisible default axes title positions, never visible labels.
        if z.width == 0 or z.height == 0:
            continue
        if z.x0 < -0.5 or z.y0 < -0.5 or z.x1 > fw + 0.5 or z.y1 > fh + 0.5:
            bad.append(dict(text=t.get_text(), bounds=list(z.bounds)))
    assert not bad, (name, bad)
    for ext in ["svg", "pdf", "png"]:
        fig.savefig(ROOT / f"{name}.{ext}", dpi=600, bbox_inches=None, facecolor="white")
    plt.close(fig)
    path = ROOT / f"{name}.svg"
    s = path.read_text(encoding="utf8")
    s = re.sub(r'(<svg\b[^>]*\bwidth=")[^"]+', rf"\g<1>{w}mm", s, count=1, flags=re.S)
    s = re.sub(r'(<svg\b[^>]*\bheight=")[^"]+', rf"\g<1>{h}mm", s, count=1, flags=re.S)
    path.write_text(s, encoding="utf8")
    QA.append(dict(name=name, size_mm=[w, h], all_visible_text_inside=True))


def band(d, seed=20261210):
    xx = np.linspace(70, 96, 180)
    x = d.shore_a.to_numpy()
    y = d.q_displacement_slope.to_numpy()
    fit = np.polyfit(x, y, 1)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(d), size=(2000, len(d)))
    a = x[ix]
    b = y[ix]
    am = a.mean(1)
    bm = b.mean(1)
    sl = ((a - am[:, None]) * (b - bm[:, None])).sum(1) / ((a - am[:, None]) ** 2).sum(1)
    bi = bm - sl * am
    ci = np.quantile(bi[:, None] + sl[:, None] * xx, [0.025, 0.975], axis=0)
    return xx, np.polyval(fit, xx), ci


def scatter_on(fig, d, main_rect, top_rect, compact=False, show_p=True):
    ax = fig.add_axes(main_rect)
    upper = fig.add_axes(top_rect, sharex=ax)
    ax.set_gid("scatter_main")
    upper.set_gid("scatter_upper")
    lo = (d.q_displacement_slope >= 0.04) & (d.q_displacement_slope <= 1.1)
    hi = (d.q_displacement_slope >= 2.05) & (d.q_displacement_slope <= 2.25)
    assert (lo | hi).all() and hi.sum() == 1
    xx, fit, ci = band(d)
    r = spearmanr(d.shore_a, d.q_displacement_slope)
    for a, mask, lim in [(ax, lo, (0.04, 1.1)), (upper, hi, (2.05, 2.25))]:
        if show_p:
            a.fill_between(xx, ci[0], ci[1], color="#d5d9de", alpha=0.65, linewidth=0, zorder=1)
        a.plot(xx, fit, color="#3f4650", linewidth=0.8, zorder=2)
        for h in [80, 85]:
            a.axvline(h, color="#8b929b", linewidth=0.65, linestyle=(0, (3, 2)), zorder=0)
        for k, m in enumerate(["o", "^", "s"]):
            z = d[mask & (d.hardness_class_code == k)]
            a.scatter(
                z.shore_a,
                z.q_displacement_slope,
                s=9 if compact else 15,
                color=COL[k],
                marker=m,
                edgecolors="white",
                linewidths=0.22,
                alpha=0.88,
                zorder=3,
                label=["Low", "Medium", "High"][k],
            )
        a.set(xlim=(70, 96), ylim=lim)
    ax.set(
        xticks=[70, 75, 80, 85, 90, 95],
        yticks=[0.2, 0.4, 0.6, 0.8, 1.0],
        xlabel="Measured Shore A",
        ylabel=r"$S_z$ (a.u. mm$^{-1}$)",
    )
    if compact:
        ax.yaxis.set_label_coords(-0.13, 0.65)
    upper.set_yticks([2.1, 2.2])
    upper.tick_params(axis="x", bottom=False, labelbottom=False)
    upper.spines["bottom"].set_visible(False)
    for a, yy in [(ax, 1), (upper, 0)]:
        a.plot(
            [-0.014, 0.014],
            [yy - 0.018, yy + 0.018],
            transform=a.transAxes,
            color="#4a515b",
            linewidth=0.7,
            clip_on=False,
        )
    e = int(math.floor(math.log10(r.pvalue)))
    mant = r.pvalue / 10**e
    text = f"Spearman ρ = {r.statistic:.3f}"
    if show_p:
        text += "\n" + rf"$p = {mant:.2f}\times10^{{{e}}}$"
    text += f"\nn = {len(d)}"
    upper.text(
        0.03,
        0.97,
        text,
        transform=upper.transAxes,
        ha="left",
        va="top",
        fontsize=5.8 if compact else 7,
        linespacing=1.05,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
    )
    return (
        ax,
        upper,
        dict(
            n=len(d),
            rho=float(r.statistic),
            p=float(r.pvalue),
            main_count=int(lo.sum()),
            upper_count=int(hi.sum()),
        ),
    )


def contrast(rgba):
    rgb = np.asarray(rgba[:3])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lum = float(linear @ [0.2126, 0.7152, 0.0722])
    black = (lum + 0.05) / 0.05
    white = 1.05 / (lum + 0.05)
    return "black" if black >= white else "white"


def cm_on(fig, rect, barrect, cm):
    ax = fig.add_axes(rect)
    cax = fig.add_axes(barrect)
    cm = np.asarray(cm)
    n = cm / cm.sum(1)[:, None]
    cmap = plt.get_cmap("Blues")
    for i in range(3):
        for j in range(3):
            rgba = cmap(n[i, j])
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=rgba, edgecolor="none"))
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({n[i, j] * 100:.1f}%)",
                ha="center",
                va="center",
                fontsize=6.5,
                color=contrast(rgba),
            )
    ax.set(
        xlim=(-0.5, 2.5),
        ylim=(2.5, -0.5),
        xticks=range(3),
        yticks=range(3),
        xticklabels=LABELS,
        yticklabels=LABELS,
        xlabel="Predicted tier",
        ylabel="True tier",
    )
    ax.set_aspect("equal")
    ax.tick_params(length=0, pad=3)
    for texts in [ax.get_xticklabels(), ax.get_yticklabels()]:
        for t, col in zip(texts, COL):
            t.set_color(col)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for k in range(100):
        cax.add_patch(Rectangle((0, k), 1, 1, facecolor=cmap((k + 0.5) / 100), edgecolor="none"))
    cax.set(xlim=(0, 1), ylim=(0, 100), xticks=[], yticks=[0, 50, 100])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.set_ylabel("Recall (%)", fontsize=6, labelpad=3)
    cax.tick_params(axis="y", labelsize=6, length=2, pad=1)
    for spine in cax.spines.values():
        spine.set_visible(False)


def bars_on(ax, rows, features=["time", "displacement"], fontsize=5.8):
    x = np.arange(5)
    offsets = np.linspace(-0.23, 0.23, len(features))
    width = 0.38 if len(features) == 2 else 0.24
    styles = {
        "time": ("#B6BCC5", "#626c79", r"$S_t$"),
        "displacement": (COL[1], "#244b73", r"$S_z$"),
        "both": ("#a585b5", "#6e497f", r"$S_t+S_z$"),
    }
    for f, off in zip(features, offsets):
        color, dot, label = styles[f]
        z = rows[rows.feature == f]
        means = [z[z.family == m].accuracy.mean() * 100 for m in FAMS]
        sd = [z[z.family == m].accuracy.std(ddof=1) * 100 for m in FAMS]
        ax.bar(x + off, means, width=width, color=color, alpha=0.32, label=label, zorder=2)
        for i, m in enumerate(FAMS):
            q = z[z.family == m]
            for _, block in q.groupby("correct"):
                block = block.sort_values("repeat")
                nn = len(block)
                step = min(0.075, (width - 0.04) / max(nn - 1, 1))
                dx = (np.arange(nn) - (nn - 1) / 2) * step
                ax.scatter(
                    i + off + dx,
                    block.accuracy * 100,
                    s=1.5895,
                    color=dot,
                    alpha=0.45,
                    edgecolors="none",
                    zorder=4,
                )
        ax.errorbar(
            x + off,
            means,
            yerr=sd,
            fmt="none",
            ecolor="#4b535c",
            elinewidth=0.55,
            capsize=1.3,
            capthick=0.55,
            zorder=5,
        )
    ax.axhline(100 / 3, color="#747b84", linestyle=(0, (3, 2)), linewidth=0.65, zorder=3)
    ax.set(
        xlim=(-0.65, 4.65),
        ylim=(0, 105),
        xticks=x,
        xticklabels=FAMS,
        yticks=[0, 20, 40, 60, 80, 100],
        xlabel="Classifier",
        ylabel="Test accuracy (%)",
    )
    ax.grid(axis="y", color="#e9edf0", linewidth=0.45, zorder=0)


def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--results-dir", type=Path, default=HERE / "reference")
    args = ap.parse_args()
    ROOT = args.output_dir.resolve()
    if ROOT.is_relative_to(HERE.parents[1]):
        raise ValueError("Output must be outside the release")
    ROOT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(
        HERE / "reference/inputs.csv", dtype={"specimen_id": str}, float_precision="round_trip"
    )
    m = pd.read_csv(args.results_dir / "models.csv")
    p = pd.read_csv(args.results_dir / "predictions.csv", dtype={"specimen_id": str})
    assert len(d) == 97 and d.specimen_id.nunique() == 97
    m = m[(m.strategy == "random_all") & (m.train_per_class == 20)]
    assert len(m) == 750 and m.split_id.nunique() == 50
    candidates = m[m.feature == "displacement"].copy()
    order = {k: i for i, k in enumerate(FAMS)}
    candidates["family_order"] = candidates.family.map(order)
    chosen = candidates.sort_values(
        ["accuracy", "repeat", "family_order"], ascending=[False, True, True], kind="stable"
    ).iloc[0]
    assert (
        chosen.split_id == "random_all_train20_18"
        and chosen.family == "SVM"
        and chosen.correct == 13
    )
    case = p[
        (p.split_id == chosen.split_id)
        & (p.family == chosen.family)
        & (p.feature == "displacement")
    ]
    cm = np.zeros((3, 3), int)
    for _, r in case.iterrows():
        cm[int(r.truth), int(r.prediction)] += 1
    assert cm.tolist() == [[5, 0, 0], [1, 4, 0], [0, 1, 4]]
    fig = plt.figure(figsize=(180 / 25.4, 70 / 25.4), facecolor="white")
    ax, upper, stats = scatter_on(
        fig,
        d,
        [12 / 180, 15 / 70, 42 / 180, 30.8 / 70],
        [12 / 180, 47.8 / 70, 42 / 180, 7.2 / 70],
        compact=True,
    )
    upper.legend(
        loc="upper left",
        bbox_to_anchor=(11 / 180, 62.5 / 70),
        bbox_transform=fig.transFigure,
        ncol=3,
        frameon=False,
        handletextpad=0.25,
        columnspacing=0.6,
        borderaxespad=0,
    )
    b = fig.add_axes([70 / 180, 15 / 70, 40 / 180, 40 / 70])
    bars_on(b, m)
    b.legend(
        loc="upper left",
        bbox_to_anchor=(70 / 180, 62.5 / 70),
        bbox_transform=fig.transFigure,
        ncol=2,
        frameon=False,
        columnspacing=1,
        handlelength=1.3,
        handletextpad=0.4,
        borderaxespad=0,
    )
    b.text(
        0.97, 0.12, "Chance (33.3%)", transform=b.transAxes, fontsize=5.5, ha="right", va="bottom"
    )
    fig.text(110 / 180, 62.5 / 70, "50 splits/bar", ha="right", va="top", fontsize=5.5)
    cm_on(
        fig, [126 / 180, 15 / 70, 40 / 180, 40 / 70], [167.2 / 180, 15 / 70, 1.8 / 180, 40 / 70], cm
    )
    fig.text(
        146 / 180,
        62.5 / 70,
        "SVM + "
        + r"$S_z$"
        + ": split 19\nAcc = 86.7%; BA = 86.7%\nmacro-F1 = "
        + f"{chosen.macro_f1:.3f} (13/15)",
        ha="center",
        va="top",
        fontsize=6,
    )
    for x, label in zip([2, 60.5, 116.5], ["a", "b", "c"]):
        fig.text(
            x / 180,
            66.3 / 70,
            label,
            fontweight="bold",
            fontsize=8,
            va="baseline",
            gid=f"label_{label}",
        )
    save(fig, "Fig7", 180, 70)
    d.to_csv(ROOT / "Fig7a_source.csv", index=False)
    m[m.feature.isin(["time", "displacement"])].to_csv(ROOT / "Fig7b_source.csv", index=False)
    case.to_csv(ROOT / "Fig7c_predictions.csv", index=False)
    xx, yy, ci = band(d)
    pd.DataFrame(dict(shore_a=xx, OLS=yy, lower95=ci[0], upper95=ci[1])).to_csv(
        ROOT / "Fig7a_bootstrap_band.csv", index=False
    )
    selected = dict(
        split_id=str(chosen.split_id),
        display_split=19,
        classifier="SVM",
        feature="displacement",
        accuracy=float(chosen.accuracy),
        macro_f1=float(chosen.macro_f1),
        confusion=cm.tolist(),
        rule="Maximum observed test accuracy among Sz models; ties resolved by earliest repeat then KNN/SVM/RF/GB/MLP order. Selected after evaluating the 50 splits; not an independent external validation.",
    )
    (ROOT / "figure_validation.json").write_text(
        json.dumps(dict(layout=QA, scatter=stats, selected_case=selected), indent=2),
        encoding="utf8",
    )
    (ROOT / "caption.txt").write_text(
        "Fig. 7 | Loading-response slopes and hardness classification. a, All 97 qualified specimens, with a broken y-axis retaining the high-Sz observation; Spearman correlation and a full-data OLS line with pointwise 95% paired-bootstrap interval (2000 resamples). b, Mean and sample SD with all 50 split accuracies for each classifier and single-slope feature. Each split contains 60 training and 15 held-out specimens, with 20 and 5 per hardness tier, respectively; splits overlap. c, SVM with Sz for displayed Split 19, selected after comparison of observed test results (13/15). This illustrative maximum is not average performance or external validation. Hardness tiers are H<80, 80<=H<=85, H>85 Shore A.",
        encoding="utf8",
    )
    print(selected)


if __name__ == "__main__":
    main()
