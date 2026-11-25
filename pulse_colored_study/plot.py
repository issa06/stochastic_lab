"""Make the thesis figures from summary.csv without rerunning the simulations."""

import argparse
import csv
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

from run import ROOT, DUTIES, NOISES, D_EXTENSION


COLORS = {"ou": "#007890", "telegraph": "#a74918"}
LABELS = {"ou": "OU", "telegraph": "Telegraph"}
THRESHOLD = 2 / (3*np.sqrt(3))
LOWER = 2 * (THRESHOLD - .06)**2
UPPER = 2 * THRESHOLD**2


def subset(rows, **conditions):
    return [row for row in rows if all(row[k] == v for k, v in conditions.items())]


def series(ax, rows, x, y, *, color, label=None, style="-", band=True):
    records = sorted(rows, key=lambda row: row[x])
    xx, yy, low, high = (np.array([row[k] for row in records]) for k in (x, y, f"{y}_lo", f"{y}_hi"))
    ax.plot(xx, yy, style, color=color, marker="o", markersize=3, label=label, linewidth=1.55)
    if band:
        ax.fill_between(xx, low, high, color=color, alpha=.14, linewidth=0)


def finish(fig, folder, stem, title):
    fig.suptitle(title, x=.08, ha="left", weight="bold", fontsize=14)
    fig.savefig(folder / f"{stem}.png", dpi=190, facecolor="white")
    svg = StringIO()
    fig.savefig(svg, format="svg", facecolor="white", metadata={"Date": None})
    (folder / f"{stem}.svg").write_text("\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n",
                                        encoding="utf-8")
    plt.close(fig)


def tau_rows(rows, noise, tau):
    group = "baseline" if tau == 2 else "tau"
    return [r for r in subset(rows, group=group, noise=noise, tau=tau, duty=.4)
            if any(abs(r["D"]-D*tau/2) < 1e-9 for D in D_EXTENSION)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    fig_folder = args.out / "figures"
    fig_folder.mkdir(exist_ok=True)
    with (args.out / "summary.csv").open(newline="", encoding="utf-8") as file:
        rows = [{k: v if k in ("group", "noise", "master_seed") else float(v) for k, v in row.items()}
                for row in csv.DictReader(file)]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .24, "axes.axisbelow": True,
                         "legend.frameon": False, "svg.hashsalt": "pulse-colored-study"})
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.3), sharex=True, sharey=True, layout="constrained")
    for duty, ax in zip(DUTIES, axes.flat):
        ax.axvspan(LOWER, UPPER, color="#b2a78b", alpha=.20, linewidth=0)
        ax.axhline(0, color="#666666", lw=.7)
        for noise in NOISES:
            series(ax, subset(rows, group="baseline", noise=noise, duty=duty), "D", "q_snr_bin",
                   color=COLORS[noise], label=LABELS[noise])
        ax.set(title=f"w/T = {duty/2:g}", xscale="log", ylim=(-.18, 180), xlim=(.055, 1.27))
        ax.set_yscale("symlog", linthresh=1)
        ax.set_yticks([0, 1, 3, 10, 30, 100], labels=["0", "1", "3", "10", "30", "100"])
        ax.set_xticks([.06, .10, .20, .40, .80, 1.2], labels=[".06", ".10", ".20", ".40", ".80", "1.2"])
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0, 2].legend(loc="upper right")
    fig.supxlabel("Noise intensity D")
    fig.supylabel("Well-state SNR per bin (log scale above 1)")
    finish(fig, fig_folder, "01_width_noise_sweep", "Well-state SNR across pulse widths")

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.3), sharex=True, layout="constrained")
    for ax, field, ylabel in zip(axes.flat,
                                 ("hit_plus_rate", "hit_minus_rate", "rest_per_100", "phase_lock"),
                                 ("Positive-pulse success", "Negative-pulse success",
                                  "Rest transitions / 100 time units", "Direction-folded phase locking")):
        ax.axvspan(LOWER, UPPER, color="#b2a78b", alpha=.20, linewidth=0)
        for noise in NOISES:
            series(ax, subset(rows, group="baseline", noise=noise, duty=.4), "D", field,
                   color=COLORS[noise], label=LABELS[noise])
            if field == "rest_per_100":
                series(ax, subset(rows, group="noise_only", noise=noise), "D", field, color=COLORS[noise],
                       label=f"{LABELS[noise]}, no pulse", style="--", band=False)
        ax.set(xscale="log", ylabel=ylabel)
        ax.set_xticks([.06, .10, .20, .40, .80, 1.2], labels=[".06", ".10", ".20", ".40", ".80", "1.2"])
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[1, 0].legend(loc="upper left", fontsize=8)
    fig.supxlabel("Noise intensity D")
    finish(fig, fig_folder, "02_switching", "Transitions at w/T = 0.20, T = 50, A = 0.06, τ = 2")

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    tau_colors = ("#8896a0", "#6294c6", "#005d85", "#93617a", "#cd713d")
    period_colors = ("#24806b", "#005d85", "#ae601d")
    for column, noise in enumerate(NOISES):
        for tau, color in zip((.5, 1, 2, 4, 8), tau_colors):
            series(axes[0, column], tau_rows(rows, noise, tau), "variance", "q_snr_bin", color=color,
                   label=f"τ = {tau:g}", band=False)
        for T, color in zip((25, 50, 100), period_colors):
            group = "baseline" if T == 50 else "period"
            series(axes[1, column], subset(rows, group=group, noise=noise, T=T, w=10.),
                   "D", "q_snr_bin", color=color, label=f"T = {T}", band=False)
        axes[0, column].set(title=LABELS[noise], xlabel="Noise variance D/τ", xscale="log", xlim=(.046, .65))
        axes[1, column].set(xlabel="Noise intensity D", xscale="log", xlim=(.055, 1.29))
        axes[0, column].set_xticks([.05, .10, .20, .40, .60], labels=[".05", ".10", ".20", ".40", ".60"])
        axes[1, column].set_xticks([.06, .10, .20, .40, .80, 1.2], labels=[".06", ".10", ".20", ".40", ".80", "1.2"])
        axes[0, column].xaxis.set_minor_formatter(NullFormatter())
        axes[1, column].xaxis.set_minor_formatter(NullFormatter())
    axes[0, 1].legend(loc="upper right", fontsize=8)
    axes[1, 1].legend(loc="upper right", fontsize=8)
    fig.supylabel("Well-state SNR per Fourier bin (linear)")
    finish(fig, fig_folder, "03_time_scales", "Correlation time and period at fixed pulse width w = 10")

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.5), layout="constrained", sharex=True, sharey="row")
    for column, D in enumerate((.24, .40)):
        for row_number, metric in enumerate(("q_snr_bin", "hit_plus_rate")):
            ax = axes[row_number, column]
            for noise in NOISES:
                for group, style, label in (("baseline", "-", "Fixed A"), ("fixed_A1", "--", "Fixed A₁")):
                    series(ax, subset(rows, group=group, noise=noise, D=D), "w_over_T", metric,
                           color=COLORS[noise], label=f"{LABELS[noise]}, {label}", style=style)
        axes[0, column].set_title(f"D = {D:.2f}")
    axes[0, 0].set_ylabel("Well-state SNR per bin")
    axes[1, 0].set_ylabel("Positive-pulse success")
    axes[0, 1].legend(loc="upper left", fontsize=8)
    fig.supxlabel("Width of one pulse / period (w/T)")
    finish(fig, fig_folder, "04_input_normalization", "Fixed peak amplitude and fixed fundamental amplitude")


if __name__ == "__main__":
    main()
