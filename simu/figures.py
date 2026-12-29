import argparse
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from simu.common import DEFAULT_REPS, EXAMPLES, FIXED_RATIOS, MULTS, REFERENCE, RESULTS, SETTINGS

plt.switch_backend("Agg")

if shutil.which("kpsewhich"):
    font = subprocess.run(["kpsewhich", "texgyrepagella-regular.otf"], capture_output=True, text=True)
    if font.returncode == 0 and Path(font.stdout.strip()).is_file():
        font_manager.fontManager.addfont(font.stdout.strip())
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Pagella", "Palatino", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.7,
    "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
COL = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#6250d6"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
DASH = (0, (4, 2.5))
ADAPTIVE = "#eb6834"
RAMP = ["#86b6ef", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#184f95", "#0d366b"]
ROWS = {"matched": "Matched pairs", "gaussian": "Gaussian means", "pch": "Partial conjunction"}
SYMBOL = {"gaussian": r"\sqrt{I}\,\theta_\ell", "pch": r"\sqrt{I}\,\mu_{j\ell}"}


def setting_label(ex, s, summary):
    cell = summary[f"{ex}_{s}"]
    if ex == "matched":
        return f"{s}: " + f"$I={cell['units']:,}$".replace(",", "{,}")
    return f"{s}: ${SYMBOL[ex]}=-{cell['depth']:g}$"


def pct(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{100 * x:.0f}%"))
    ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])


def split_curves(S):
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.9))
    titles = ["(a) Outcome-wide analysis$\\,$\n      of observational study", "(b) Composite Gaussian means$\\,$\n",
              "(c) Partial conjunction, $J=2$\n"]
    for ax, ex, title in zip(axes, EXAMPLES, titles):
        ymax = 0.5 if max(max(S[f"{ex}_{s}"]["P_mean"]) for s in SETTINGS) < 0.46 else 1.0
        for s in SETTINGS:
            d = S[f"{ex}_{s}"]
            rho, power, c = np.array(d["rho"]), np.array(d["P_mean"]), COL[s]
            xs = np.linspace(0.10, 0.80, 701)
            kernel = np.exp(-0.5 * ((xs[:, None] - rho[None, :]) / 0.012) ** 2)
            dens = (kernel * d["stop_counts"]).sum(axis=1)
            dens /= dens.max()
            y0, half, keep = np.interp(xs, rho, power), 0.045 * ymax * dens, dens > 0.02
            ax.fill_between(xs[keep], (y0 - half)[keep], (y0 + half)[keep], color=c, alpha=0.20, lw=0, zorder=1)
            ax.plot(rho, power, color=c, lw=1.4, zorder=3)
            for method in ("bonferroni", "holm"):
                full = d["power_vs_c"]["1.00"][method]["power"]
                ax.axhline(full, color=c, lw=1.0, ls=DASH, alpha=0.9, zorder=2)
            k, med = int(np.argmax(power)), d["stop_median"]
            ax.plot(med, np.interp(med, rho, power), marker="D", ms=5.5, mfc="white", mec=c, mew=1.2, zorder=5)
            ax.plot(rho[k], power[k], marker="*", ms=7.5, color=c, mec="white", mew=0.5, zorder=6)
            ax.annotate(s, (rho[k], power[k]), textcoords="offset points", xytext=(0, 6), ha="center", va="bottom",
                        fontsize=7.5, color=INK2, zorder=7)
        ax.set_xlim(0.08, 0.82)
        ax.set_ylim(0, 0.5 if ymax == 0.5 else 1.08)
        ax.set_yticks(np.linspace(0, ymax, 6 if ymax == 0.5 else 5))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f" if ymax == 0.5 else "%.2f"))
        pct(ax)
        for lab in ax.get_xticklabels()[1::2]:
            lab.set_visible(False)
        ax.set_xlabel("Pilot fraction $r_k$")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)
        ax.legend(handles=[Line2D([], [], color=COL[s], lw=1.4, label=setting_label(ex, s, S)) for s in SETTINGS],
                  loc="upper right", frameon=False, borderaxespad=0.1, handlelength=1.4, labelspacing=0.25)
    axes[0].set_ylabel("Power")
    hm = [Line2D([], [], color=INK2, lw=1.4, label=r"Fixed split at $r_k$"),
          Line2D([], [], color=INK2, lw=1.0, ls=DASH, label="Bonferroni and Holm"),
          Line2D([], [], color=INK2, marker="*", ms=7.5, lw=0, label=r"Best fixed $r_{k^*}$"),
          Line2D([], [], color=INK2, marker="D", ms=5, mfc="white", mew=1.1, lw=0, label=r"Median of $r_{\hat\tau}$"),
          Patch(facecolor=MUTED, alpha=0.35, label=r"Density of $r_{\hat\tau}$")]
    fig.legend(handles=hm, loc="lower center", ncol=len(hm), frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.0)
    return fig


def power_grid(S):
    fig, axes = plt.subplots(3, 4, figsize=(6.7, 4.75), sharex=True, sharey=True)
    for i, ex in enumerate(EXAMPLES):
        for j, s in enumerate(SETTINGS):
            ax, P = axes[i, j], S[f"{ex}_{s}"]["power_vs_c"]
            cs = sorted(float(c) for c in P)

            def get(method):
                return [P[f"{c:.2f}"][method]["power"] for c in cs]

            for r, col in zip(FIXED_RATIOS, RAMP):
                ax.plot(cs, get(f"fixed_{r:.2f}"), color=col, lw=0.8, label=f"F({r:.1f})".replace("0.", "."))
            ax.plot(cs, get("bonferroni"), color=INK, lw=1.0, ls=(0, (5, 2.5)), label="Bonferroni")
            ax.plot(cs, get("holm"), color=MUTED, lw=1.2, ls=(0, (1, 1.6)), label="Holm")
            ax.plot(cs, get("adaptive"), color=ADAPTIVE, lw=1.8, label="AdaPlan")
            ax.grid(axis="y", color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            ax.set_ylim(-0.02, 1.02)
            ax.set_yticks(np.linspace(0, 1, 5))
            ax.set_xlim(0.45, 2.05)
            ax.set_xticks([0.5, 1.0, 1.5, 2.0])
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
            ax.set_title(setting_label(ex, s, S), fontsize=7.5, loc="left", color=INK)
            if j == 0:
                ax.set_ylabel(f"{ROWS[ex]}\npower", fontsize=8)
            if i == 2:
                ax.set_xlabel("Signal multiplier", fontsize=8)
    h, l = axes[0, 0].get_legend_handles_labels()
    order = [9, 7, 8] + list(range(7))
    fig.legend([h[k] for k in order], [l[k] for k in order], loc="lower center", ncol=10, frameon=False, fontsize=7.2,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=0.6, w_pad=0.4)
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", action="store_true", help="draw the figures from the saved estimates")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    folder = args.output_dir
    data = REFERENCE if args.reference else folder / "summary.json"
    if not data.exists():
        parser.error("run python -m simu.summarize first or use --reference")
    summary = json.loads(data.read_text())
    expected = {f"{c:.2f}": DEFAULT_REPS for c in MULTS}
    names = [f"{ex}_{s}" for ex in EXAMPLES for s in SETTINGS]
    if any(name not in summary or set(summary[name]["reps"]) != set(expected) for name in names):
        parser.error("the plots require all examples, settings and multipliers, or use --reference")
    if any(summary[name]["reps"] != expected for name in names):
        print("Replication counts differ from the reference. See summary.json for counts at each point.")
    folder.mkdir(parents=True, exist_ok=True)
    source = "Saved estimates" if args.reference else "Simulation run"
    for draw, filename in [(split_curves, "split_curves_power.pdf"), (power_grid, "power_grid.pdf")]:
        fig = draw(summary)
        fig.savefig(folder / filename, bbox_inches="tight", metadata={"CreationDate": None, "Subject": source})
        plt.close(fig)
        print(f"Wrote {folder / filename} from {data}")


if __name__ == "__main__":
    main()
