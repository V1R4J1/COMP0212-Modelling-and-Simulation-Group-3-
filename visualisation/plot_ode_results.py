"""Plot the ODE results saved by experiments/run_ode_analysis.py.

Run: python3 -m visualisation.plot_ode_results

Use --only to redraw one figure and --preview-dir to save PNG copies as well.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter

from experiments.run_statistical_analysis import measured_configurations
from models import ode_model as ode
from visualisation.plot_improved_results import CLOSURE_COLOR, METRICS, grid, save, set_style


ROOT = Path(__file__).resolve().parents[1]
CONFIGURATIONS = measured_configurations()
BASELINE = CONFIGURATIONS["A1"][0]
PEAK = CONFIGURATIONS["A2"][0]
CLOSURE_MIN = (10, 17.5)

ODE_COLOR = "#176b92"
NASCH_COLOR = "#b14425"
TEXT_COLOR = "#46515c"
LINE_COLOR = "#7b858f"
GUIDE = {"color": "#b2b9bf", "linewidth": 0.9, "linestyle": (0, (3, 3)), "zorder": 1}
DASHED = (0, (5, 2))
WHITE_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}
DENSITY_COLORS = LinearSegmentedColormap.from_list(
    "density", ["#f3f7f9", "#a9c9da", "#4f96b8", "#176b92", "#0b3347"])
THOUSANDS = StrMethodFormatter("{x:,.0f}")


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def select(rows, **conditions):
    return [row for row in rows if all(row[key] == value for key, value in conditions.items())]


def column(rows, name):
    return np.array([float(row[name]) for row in rows])


def add_heading(fig, x, title, subtitle, handles=()):
    # Offsets are in inches so the spacing is the same for every figure height
    height = fig.get_figheight()
    fig.text(x, 1 - 0.18 / height, title, fontsize=16, fontweight="bold", va="top")
    fig.text(x, 1 - 0.55 / height, subtitle, fontsize=10, color=TEXT_COLOR, va="top")
    if handles:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x - 0.01, 1 - 0.78 / height),
                   ncol=3, frameon=False, fontsize=9.2)


def closure_figure(data, output, previews):
    """Work zone speed, flow and density in both models."""
    rows = read(data / "closure_timeseries.csv")
    fig, axes = plt.subplots(3, 2, figsize=(8.0, 7.2), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.13, right=0.97, top=0.78, bottom=0.10, wspace=0.12, hspace=0.27)
    axes[0, 0].set_title(f"Baseline demand ({BASELINE:,.0f} veh/h)", pad=9)
    axes[0, 1].set_title(f"Peak demand ({PEAK:,.0f} veh/h)", pad=9)

    for i, (metric, (label, unit, _)) in enumerate(METRICS.items()):
        for j, code in enumerate(("A1", "A2")):
            axis = axes[i, j]
            points = select(rows, configuration=code, metric=metric)
            time = column(points, "time_min")
            axis.axvspan(*CLOSURE_MIN, color=CLOSURE_COLOR, linewidth=0, zorder=0)
            axis.fill_between(time, column(points, "nasch_lower"), column(points, "nasch_upper"),
                              color=NASCH_COLOR, alpha=0.2, linewidth=0)
            axis.plot(time, column(points, "nasch_mean"), color=NASCH_COLOR, linewidth=1.6)
            axis.plot(time, column(points, "ode"), color=ODE_COLOR, linewidth=1.8, linestyle=DASHED)
            axis.set_xlim(0, 30)
            axis.yaxis.set_major_locator(MaxNLocator(5))
            axis.yaxis.set_major_formatter(THOUSANDS)
            grid(axis)
        axes[i, 0].set_ylabel(f"{label}\n({unit})")
    axes[1, 0].set_ylim(bottom=0)
    axes[2, 0].set_ylim(bottom=0)
    fig.align_ylabels(axes[:, 0])
    fig.supxlabel("Simulation time (min)", y=0.03, fontsize=11)

    handles = [
        Line2D([], [], color=ODE_COLOR, linewidth=1.8, linestyle=DASHED, label="ODE"),
        Line2D([], [], color=NASCH_COLOR, linewidth=1.6, label="Stochastic"),
        Patch(facecolor=CLOSURE_COLOR, label="Lane closure interval"),
    ]
    add_heading(fig, 0.13, "ODE and stochastic models through the lane closure",
                "Work zone, cars only | 30 second intervals | Stochastic mean and 95% CI (n = 30)", handles)
    save(fig, "ode_vs_stochastic_closure", output, previews)


def profile_figure(data, output, previews):
    """Speed along the road in both models while the lane is closed."""
    rows = read(data / "speed_profile.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.975, top=0.69, bottom=0.14, wspace=0.10)
    axes[0].set_title(f"Baseline demand ({BASELINE:,.0f} veh/h)", pad=9)
    axes[1].set_title(f"Peak demand ({PEAK:,.0f} veh/h)", pad=9)
    for axis, code in zip(axes, ("A1", "A2")):
        points = select(rows, configuration=code)
        position = column(points, "section_start_m") + 25  # middle of each section
        axis.axvspan(ode.WORK_START_M, ode.WORK_END_M, color=CLOSURE_COLOR, linewidth=0, zorder=0)
        axis.fill_between(position, column(points, "nasch_lower"), column(points, "nasch_upper"),
                          color=NASCH_COLOR, alpha=0.2, linewidth=0)
        axis.plot(position, column(points, "nasch_mean"), color=NASCH_COLOR, linewidth=1.6,
                  marker="o", markersize=3.5)
        axis.plot(position, column(points, "ode"), color=ODE_COLOR, linewidth=1.8, linestyle=DASHED)
        axis.set_xlim(1000, 1900)
        axis.set_xticks(range(1000, 1801, 200))
        axis.set_ylim(0, 120)
        axis.xaxis.set_major_formatter(THOUSANDS)
        grid(axis)
    axes[0].set_ylabel("Mean speed (km/h)")
    fig.supxlabel("Position along motorway (m)", y=0.02, fontsize=11)

    handles = [
        Line2D([], [], color=ODE_COLOR, linewidth=1.8, linestyle=DASHED, label="ODE"),
        Line2D([], [], color=NASCH_COLOR, linewidth=1.6, marker="o", markersize=3.5, label="Stochastic"),
        Patch(facecolor=CLOSURE_COLOR, label="Closed stretch of left lane"),
    ]
    add_heading(fig, 0.09, "Where the two models differ in speed",
                "All lanes, 600 to 1,050 s | 50 m sections | Stochastic mean and 95% CI (n = 30)", handles)
    save(fig, "ode_speed_profile", output, previews)


def density_figure(data, output, previews):
    """ODE density along each lane at peak demand."""
    rows = read(data / "lane_density.csv")
    times = np.unique(column(rows, "time_s"))
    cells = np.unique(column(rows, "cell_start_m"))
    # pcolormesh needs the edges of the cells, one more than the number of cells
    time_edges = np.append(times, times[-1] + times[1]) / 60
    cell_edges = np.append(cells, ode.ROAD_END_M)

    fig, axes = plt.subplots(1, 3, figsize=(8.0, 4.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.84, top=0.73, bottom=0.14, wspace=0.08)
    for axis, lane in zip(axes, ode.LANES):
        density = column(rows, lane).reshape(len(times), len(cells))
        image = axis.pcolormesh(time_edges, cell_edges, density.T, cmap=DENSITY_COLORS,
                                vmin=0, vmax=70, rasterized=True)
        for position in (1100, ode.WORK_START_M, ode.WORK_END_M):
            axis.axhline(position, color=LINE_COLOR, linewidth=0.7)
        axis.set_title(f"{lane.capitalize()} lane", pad=8)
        axis.set_xlim(8, 20)
        axis.set_xticks([10, 14, 18])
        axis.set_ylim(900, 2000)
    axes[0].text(np.mean(CLOSURE_MIN), 1550, "Closed", ha="center", va="center",
                 color=TEXT_COLOR, fontsize=9.5)
    for position, label in ((1250, "Merge\nzone"), (1550, "Work\nzone")):
        axes[2].annotate(label, (1.03, position), xycoords=("axes fraction", "data"), va="center",
                         fontsize=8.5, color=TEXT_COLOR, linespacing=1.1)
    axes[0].set_ylabel("Position along motorway (m)")
    axes[0].yaxis.set_major_formatter(THOUSANDS)
    axes[1].set_xlabel("Simulation time (min)", labelpad=7, fontsize=11)

    box = axes[2].get_position()
    bar = fig.colorbar(image, cax=fig.add_axes([0.925, box.y0, 0.014, box.height]))
    bar.outline.set_visible(False)
    bar.ax.set_title("veh/km", fontsize=8.5, color=TEXT_COLOR, fontweight="normal", pad=9)
    add_heading(fig, 0.10, "Where the ODE places congestion",
                f"Density in each 50 m cell | Lane closure at peak demand ({PEAK:,.0f} veh/h)")
    save(fig, "ode_lane_density", output, previews)


def demand_figure(data, output, previews):
    """Throughput and upstream speed against demand."""
    rows = read(data / "demand_sweep.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.7), sharex=True)
    fig.subplots_adjust(left=0.10, right=0.975, top=0.665, bottom=0.13, wspace=0.25)
    for axis, metric in zip(axes, ("flow", "upstream_speed")):
        points = select(rows, model="ode", metric=metric)
        axis.plot(column(points, "demand"), column(points, "mean"), color=ODE_COLOR,
                  linewidth=1.8, linestyle=DASHED, zorder=4)
        points = select(rows, model="nasch", metric=metric)
        axis.errorbar(column(points, "demand"), column(points, "mean"),
                      yerr=column(points, "ci95_half_width"), color=NASCH_COLOR, linewidth=1.5,
                      marker="o", markersize=4.5, capsize=2.5, elinewidth=1.1, zorder=3)
        for demand, label in ((BASELINE, "Baseline"), (PEAK, "Peak")):
            axis.axvline(demand, **GUIDE)
            axis.annotate(label, (demand, 1.015), xycoords=("data", "axes fraction"),
                          ha="center", va="bottom", fontsize=8.5, color=TEXT_COLOR)
        axis.set_xlabel("Demand (veh/h)", labelpad=6)
        axis.set_xlim(1950, 5600)
        axis.set_xticks(range(2000, 5001, 1000))
        axis.xaxis.set_major_formatter(THOUSANDS)
        axis.yaxis.set_major_formatter(THOUSANDS)
        grid(axis)

    # Flow that the two open lanes can carry at 50 mph
    capacity = 2 * 3600 * ode.capacity(ode.free_flow_speed(50))
    axes[0].axhline(capacity, color=LINE_COLOR, linewidth=1)
    axes[0].annotate(f"ODE capacity of two lanes, {capacity:,.0f}", (2020, capacity), xytext=(0, 6),
                     textcoords="offset points", fontsize=8.5, color=TEXT_COLOR, bbox=WHITE_BOX)
    axes[0].set_title("Work zone throughput", pad=17)
    axes[0].set_ylabel("Flow (veh/h)")
    axes[0].set_ylim(1800, 5000)
    axes[1].set_title("Upstream mean speed", pad=17)
    axes[1].set_ylabel("Mean speed (km/h)")
    axes[1].set_ylim(40, 110)

    handles = [
        Line2D([], [], color=ODE_COLOR, linewidth=1.8, linestyle=DASHED, label="ODE"),
        Line2D([], [], color=NASCH_COLOR, linewidth=1.5, marker="o", markersize=4.5, label="Stochastic"),
    ]
    add_heading(fig, 0.10, "Approaching capacity at the lane closure",
                "Cars only, constant demand | 600 to 1,050 s | Stochastic mean and 95% CI (n = 30)", handles)
    save(fig, "ode_demand_sweep", output, previews)


def sensitivity_figure(data, output, previews):
    """Effect of changing one ODE parameter at a time."""
    rows = read(data / "ode_sensitivity.csv")
    parameters = {
        "WAVE_SPEED": ("Wave speed", r"$w$ (m/s)"),
        "LANE_CHANGE_S": ("Lane change time", r"$\tau$ (s)"),
        "MERGE_BIAS": ("Merge bias", r"$\delta_{merge}$"),
        "KEEP_LEFT_BIAS": ("Keep left bias", r"$\delta_{left}$"),
    }
    styles = {
        "flow": {"label": "Work zone throughput", "color": "#595e68", "marker": "D", "linestyle": (0, (1, 2))},
        "speed": {"label": "Work zone speed", "color": "#176b92", "marker": "o", "linestyle": "-"},
        "upstream_speed": {"label": "Upstream speed", "color": "#a8700f", "marker": "s", "linestyle": DASHED},
    }
    fig, axes = plt.subplots(1, 4, figsize=(8.7, 4.3), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.98, top=0.68, bottom=0.21, wspace=0.14)
    for axis, (name, (title, xlabel)) in zip(axes, parameters.items()):
        axis.axhline(0, color="#8a939c", linewidth=0.9, zorder=1)
        axis.axvline(getattr(ode, name), **GUIDE)
        for metric, style in styles.items():
            points = select(rows, parameter=name, metric=metric)
            values = column(points, "value")
            axis.plot(values, column(points, "change_percent"), linewidth=1.6, markersize=4, zorder=3, **style)
        ticks = values[[0, 3, 6]]
        axis.set_xticks(ticks, [f"{tick:.3g}" for tick in ticks])
        axis.set_title(title, pad=9)
        axis.set_xlabel(xlabel, labelpad=6)
        grid(axis)

    # Below this wave speed the two open lanes cannot carry the peak demand.
    # It comes from setting ode.capacity(v) to the peak flow per lane.
    v = ode.free_flow_speed(50)
    lane_flow = PEAK / 2 / 3600
    critical = lane_flow * v / (v * ode.JAM_DENSITY - lane_flow)
    left, right = axes[0].get_xlim()
    axes[0].axvspan(left, critical, color=CLOSURE_COLOR, linewidth=0, zorder=0)
    axes[0].set_xlim(left, right)
    axes[0].text(critical + 0.09, -36.5, "Shaded: capacity\nbelow demand", va="center",
                 fontsize=8.5, color=TEXT_COLOR, bbox=WHITE_BOX)
    axes[0].yaxis.set_major_locator(MaxNLocator(6))
    axes[0].yaxis.set_major_formatter(PercentFormatter(decimals=0))
    axes[0].set_ylabel("Change relative to A2")

    handles = [Line2D([], [], linewidth=1.6, markersize=4, **style) for style in styles.values()]
    add_heading(fig, 0.095, "Sensitivity of the ODE model",
                "Lane closure at peak demand | Each parameter varied by up to 30%", handles)
    fig.text(0.095, 0.035, r"Vertical guides mark the values in use. The queue release time $\tau_B$ "
             "had no effect, as no entrance queue forms.", fontsize=8.8, color=TEXT_COLOR)
    save(fig, "ode_sensitivity", output, previews)


FIGURES = {
    "closure": closure_figure,
    "profile": profile_figure,
    "density": density_figure,
    "demand": demand_figure,
    "sensitivity": sensitivity_figure,
}


def main():
    parser = argparse.ArgumentParser(description="Plot the ODE results.")
    parser.add_argument("--data", type=Path, default=ROOT / "results" / "ode_analysis")
    parser.add_argument("--output", type=Path, help="defaults to a figures folder inside --data")
    parser.add_argument("--preview-dir", type=Path)
    parser.add_argument("--only", choices=FIGURES)
    args = parser.parse_args()
    output = args.output or args.data / "figures"
    output.mkdir(parents=True, exist_ok=True)
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    set_style()
    for name, draw in FIGURES.items():
        if args.only in (None, name):
            draw(args.data, output, args.preview_dir)
    print(f"Figures saved in {output}")


if __name__ == "__main__":
    main()
