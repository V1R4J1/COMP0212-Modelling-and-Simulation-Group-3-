#Generate report figures from existing statistical experiment CSVs.
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
from scipy.stats import t


#map each report metric to its display units and CSV column
METRICS = {
    "speed": ("Mean speed", "km/h", "mean_speed_km_per_h"),
    "flow": ("Traffic flow", "veh/h", "flow_veh_per_h"),
    "density": ("Traffic density", "veh/km", "density_veh_per_km"),
}
SCENARIOS = {
    "baseline": ("All lanes open", "#626b75", (0, (1, 2))),
    "speed-only": ("Reduced speed only", "#176b92", (0, (5, 2.5))),
    "roadworks": ("Lane closure and reduced speed", "#b14425", "-"),
}
COLORS = {"cars": "#176b92", "mixed": "#b14425"}
CLOSURE_COLOR = "#ece7dc"


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        yield from csv.DictReader(source)


def confidence_interval(values):
    #calculate pointwise Student t intervals across replication rows
    values = np.asarray(values, dtype=float)
    #mask missing speed observations when the measurement window has no vehicle time
    present = np.isfinite(values)
    #Count the usable replications independently at each point in time.
    count = present.sum(axis=0)
    total = np.where(present, values, 0).sum(axis=0)
    center = np.divide(total, count, out=np.full(count.shape, np.nan), where=count > 0)
    squared = np.where(present, (values - center) ** 2, 0).sum(axis=0)
    #calculate the sample variance across the replication dimension
    variance = np.divide(squared, count - 1, out=np.full(count.shape, np.nan), where=count > 1)
    #apply the t critical value to the standard error for each observation window
    half = t.ppf(0.975, count - 1) * np.sqrt(variance / np.maximum(count, 1))
    return center, center - half, center + half


def load_traffic(results, code, seeds, section):
    samples = defaultdict(dict)
    for row in rows(results / "raw" / code / "measurements.csv"):
        if row["section"] != section or row["lane"] != "all_lanes":
            continue
        scenario = row["scenario"]
        seed = int(row["seed"])
        interval = int(row["window_start_s"]), int(row["window_end_s"])
        #prevent duplicate measurements for the same run and interval
        if interval in samples[scenario, seed]:
            raise ValueError(f"Duplicate interval in {code}, {scenario}, seed {seed}")
        samples[scenario, seed][interval] = [
            float(row[column]) if row[column] else np.nan
            for _, _, column in METRICS.values()
        ]
    data = {}
    for scenario in SCENARIOS:
        intervals = sorted(samples[scenario, seeds[0]])
        #Require matching intervals across seeds before estimating confidence bands.
        if not intervals or any(
            set(samples[scenario, seed]) != set(intervals) for seed in seeds
        ):
            raise ValueError(f"Incomplete interval coverage for {code}, {scenario}")
        #shape the data as replication, time interval and metric
        values = np.array([[samples[scenario, seed][key] for key in intervals] for seed in seeds])
        data[scenario] = np.array(intervals).mean(axis=1) / 60, values
    return data


def draw_interval(axis, time, samples, color, linestyle="-"):
    #draw the estimated mean and its pointwise 95% confidence band
    center, low, high = confidence_interval(samples)
    axis.fill_between(time, low, high, color=color, alpha=0.15, linewidth=0)
    axis.plot(time, center, color=color, linestyle=linestyle, linewidth=1.55)


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelsize": 10, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#929aa2",
        "axes.labelcolor": "#28323d", "text.color": "#202a33",
        "xtick.color": "#3e4852", "ytick.color": "#3e4852",
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.linewidth": 0.7, "pdf.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def grid(axis):
    axis.grid(axis="y", color="#dfe3e7", linewidth=0.7)
    axis.set_axisbelow(True)


def save(fig, filename, output, previews):
    #Save vector PDFs for the LaTeX report, with optional raster previews.
    fig.savefig(output / f"{filename}.pdf")
    if previews is not None:
        fig.savefig(previews / f"{filename}.png", dpi=170)
    plt.close(fig)


def traffic_figure(results, configuration, seeds, closure, output, previews):
    section = configuration["A1"]["analysis_section"]
    #one row per metric, with comparable vertical scales across the two demands
    fig, axes = plt.subplots(3, 2, figsize=(8.0, 7.4), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.15, right=0.97, top=0.75, bottom=0.10,
                        wspace=0.14, hspace=0.29)
    #compare the demand levels while keeping vehicle composition fixed
    for column, code in enumerate(("A1", "A2")):
        data = load_traffic(results, code, seeds, section)
        demand = float(configuration[code]["demand_veh_per_h"])
        title = "Baseline demand" if column == 0 else "Peak demand"
        axes[0, column].set_title(f"{title} ({demand:,.0f} veh/h)", pad=9)
        for index, (metric, (label, unit, _)) in enumerate(METRICS.items()):
            axis = axes[index, column]
            axis.axvspan(closure[0] / 60, closure[1] / 60, color=CLOSURE_COLOR,
                         linewidth=0, zorder=0)
            #Use matching colours and styles for the three motorway conditions.
            for scenario, (_, color, style) in SCENARIOS.items():
                time, values = data[scenario]
                draw_interval(axis, time, values[:, :, index], color, style)
            axis.set_xlim(0, 30)
            axis.set_xticks(np.arange(0, 31, 5))
            axis.yaxis.set_major_locator(MaxNLocator(5))
            axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            grid(axis)
            if column == 0:
                axis.set_ylabel(f"{label}\n({unit})")
    for axis in axes[1:, 0]:
        axis.set_ylim(bottom=0)
    handles = [Line2D([0], [0], color=color, linestyle=style, lw=1.7, label=label)
               for label, color, style in SCENARIOS.values()]
    handles.append(Patch(facecolor=CLOSURE_COLOR, label="Lane closure interval"))
    fig.text(0.10, 0.975, "Traffic response to motorway restrictions", fontsize=16,
             fontweight="bold", va="top")
    fig.text(0.10, 0.921, f"Cars only | 30 second intervals | Mean and pointwise 95% CI (n = {len(seeds)})",
             fontsize=10, color="#46515c", va="top")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.09, 0.89),
               ncol=2, frameon=False, fontsize=9.2, columnspacing=1.3)
    fig.supxlabel("Simulation time (min)", y=0.035, fontsize=11)
    save(fig, "traffic_performance_ci", output, previews)


def matched_effects(results, seeds):
    samples = {}
    for row in rows(results / "replicate_metrics.csv"):
        if row["scenario"] == "roadworks":
            samples[row["configuration"], int(row["seed"])] = {
                metric: float(row[metric]) for metric in METRICS
            }
    #add the per replication maximum queue extent to the main performance metrics
    for row in rows(results / "replicate_recovery.csv"):
        samples[row["configuration"], int(row["seed"])]["queue"] = float(row["max_upstream_queue_m"])
    #use a fixed bootstrap seed so report confidence intervals can be reproduced
    rng = np.random.default_rng(20261219)
    #Draw the same replication indices for cars only and mixed traffic.
    resamples = rng.integers(0, len(seeds), size=(20000, len(seeds)))
    effects = {}
    for demand, car_code, mixed_code in (("baseline", "A1", "B1"), ("peak", "A2", "B2")):
        for metric in (*METRICS, "queue"):
            cars = np.array([samples[car_code, seed][metric] for seed in seeds])
            mixed = np.array([samples[mixed_code, seed][metric] for seed in seeds])
            #calculate the percentage change in the sample means, not the mean of individual percentages
            estimate = (mixed.mean() / cars.mean() - 1) * 100
            #resample paired seeds for the ratio of means
            base = cars[resamples].mean(axis=1)
            if np.any(base == 0):
                raise ValueError(f"Cannot calculate relative bootstrap interval for {metric}")
            bootstrap = (mixed[resamples].mean(axis=1) / base - 1) * 100
            #use the central 95 percent of the bootstrap distribution
            low, high = np.quantile(bootstrap, [0.025, 0.975])
            effects[demand, metric] = estimate, low, high
    return effects


def effects_figure(results, configuration, seeds, output, previews):
    effects = matched_effects(results, seeds)
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.8))
    fig.subplots_adjust(left=0.14, right=0.96, top=0.76, bottom=0.14,
                        wspace=0.38, hspace=0.53)
    labels = {key: value[0] for key, value in METRICS.items()}
    labels["queue"] = "Mean maximum queue extent"
    for axis, metric in zip(axes.flat, (*METRICS, "queue")):
        axis.set_title(labels[metric], loc="left", pad=9)
        values = [effects[demand, metric] for demand in ("baseline", "peak")]
        #Include zero and all confidence interval endpoints when setting each horizontal axis.
        low = min(0, *(item[1] for item in values))
        high = max(0, *(item[2] for item in values))
        padding = max((high - low) * 0.16, 0.08)
        axis.set_xlim(low - padding, high + padding)
        #zero represents no estimated change from HGV inclusion
        axis.axvline(0, color="#727c86", linestyle=(0, (3, 3)), linewidth=1)
        for row, (effect, lower, upper) in enumerate(values):
            pos = 1 - row
            color = COLORS["cars"] if row == 0 else COLORS["mixed"]
            #Show the interval endpoints and the estimated percentage change as a point.
            axis.hlines(pos, lower, upper, color=color, linewidth=2.1)
            axis.vlines([lower, upper], pos - 0.075, pos + 0.075, color=color, linewidth=1.1)
            axis.scatter(effect, pos, color=color, s=32, zorder=3)
            annotation = f"{effect:+.2f}%  [{lower:+.2f}, {upper:+.2f}]".replace("-", "−")
            axis.text(0.5, pos + 0.21, annotation,
                      transform=axis.get_yaxis_transform(), ha="center", va="bottom",
                      color=color, fontsize=8.7)
        axis.set_yticks([0, 1], ["Peak", "Baseline"])
        axis.set_ylim(-0.34, 1.58)
        axis.spines.left.set_visible(False)
        axis.tick_params(axis="y", length=0, pad=5)
        axis.xaxis.set_major_locator(MaxNLocator(5))
        axis.grid(axis="x", color="#dfe3e7", linewidth=0.7)
        axis.set_axisbelow(True)
    fig.text(0.14, 0.975, "Effect of HGV inclusion during the lane closure", fontsize=15.5,
             fontweight="bold", va="top")
    fig.text(0.14, 0.909, "Percentage change and paired 95% bootstrap confidence interval",
             fontsize=10, color="#46515c", va="top")
    share = float(configuration["B1"]["hgv_fraction"]) * 100
    fig.text(0.14, 0.868,
             f"Mixed traffic: {share:.2f}% HGVs | {len(seeds)} matched seeds | "
             "Individual scales by metric",
             fontsize=9, color="#46515c", va="top")
    fig.supxlabel("Change relative to cars only (%)", y=0.04, fontsize=11)
    save(fig, "hgv_effects_ci", output, previews)
    for (demand, metric), (effect, low, high) in effects.items():
        print(f"{demand}, {metric}: {effect:+.2f}% [{low:+.2f}, {high:+.2f}]")


def load_queue(results, code, seeds):
    samples = defaultdict(dict)
    for row in rows(results / "raw" / code / "road_state.csv"):
        if row["scenario"] == "roadworks":
            seed = int(row["seed"])
            second = int(row["step_start_s"])
            if second in samples[seed]:
                raise ValueError(f"Duplicate queue observation in {code}, seed {seed}, second {second}")
            samples[seed][second] = float(row["upstream_queue_extent_m"])
    #verify that every replication contains the same one second time sequence
    seconds = sorted(samples[seeds[0]])
    if not seconds or any(set(samples[seed]) != set(seconds) for seed in seeds):
        raise ValueError(f"Incomplete queue observations for {code}")
    if seconds != list(range(len(seconds))):
        raise ValueError("Queue observations must be recorded every second from time zero")
    return np.array([[samples[seed][second] for second in seconds] for seed in seeds])


def draw_queue(axis, samples, start, end, width, color, style, reference=0, divisor=60):
    #Average each time interval within a seed before estimating uncertainty.
    bins = samples[:, start:end].reshape(samples.shape[0], -1, width).mean(axis=2)
    time = (np.arange(start, end, width) + width / 2 - reference) / divisor
    draw_interval(axis, time, bins, color, style)


def queue_figure(results, configuration, seeds, closure, output, previews):
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.2), sharey="col")
    fig.subplots_adjust(left=0.11, right=0.97, top=0.72, bottom=0.12,
                        wspace=0.26, hspace=0.48)
    for column, codes in enumerate((("A1", "B1"), ("A2", "B2"))):
        title = "Baseline demand" if column == 0 else "Peak demand"
        demand = float(configuration[codes[0]]["demand_veh_per_h"])
        axes[0, column].set_title(f"{title} ({demand:,.0f} veh/h)", pad=9)
        for axis in axes[:, column]:
            axis.set_ylabel("Queue extent (m)")
            axis.yaxis.set_major_locator(MaxNLocator(5))
            grid(axis)
        upper, lower = axes[:, column]
        upper.axvspan(closure[0] / 60, closure[1] / 60, color=CLOSURE_COLOR, linewidth=0)
        lower.axvspan(-30, 0, color=CLOSURE_COLOR, linewidth=0)
        #the lower panel expresses time relative to the instant the lane reopens
        lower.axvline(0, color="#726b61", linewidth=0.9, linestyle=(0, (3, 3)))
        for code, (color, style) in zip(codes, ((COLORS["cars"], "-"), (COLORS["mixed"], (0, (5, 2))))):
            samples = load_queue(results, code, seeds)
            #Use 30 second averages for the full run and five second averages near reopening.
            draw_queue(upper, samples, 0, samples.shape[1], 30, color, style)
            draw_queue(lower, samples, closure[1] - 30, closure[1] + 60, 5,
                       color, style, reference=closure[1], divisor=1)
        upper.set_xlim(0, 30)
        upper.set_xticks(np.arange(0, 31, 5))
        upper.set_xlabel("Simulation time (min)")
        lower.set_xlim(-30, 60)
        lower.set_xticks([-30, -15, 0, 15, 30, 45, 60])
        lower.set_xlabel("Seconds from lane reopening")
        #queue extent is nonnegative; the two demand columns have different vertical scales
        upper.set_ylim(bottom=0)
    fig.text(0.11, 0.975, "Upstream congestion and recovery", fontsize=16,
             fontweight="bold", va="top")
    fig.text(0.11, 0.919, f"Mean and pointwise 95% CI (n = {len(seeds)}) | Vertical scales differ by demand",
             fontsize=9.8, color="#46515c", va="top")
    fig.text(0.11, 0.88, "30 second intervals above | 5 second intervals below",
             fontsize=9.8, color="#46515c", va="top")
    handles = [Line2D([0], [0], color=COLORS["cars"], lw=1.8, label="Cars only"),
               Line2D([0], [0], color=COLORS["mixed"], lw=1.8, linestyle=(0, (5, 2)), label="Mixed traffic"),
               Patch(facecolor=CLOSURE_COLOR, label="Lane closure active")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.10, 0.842),
               ncol=3, frameon=False, fontsize=9.2)
    save(fig, "upstream_queue_ci", output, previews)


def main():
    parser = argparse.ArgumentParser(
        description="Create report figures with confidence intervals from existing NaSch results."
    )
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "statistical")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()
    output = args.output or args.results / "improved_figures"
    output.mkdir(parents=True, exist_ok=True)
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
    configuration = {row["configuration"]: row for row in rows(args.results / "experiment_configurations.csv")}
    reference = configuration["A1"]
    seeds = list(range(int(reference["first_seed"]), int(reference["last_seed"]) + 1))
    closure = int(reference["analysis_start_s"]), int(reference["analysis_end_s"])
    #Confirm the configuration metadata uses a common seed range and closure interval.
    for row in configuration.values():
        assert int(row["replications"]) == len(seeds)
        assert (int(row["first_seed"]), int(row["last_seed"])) == (seeds[0], seeds[-1])
        assert (int(row["analysis_start_s"]), int(row["analysis_end_s"])) == closure
    set_style()
    traffic_figure(args.results, configuration, seeds, closure, output, args.preview_dir)
    effects_figure(args.results, configuration, seeds, output, args.preview_dir)
    queue_figure(args.results, configuration, seeds, closure, output, args.preview_dir)
    print(f"Saved three PDF figures in {output}")


if __name__ == "__main__":
    main()
