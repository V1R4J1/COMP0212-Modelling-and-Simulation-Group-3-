#Plot measurements from either motorway model using the shared CSV format.

import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


#default location of the NaSch output when no CSV path is given
DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results" / "nasch"


#Assign each disruption scenario a consistent colour and line pattern.
STYLES = {
    "baseline": ("#52647A", (0, (6, 3)), "All lanes open"),
    "speed-only": ("#126885", (0, (1, 2)), "Reduced limit only"),
    "roadworks": ("#AD432B", "-", "Lane closure + reduced limit"),
    "incident": ("#AD432B", "-", "Fixed incident"),
    "random-incidents": ("#9A556E", "-", "Random incidents"),
    "weather": ("#247459", "-", "Wet weather"),
}
SCENARIO_ORDER = tuple(STYLES)
SECTIONS = {
    "upstream": "upstream section",
    "work_zone": "work zone",
    "downstream": "downstream section",
    "whole_motorway": "whole motorway",
}
LANES = {
    "all_lanes": "all lanes", "left": "left lane",
    "middle": "middle lane", "right": "right lane",
}
METRICS = ("flow_veh_per_h", "density_veh_per_km", "mean_speed_km_per_h")
CLOSURE_COLOUR = "#E8D8CB"


def read_rows(path, required_columns):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        #validate the header before attempting to read the measurement columns
        missing = set(required_columns) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")
        yield from reader


def load_measurements(path, section, lane, scenario_filter, seed_filter):
    required = ("section", "lane", "scenario", "seed", "window_start_s",
                "window_end_s", "detector_m", *METRICS)
    #group measurement windows by scenario and random seed
    runs = defaultdict(dict)
    detector_positions = set()
    for row in read_rows(path, required):
        #Only plot the chosen section and lane; all lanes is a precomputed total.
        if row["section"] != section or row["lane"] != lane:
            continue
        scenario, seed = row["scenario"], int(row["seed"])
        if scenario_filter and scenario not in scenario_filter:
            continue
        if seed_filter is not None and seed != seed_filter:
            continue

        start, end = int(row["window_start_s"]), int(row["window_end_s"])
        #reject repeated measurement windows and invalid interval durations
        if end <= start or (start, end) in runs[scenario, seed]:
            raise ValueError(f"Invalid or repeated window for {scenario}, seed {seed}: {start}–{end}")
        #read missing measurements as None instead of treating them as zero
        values = tuple(float(row[key]) if row[key].strip() else None for key in METRICS)
        runs[scenario, seed][start, end] = values
        detector_positions.add(float(row["detector_m"]))

    if not runs:
        raise ValueError(f"No measurements match section {section!r}, lane {lane!r}, and the filters.")
    return runs, detector_positions


def load_queues(path, runs):
    #average the second by second queue data inside each measurement interval
    intervals = {key: sorted(windows) for key, windows in runs.items()}
    starts = {key: [window[0] for window in windows] for key, windows in intervals.items()}
    totals = defaultdict(lambda: [0.0, 0])
    required = ("scenario", "seed", "step_start_s", "upstream_queue_extent_m")
    for row in read_rows(path, required):
        key = row["scenario"], int(row["seed"])
        if key not in intervals:
            continue
        time_s = int(row["step_start_s"])
        #locate the measurement window containing this second
        index = bisect_right(starts[key], time_s) - 1
        if index >= 0:
            window = intervals[key][index]
            #Ensure the queue sample belongs to this reporting interval.
            if time_s < window[1]:
                tally = totals[key, window]
                tally[0] += float(row["upstream_queue_extent_m"])
                tally[1] += 1

    return {(key, window): total / count for (key, window), (total, count) in totals.items()
            if count == window[1] - window[0]}


def load_closure_periods(path, runs):
    #Shade closures only when all runs of a scenario share the same schedule.
    block_rules = defaultdict(set)
    required = ("scenario", "seed", "rule", "rule_start_s", "rule_end_s")
    for row in read_rows(path, required):
        key = row["scenario"], int(row["seed"])
        if row["rule"] == "block" and key in runs:
            block_rules[key].add((int(row["rule_start_s"]), int(row["rule_end_s"])))

    #collect closure periods for the scenarios present in the plot
    periods = set()
    for scenario in {key[0] for key in runs}:
        schedules = {frozenset(block_rules[key]) for key in runs if key[0] == scenario}
        #Shade a closure only if every seed follows the same schedule.
        if len(schedules) == 1:
            periods.update(schedules.pop())

    #merge overlapping closures to avoid double shading
    merged = []
    for start, end in sorted(periods):
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        elif start < end:
            merged.append((start, end))
    return merged


def group_by_scenario(runs, queues):
    grouped = defaultdict(lambda: defaultdict(lambda: [[], [], [], []]))
    for key, windows in runs.items():
        scenario, _ = key
        for window, values in windows.items():
            #collect observations across seeds at the same simulated time
            buckets = grouped[scenario][window]
            for bucket, value in zip(buckets, (*values, queues.get((key, window)))):
                if value is not None:
                    bucket.append(value)
    return grouped


def draw_plot(grouped, periods, section, lane, runs, detector_positions, output):
    scenarios = sorted(grouped, key=lambda name: (
        SCENARIO_ORDER.index(name) if name in SCENARIO_ORDER else len(SCENARIO_ORDER), name
    ))
    has_queue = any(buckets[3] for windows in grouped.values() for buckets in windows.values())
    #determine if at least one metric has several independent observations
    has_range = any(len(values) > 1 for windows in grouped.values()
                    for buckets in windows.values() for values in buckets)
    all_windows = [window for windows in grouped.values() for window in windows]
    plot_start = min(start for start, _ in all_windows)
    plot_end = max(end for _, end in all_windows)
    #clip the closure shading to the selected plot time range
    periods = [(max(start, plot_start), min(end, plot_end)) for start, end in periods
               if start < plot_end and end > plot_start]
    legend_wraps = len(scenarios) + bool(periods) > 4

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": "#172638",
        "axes.labelcolor": "#405469", "xtick.color": "#405469", "ytick.color": "#405469",
        "axes.edgecolor": "#C5CDD7", "axes.spines.top": False, "axes.spines.right": False,
        "savefig.facecolor": "white",
    })
    if has_queue:
        fig, axes = plt.subplots(2, 2, figsize=(11.3, 7.2), sharex=True)
        axes = axes.flatten()
        fig.subplots_adjust(left=0.083, right=0.977, top=0.732 if legend_wraps else 0.765,
                            bottom=0.125, hspace=0.39, wspace=0.24)
    else:
        fig, axes = plt.subplots(3, 1, figsize=(9.3, 8.2), sharex=True)
        fig.subplots_adjust(left=0.115, right=0.965, top=0.748 if legend_wraps else 0.787,
                            bottom=0.105, hspace=0.49)

    axis_labels = (
        ("Traffic flow", "Vehicles per hour"),
        ("Traffic density", "Vehicles per km"),
        ("Mean vehicle speed", "km/h"),
        ("Upstream queue extent", "Metres"),
    )
    lines_for_legend = {}
    for metric, (axis, (title, unit)) in enumerate(zip(axes, axis_labels)):
        axis.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=9)
        axis.set_ylabel(unit, labelpad=6)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#DCE3EB", linewidth=0.7)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

        #draw the physical lane closure before adding the time series
        for start, end in periods:
            axis.axvspan(start / 60, end / 60, color=CLOSURE_COLOUR, alpha=0.42, linewidth=0)

        for i, scenario in enumerate(scenarios):
            windows = sorted(grouped[scenario])
            times = [(start + end) / 120 for start, end in windows]
            samples = [grouped[scenario][window][metric] for window in windows]
            if not any(samples):
                continue
            colour, style, label = STYLES.get(scenario, (f"C{i % 10}", "-", scenario))
            #Calculate the mean and observed range across seeds for each time window.
            average = [mean(values) if values else float("nan") for values in samples]
            low = [min(values) if values else float("nan") for values in samples]
            high = [max(values) if values else float("nan") for values in samples]
            #shaded variation is the observed min to max range, not a confidence interval
            axis.fill_between(times, low, high, color=colour, alpha=0.09, linewidth=0)
            line, = axis.plot(times, average, label=label, color=colour,
                              linestyle=style, linewidth=1.9, solid_capstyle="round",
                              marker="o" if sum(bool(values) for values in samples) == 1 else None)
            lines_for_legend.setdefault(scenario, line)

        axis.set_xlim(plot_start / 60, plot_end / 60)
        axis.set_ylim(bottom=0)
        if axis.get_ylim()[1] < 1:
            axis.set_ylim(0, 1)
            axis.set_yticks([0, 1])

    for axis in axes[-(2 if has_queue else 1):]:
        axis.set_xlabel("Simulation time (min)", labelpad=7)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=6))

    #label the figure with the actual number of plotted replications
    seed_counts = {scenario: sum(key[0] == scenario for key in runs) for scenario in scenarios}
    if len(set(seed_counts.values())) == 1:
        n = next(iter(seed_counts.values()))
        sample_note = f"Mean across {n} seeds" if n > 1 else "One seed per scenario"
    else:
        sample_note = "Mean across available seeds in each scenario"
    note = f"{SECTIONS[section].capitalize()} · {LANES[lane]} · {sample_note}"
    fig.text(0.083 if has_queue else 0.115, 0.955, "Motorway traffic under disruption",
             fontsize=22, fontweight="bold", va="top")
    fig.text(0.083 if has_queue else 0.115, 0.899, note, fontsize=10.5, color="#405469", va="top")

    handles = [lines_for_legend[scenario] for scenario in scenarios]
    if periods:
        handles.append(Patch(facecolor=CLOSURE_COLOUR, alpha=0.55, label="Lane closure active"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.075 if has_queue else 0.107, 0.867),
               ncol=min(len(handles), 4), frameon=False, fontsize=9.5, handlelength=2.6)

    method_notes = []
    if len(detector_positions) == 1:
        detector = next(iter(detector_positions))
        method_notes.append(f"Flow measured at {detector:,.0f} m.")
    if has_range:
        method_notes.append("Coloured bands show the range across seeds.")
    if has_queue:
        method_notes.append("Queue extent is averaged per window across all lanes.")
    if method_notes:
        fig.text(0.083 if has_queue else 0.115, 0.028, "  ".join(method_notes),
                 fontsize=8.6, color="#405469")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Plot motorway speed, flow, density and queue extent from CSV results."
    )
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_RESULTS,
                        help="results directory or measurements CSV")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS / "motorway_traffic.png",
                        help="figure path, e.g. motorway_traffic.png or motorway_traffic.pdf")
    parser.add_argument("--section", choices=SECTIONS, default="work_zone")
    parser.add_argument("--lane", choices=LANES, default="all_lanes")
    parser.add_argument("--scenario", action="append", help="select a scenario; repeat to compare")
    parser.add_argument("--seed", type=int, help="plot one specific seed")
    args = parser.parse_args(argv)

    #accept either the results directory or a specific measurements CSV
    measurements = args.csv / "measurements.csv" if args.csv.is_dir() else args.csv
    if args.csv == DEFAULT_RESULTS and not args.csv.exists():
        measurements = args.csv / "measurements.csv"
    #load queue and event information from the same simulation directory if available
    road_state = measurements.with_name("road_state.csv")
    events = measurements.with_name("events.csv")
    if args.output.resolve() in {measurements.resolve(), road_state.resolve(), events.resolve()}:
        parser.error("choose a figure path that is different from the input CSVs")
    try:
        runs, detectors = load_measurements(
            measurements, args.section, args.lane, args.scenario, args.seed
        )
        queues = load_queues(road_state, runs) if road_state.is_file() else {}
        periods = load_closure_periods(events, runs) if events.is_file() else []
        draw_plot(group_by_scenario(runs, queues), periods, args.section, args.lane,
                  runs, detectors, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
