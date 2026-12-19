#Compare traffic across four demand and vehicle composition configurations.

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, stdev
import math
import subprocess
import sys

import matplotlib
#Use a noninteractive plotting backend for batch experiments.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import t as student_t

from data.extract_m1_parameters import repository_csv, load_records, window_totals


ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("baseline", "speed-only", "roadworks")
METRICS = ("speed", "flow", "density")
METRIC_LABELS = {
    "speed": ("Mean speed", "km/h"),
    "flow": ("Traffic flow", "veh/h"),
    "density": ("Traffic density", "veh/km"),
}
#A configurations contain cars only, B configurations include the HGV proxy.
CONFIG_LABELS = {
    "A1": "Cars, baseline demand", "A2": "Cars, peak demand",
    "B1": "Mixed, baseline demand", "B2": "Mixed, peak demand",
}
SCENARIO_LABELS = {
    "baseline": "All lanes open", "speed-only": "Reduced speed only",
    "roadworks": "Lane closure + reduced speed",
}


def measured_configurations():
    #load the measured demand windows instead of hard coding the extracted values
    records = load_records(repository_csv(), "M1/4771A", "2017-02-08")
    base_count, base_long, base_rate = window_totals(records, "12:00", "12:30")
    peak_count, peak_long, peak_rate = window_totals(records, "07:00", "07:30")
    #Pool the traffic counts to get a shared composition for both mixed configurations.
    fraction = round((base_long + peak_long) / (base_count + peak_count), 5)
    return {
        "A1": (base_rate, 0.0), "A2": (peak_rate, 0.0),
        "B1": (base_rate, fraction), "B2": (peak_rate, fraction),
    }


def run_configuration(code, parameters, args):
    demand, hgv_fraction = parameters
    #keep raw CSVs separate so configurations cannot overwrite one another
    destination = args.output_dir / "raw" / code
    #launch the simulator with the same seed range for every configuration
    cmd = [
        sys.executable, str(ROOT / "models" / "nagel_schreckenberg.py"),
        "--scenario", "compare", "--runs", str(args.runs),
        "--seed", str(args.seed), "--base-demand", str(demand),
        "--peak-demand", str(demand), "--hgv-fraction", str(hgv_fraction),
        "--output-dir", str(destination),
    ]
    #equal base and peak inputs keep demand constant for each configuration
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    #Surface the simulator's error if a child process fails.
    if result.returncode:
        raise RuntimeError(f"Simulation {code} failed:\n{result.stdout}\n{result.stderr}")
    return code


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_measurements(args):
    #use the simulator CSVs to recover window and replication statistics
    runs = {}
    time_series = defaultdict(list)
    #retain the first seed set for validation across subsequent configurations
    reference_seeds = None
    for configuration in CONFIG_LABELS:
        rows = read_csv(args.output_dir / "raw" / configuration / "measurements.csv")
        selected = defaultdict(list)

        for row in rows:
            #select section totals only; do not count the individual lanes again
            if row["section"] != args.section or row["lane"] != "all_lanes":
                continue
            scenario, seed = row["scenario"], int(row["seed"])
            start, end = int(row["window_start_s"]), int(row["window_end_s"])
            values = (
                float(row["mean_speed_km_per_h"]) if row["mean_speed_km_per_h"] else None,
                float(row["flow_veh_per_h"]),
                float(row["density_veh_per_km"]),
            )
            for metric, value in zip(METRICS, values):
                if value is not None:
                    #Place each measurement at the midpoint of its interval in minutes.
                    key = configuration, scenario, (start + end) / 120, metric
                    time_series[key].append(value)

            #only include complete windows within the chosen disruption period
            if start >= args.analysis_start and end <= args.analysis_end:
                selected[scenario, seed].append(row)

        seeds = {seed for _, seed in selected}
        #Check that every scenario has the same complete set of seeds.
        expected_runs = {(scenario, seed) for scenario in SCENARIOS for seed in seeds}
        if len(seeds) < 2 or set(selected) != expected_runs:
            raise ValueError(f"{configuration} has incomplete scenario/seed coverage.")
        if not args.analyse_only and seeds != set(range(args.seed, args.seed + args.runs)):
            raise ValueError(f"{configuration} does not contain the requested seeds.")
        #paired comparisons require the same replications across all configurations
        if reference_seeds is not None and seeds != reference_seeds:
            raise ValueError("Configurations must contain the same seeds for matched comparisons.")
        reference_seeds = seeds

        for (scenario, seed), windows in selected.items():
            windows.sort(key=lambda row: int(row["window_start_s"]))
            #Check the selected windows form an uninterrupted time interval.
            boundary = args.analysis_start
            for row in windows:
                if int(row["window_start_s"]) != boundary:
                    raise ValueError("The analysis window must align with complete CSV intervals.")
                boundary = int(row["window_end_s"])
            if boundary != args.analysis_end:
                raise ValueError("The analysis window ends outside the available CSV intervals.")

            duration = args.analysis_end - args.analysis_start
            #throughput comes from downstream boundary crossings during the analysis period
            crossings = sum(float(row["crossings"]) for row in windows)
            density_seconds = 0.0
            vehicle_seconds = 0.0
            speed_weighted_sum = 0.0

            for row in windows:
                seconds = int(row["window_end_s"]) - int(row["window_start_s"])
                density = float(row["density_veh_per_km"])
                length_km = (float(row["section_end_m"]) - float(row["section_start_m"])) / 1000
                #Weight each window speed by the total time spent by vehicles in that section.
                weight = density * length_km * seconds
                density_seconds += density * seconds
                #exclude undefined speeds when the section contains no vehicle time
                if row["mean_speed_km_per_h"]:
                    vehicle_seconds += weight
                    speed_weighted_sum += float(row["mean_speed_km_per_h"]) * weight

            #one observation per seed avoids treating consecutive time windows as independent
            runs[configuration, scenario, seed] = {
                "speed": speed_weighted_sum / vehicle_seconds if vehicle_seconds else None,
                "flow": crossings * 3600 / duration,
                "density": density_seconds / duration,
            }
    return runs, time_series


def interval(values):
    #Calculate a Student t confidence interval across independent seeds.
    #Keep defined observations and calculate uncertainty using their sample size.
    values = [value for value in values if value is not None]
    n = len(values)
    if n < 2:
        raise ValueError("At least two defined independent replications are required.")
    avg, sd = mean(values), stdev(values)
    #use the sample standard error with a two sided t critical value
    half = student_t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    #relative precision is undefined when the mean is zero
    relative = half / abs(avg) * 100 if avg else None
    return n, avg, sd, half, relative


def summarise(runs):
    statistics = {}
    for configuration in CONFIG_LABELS:
        for scenario in SCENARIOS:
            #Group the individual replication means by configuration and scenario.
            samples = [values for (code, event, _), values in runs.items()
                       if code == configuration and event == scenario]
            for metric in METRICS:
                n, avg, sd, half, relative = interval([value[metric] for value in samples])
                statistics[configuration, scenario, metric] = {
                    "configuration": configuration, "scenario": scenario,
                    "metric": metric, "n": n, "mean": avg, "standard_deviation": sd,
                    "ci95_half_width": half, "ci95_lower": avg - half,
                    "ci95_upper": avg + half, "relative_half_width_percent": relative,
                    #assess the confidence interval precision against the predefined target
                    "meets_5_percent_target": relative <= 5.0 if relative is not None else "",
                }
    return statistics


def write_latex_table(path, statistics, scenario, args):
    #export a compact mean and confidence interval table for the report
    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \begin{tabular}{lrrr}",
        r"        \hline",
        r"        Configuration & Speed (km/h) & Flow (veh/h) & Density (veh/km) \\",
        r"        \hline",
    ]
    for code in CONFIG_LABELS:
        cells = []
        for metric in METRICS:
            row = statistics[code, scenario, metric]
            cells.append(f"${row['mean']:.2f} \\pm {row['ci95_half_width']:.2f}$")
        lines.append("        " + " & ".join([code, *cells]) + r" \\")
    section = args.section.replace("_", " ")
    lines.extend([
        r"        \hline",
        r"    \end{tabular}",
        f"    \\caption{{Mean $\\pm$ 95\\% confidence interval half-width for "
        f"the {section}, {args.analysis_start}--{args.analysis_end} s "
        f"({SCENARIO_LABELS[scenario].lower()}).}}",
        r"    \label{tab:stochastic_reliability}",
        r"\end{table}",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def hgv_effects(statistics):
    rows = []
    for scenario in SCENARIOS:
        #Compare vehicle mixes only when demand and restrictions are identical.
        for demand, cars, mixed in (("baseline", "A1", "B1"), ("peak", "A2", "B2")):
            for metric in METRICS:
                a, b = statistics[cars, scenario, metric], statistics[mixed, scenario, metric]
                #express the difference relative to the cars only mean
                change = (b["mean"] - a["mean"]) / a["mean"] * 100 if a["mean"] else None
                rows.append({
                    "scenario": scenario, "demand": demand, "metric": metric,
                    "cars_mean": a["mean"], "mixed_mean": b["mean"],
                    "change_percent": change,
                    "cars_standard_deviation": a["standard_deviation"],
                    "mixed_standard_deviation": b["standard_deviation"],
                })
    return rows


def recovery_statistics(args):
    #Select one physical lane closure per replication.
    individual = []
    summary = []
    for code in CONFIG_LABELS:
        raw = read_csv(args.output_dir / "raw" / code / "events.csv")
        events = [row for row in raw if row["scenario"] == "roadworks" and row["rule"] == "block"]
        for row in events:
            individual.append({
                "configuration": code, "seed": int(row["seed"]),
                "max_upstream_queue_m": float(row["max_event_queue_extent_m"]),
                "recovery_seconds": int(row["recovery_after_reopen_s"])
                if row["recovery_after_reopen_s"] else None,
            })
        #include only observed recovery times; a blank value is censored
        observed = [float(row["recovery_after_reopen_s"]) for row in events
                    if row["recovery_after_reopen_s"]]
        queues = [float(row["max_event_queue_extent_m"]) for row in events]
        #Summarise the maximum queue across the independent replications.
        _, queue_mean, queue_sd, queue_half, _ = interval(queues)
        summary.append({
            "configuration": code, "n": len(events), "mean_peak_queue_m": queue_mean,
            "queue_sd_m": queue_sd, "queue_ci95_half_width_m": queue_half,
            "recovered": len(observed), "not_observed_by_end": len(events) - len(observed),
            "mean_recovery_seconds_among_recovered": mean(observed) if observed else None,
            "recovery_sd_seconds_among_recovered": stdev(observed) if len(observed) > 1 else None,
            "recovery_ci95_half_width_seconds_among_recovered":
                interval(observed)[3] if len(observed) > 1 else None,
        })
    return individual, summary


def traffic_figure(time_series, args, configurations):
    #plot the temporal response while keeping vehicle composition fixed
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 8.5), sharex=True)
    fig.subplots_adjust(left=0.115, right=0.96, top=0.79, bottom=0.09, hspace=0.35)
    colors = ("#176B8C", "#B24A35")
    #Use separate line styles for motorway conditions and colours for demands.
    styles = {"baseline": (0, (1, 2)), "speed-only": (0, (6, 3)), "roadworks": "-"}
    codes = ("A1", "A2") if args.figure_mix == "cars" else ("B1", "B2")

    for axis, metric in zip(axes, METRICS):
        #highlight the closure period in minutes on all time series panels
        axis.axvspan(600 / 60, 1050 / 60, color="#E9E2D8", alpha=0.7, linewidth=0)
        for code, color in zip(codes, colors):
            for scenario in SCENARIOS:
                #Average each matching time interval over the available seeds.
                points = sorted((time, mean(values)) for (c, s, time, m), values in time_series.items()
                                if c == code and s == scenario and m == metric and values)
                if points:
                    times, y = zip(*points)
                    axis.plot(times, y, color=color, linestyle=styles[scenario], linewidth=1.6)
        title, unit = METRIC_LABELS[metric]
        axis.set_title(title, loc="left", fontweight="bold", fontsize=11)
        axis.set_ylabel(unit)
        axis.set_xlim(0, 30)
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)

    labels = [
        Line2D([0], [0], color=color, lw=2, label=f"{configurations[code][0]:g} veh/h")
        for code, color in zip(codes, colors)
    ]
    styles_legend = [
        Line2D([0], [0], color="#425063", linestyle=style, lw=1.8, label=SCENARIO_LABELS[scenario])
        for scenario, style in styles.items()
    ]
    fig.legend(handles=labels + [Patch(facecolor="#E9E2D8", label="Closure interval")] + styles_legend,
               loc="upper left", bbox_to_anchor=(0.115, 0.905), ncol=3,
               frameon=False, fontsize=9)
    fig.suptitle("Traffic performance under different demands", x=0.115, ha="left",
                 fontsize=19, fontweight="bold")
    fig.text(0.115, 0.925, f"{args.section.replace('_', ' ').capitalize()} | "
             f"{'Cars only' if args.figure_mix == 'cars' else 'Mixed vehicles'} | Mean across replications",
             fontsize=10, color="#425063")
    axes[-1].set_xlabel("Simulation time (min)")
    fig.savefig(args.output_dir / "traffic_timeseries.pdf")
    plt.close(fig)


def hgv_figure(statistics, args):
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.2))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.65, bottom=0.17, wspace=0.42)
    positions = (0, 1)
    #position adjacent bars without changing the demand grouping
    width = 0.33
    for axis, metric in zip(axes, METRICS):
        for codes, displacement, color, label in (
            (("A1", "A2"), -width / 2, "#176B8C", "Cars only"),
            (("B1", "B2"), width / 2, "#B24A35", "Mixed vehicles"),
        ):
            #use the selected restriction scenario for the HGV comparison
            rows = [statistics[code, args.report_scenario, metric] for code in codes]
            axis.bar([x + displacement for x in positions], [row["mean"] for row in rows],
                     width=width, color=color, yerr=[row["ci95_half_width"] for row in rows],
                     capsize=3, error_kw={"elinewidth": 1.0}, label=label)
        title, unit = METRIC_LABELS[metric]
        axis.set_title(title, fontweight="bold", fontsize=11, loc="left")
        axis.set_ylabel(unit)
        axis.set_xticks(positions, ("Baseline", "Peak"))
        axis.set_ylim(0)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    fig.suptitle("Impact of HGV inclusion", fontsize=19, fontweight="bold", x=0.08, ha="left")
    fig.text(0.08, 0.865, f"{SCENARIO_LABELS[args.report_scenario]} | "
             f"{args.analysis_start}–{args.analysis_end} s | Mean ± 95% CI", color="#425063")
    fig.legend(handles=[Patch(facecolor="#176B8C", label="Cars only"),
                        Patch(facecolor="#B24A35", label="Mixed vehicles")],
               loc="upper left", bbox_to_anchor=(0.08, 0.815), ncol=2, frameon=False)
    fig.savefig(args.output_dir / "hgv_impact.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Run the four motorway configurations and calculate replication statistics."
    )
    parser.add_argument("--runs", type=int, default=30, help="Independent seeds per configuration.")
    parser.add_argument("--seed", type=int, default=42, help="First seed in the fixed sample.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "statistical")
    parser.add_argument("--section", choices=("upstream", "work_zone", "downstream", "whole_motorway"),
                        default="work_zone")
    parser.add_argument("--analysis-start", type=int, default=600)
    parser.add_argument("--analysis-end", type=int, default=1050)
    parser.add_argument("--report-scenario", choices=SCENARIOS, default="roadworks")
    parser.add_argument("--figure-mix", choices=("cars", "mixed"), default="cars")
    parser.add_argument("--analyse-only", action="store_true", help="Reuse existing raw simulation CSVs.")
    parser.add_argument("--workers", type=int, default=4, help="Configurations to run in parallel.")
    args = parser.parse_args()
    if args.runs < 2 or args.workers < 1 or not 0 <= args.analysis_start < args.analysis_end <= 1800:
        parser.error("Use at least two runs, a positive worker count, and a valid analysis window.")

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configurations = measured_configurations()
    for code, (demand, fraction) in configurations.items():
        print(f"{code}: {CONFIG_LABELS[code]}, {demand:g} veh/h, HGV proxy {fraction:.2%}", flush=True)

    #reuse existing raw measurements when only the statistics need updating
    if not args.analyse_only:
        #Run the independent configuration processes concurrently.
        with ThreadPoolExecutor(max_workers=min(args.workers, len(configurations))) as executor:
            futures = [executor.submit(run_configuration, code, parameters, args)
                       for code, parameters in configurations.items()]
            for future in futures:
                print(f"Completed {future.result()}", flush=True)

    runs, time_series = load_measurements(args)
    statistics = summarise(runs)
    #record the actual calibrated values, seed range and analysis window for reproducibility
    write_csv(args.output_dir / "experiment_configurations.csv", [
        {"configuration": code, "description": CONFIG_LABELS[code],
         "demand_veh_per_h": demand, "hgv_fraction": fraction,
         "replications": len({seed for c, _, seed in runs if c == code}),
         "first_seed": min(seed for c, _, seed in runs if c == code),
         "last_seed": max(seed for c, _, seed in runs if c == code),
         "analysis_section": args.section, "analysis_start_s": args.analysis_start,
         "analysis_end_s": args.analysis_end, "report_scenario": args.report_scenario}
        for code, (demand, fraction) in configurations.items()
    ])
    #retain each seed's aggregate metrics for later paired analysis
    write_csv(args.output_dir / "replicate_metrics.csv", [
        {"configuration": code, "scenario": scenario, "seed": seed, **values}
        for (code, scenario, seed), values in sorted(runs.items())
    ])
    write_csv(args.output_dir / "statistics.csv", list(statistics.values()))
    write_csv(args.output_dir / "hgv_effects.csv", hgv_effects(statistics))
    individual, recovery = recovery_statistics(args)
    write_csv(args.output_dir / "replicate_recovery.csv", individual)
    write_csv(args.output_dir / "queue_recovery.csv", recovery)
    write_latex_table(args.output_dir / "statistical_reliability.tex",
                      statistics, args.report_scenario, args)
    traffic_figure(time_series, args, configurations)
    hgv_figure(statistics, args)

    #Report precision failures for metrics where the relative interval is defined.
    failures = [row for row in statistics.values()
                if row["relative_half_width_percent"] is not None and not row["meets_5_percent_target"]]
    evaluable = sum(row["relative_half_width_percent"] is not None for row in statistics.values())
    print(f"5% relative CI half-width: {evaluable - len(failures)}/{evaluable} "
          "non-zero metric/configuration/scenario means meet the target.")
    for row in failures:
        print(f"  {row['configuration']} / {row['scenario']} / {row['metric']}: "
              f"{row['relative_half_width_percent']:.2f}% at n={row['n']}")
    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
