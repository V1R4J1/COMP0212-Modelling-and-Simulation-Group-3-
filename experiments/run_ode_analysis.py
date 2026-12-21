"""Compare the ODE model with the stochastic model (cars only) and test its parameters.

Run:  python3 -m experiments.run_ode_analysis
Plot: python3 -m visualisation.plot_ode_results

Demand is constant in every run. Averages cover the lane closure, 600 to 1050 s.
"""

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.run_statistical_analysis import interval, measured_configurations
from models import nagel_schreckenberg as nasch
from models import ode_model as ode


ROOT = Path(__file__).resolve().parents[1]
STATISTICS = ROOT / "results" / "statistical"

CLOSURE_START_S = 600
CLOSURE_END_S = 1050
SEEDS = range(42, 72)
SCENARIOS = ("baseline", "speed-only", "roadworks")
METRICS = ("speed", "flow", "density")
COLUMNS = {
    "speed": "mean_speed_km_per_h",
    "flow": "flow_veh_per_h",
    "density": "density_veh_per_km",
}

# Extra demands (veh/h) for the sweep, on top of the measured baseline and peak
NASCH_DEMANDS = (2500, 3000, 3500, 4500, 5000, 5500)
ODE_DEMANDS = range(2000, 5501, 100)

# Fitted or assumed ODE parameters, and the factors they are scaled by
PARAMETERS = {
    "WAVE_SPEED": ode.WAVE_SPEED,
    "LANE_CHANGE_S": ode.LANE_CHANGE_S,
    "MERGE_BIAS": ode.MERGE_BIAS,
    "KEEP_LEFT_BIAS": ode.KEEP_LEFT_BIAS,
    "QUEUE_RELEASE_S": ode.QUEUE_RELEASE_S,
}
FACTORS = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)

# Shorter reporting sections, used to see how speed changes along the road
PROFILE_EDGES = tuple(range(0, ode.ROAD_END_M + 1, 50))
PROFILE_NAMES = tuple(str(start) for start in PROFILE_EDGES[:-1])


def section_rows(rows, section):
    return [row for row in rows if row["section"] == section and row["lane"] == "all_lanes"]


def closure_average(rows, section):
    """Mean speed, flow and density of a section while the lane is closed."""
    windows = [row for row in section_rows(rows, section)
               if CLOSURE_START_S <= row["window_start_s"] < CLOSURE_END_S]
    total_density = sum(row["density_veh_per_km"] for row in windows)
    # Weight speed by density so that busier windows count for more
    speed = sum(row["density_veh_per_km"] * row["mean_speed_km_per_h"] for row in windows) / total_density
    crossings = sum(row["crossings"] for row in windows)
    return {
        "speed": speed,
        "flow": crossings * 3600 / (CLOSURE_END_S - CLOSURE_START_S),
        "density": total_density / len(windows),
    }


def summarise(rows):
    """Closure averages, and the work zone time series they come from."""
    averages = closure_average(rows, "work_zone")
    averages["upstream_speed"] = closure_average(rows, "upstream")["speed"]
    return averages, section_rows(rows, "work_zone")


def run_nasch(job):
    demand, seed = job
    settings = nasch.Settings(base_demand_vph=demand, peak_demand_vph=demand)
    rows, _, _, _ = nasch.simulate("roadworks", settings, seed)
    return summarise(rows)


def run_ode(job):
    scenario, demand, changes = job
    # Workers are reused, so set every parameter and not just the changed one
    for name, value in {**PARAMETERS, **changes}.items():
        setattr(ode, name, value)
    settings = ode.Settings(base_demand_vph=demand, peak_demand_vph=demand)
    rows, _, _, _ = ode.simulate(scenario, settings)
    return summarise(rows)


def run_profile(job):
    """Mean speed in each 50 m of road while the lane is closed. A seed of None runs the ODE."""
    demand, seed = job
    model = ode if seed is None else nasch
    original = model.SECTION_EDGES, model.SECTION_NAMES
    model.SECTION_EDGES, model.SECTION_NAMES = PROFILE_EDGES, PROFILE_NAMES
    settings = model.Settings(base_demand_vph=demand, peak_demand_vph=demand)
    if model is ode:
        rows, _, _, _ = ode.simulate("roadworks", settings)
    else:
        rows, _, _, _ = nasch.simulate("roadworks", settings, seed)
    model.SECTION_EDGES, model.SECTION_NAMES = original
    return [closure_average(rows, name)["speed"] for name in PROFILE_NAMES]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path.name}")


def check_runs(nasch_runs, demands):
    """Make sure the stochastic runs match the ones in results/statistical."""
    for row in read_csv(STATISTICS / "replicate_metrics.csv"):
        if row["configuration"] not in demands or row["scenario"] != "roadworks":
            continue
        averages, _ = nasch_runs[demands[row["configuration"]], int(row["seed"])]
        for metric in METRICS:
            if not math.isclose(averages[metric], float(row[metric]), rel_tol=1e-9):
                raise ValueError(f"{row['configuration']} seed {row['seed']}: {metric} does not match")


def compare_scenarios(ode_runs):
    """ODE averages next to the stored stochastic means."""
    stored = {(row["configuration"], row["scenario"], row["metric"]): row
              for row in read_csv(STATISTICS / "statistics.csv")}
    rows = []
    for (code, scenario), (averages, _) in ode_runs.items():
        for metric in METRICS:
            nasch_row = stored[code, scenario, metric]
            nasch_mean = float(nasch_row["mean"])
            rows.append({
                "configuration": code, "scenario": scenario, "metric": metric,
                "ode": averages[metric], "nasch_mean": nasch_mean,
                "nasch_ci95_half_width": float(nasch_row["ci95_half_width"]),
                "difference_percent": (averages[metric] / nasch_mean - 1) * 100,
            })
    return rows


def closure_timeseries(ode_runs, nasch_runs, demands):
    """Both models in every 30 s window of the roadworks scenario."""
    rows = []
    for code, demand in demands.items():
        _, ode_windows = ode_runs[code, "roadworks"]
        for i, window in enumerate(ode_windows):
            for metric, column in COLUMNS.items():
                sample = [nasch_runs[demand, seed][1][i][column] for seed in SEEDS]
                # No speed is recorded until vehicles reach the work zone
                if window[column] is None or None in sample:
                    continue
                _, mean, _, half, _ = interval(sample)
                rows.append({
                    "configuration": code, "metric": metric,
                    "time_min": (window["window_start_s"] + window["window_end_s"]) / 120,
                    "ode": window[column], "nasch_mean": mean,
                    "nasch_lower": mean - half, "nasch_upper": mean + half,
                })
    return rows


def speed_profile(pool, demands):
    """Speed along the road in both models during the closure."""
    rows = []
    for code, demand in demands.items():
        ode_speeds, *nasch_speeds = pool.map(run_profile, [(demand, seed) for seed in (None, *SEEDS)])
        for i, start in enumerate(PROFILE_EDGES[:-1]):
            _, mean, _, half, _ = interval([speeds[i] for speeds in nasch_speeds])
            rows.append({
                "configuration": code, "section_start_m": start, "ode": ode_speeds[i],
                "nasch_mean": mean, "nasch_lower": mean - half, "nasch_upper": mean + half,
            })
    return rows


def lane_density(demand, step_s=10):
    """Density (veh/km) in every ODE cell during the roadworks scenario."""
    settings = ode.Settings(base_demand_vph=demand, peak_demand_vph=demand)
    event, = ode.scenario_events("roadworks", settings, closed_lane=0)
    model = ode.Model()
    times, states = model.integrate(event.rules, settings, rtol=1e-6, atol=1e-8)
    rows = []
    for t, y in zip(times[::step_s], states[::step_s]):
        density = model.counts(y) / model.cell_m * 1000
        for cell, (left, middle, right) in enumerate(density):
            rows.append({
                "time_s": round(t), "cell_start_m": cell * model.cell_m,
                "left": round(left, 3), "middle": round(middle, 3), "right": round(right, 3),
            })
    return rows


def demand_sweep(pool, nasch_runs, nasch_demands, ode_demands):
    """Closure averages of both models as demand increases."""
    rows = []
    ode_runs = pool.map(run_ode, [("roadworks", demand, {}) for demand in ode_demands])
    for demand, (averages, _) in zip(ode_demands, ode_runs):
        for metric, value in averages.items():
            rows.append({"model": "ode", "demand": demand, "metric": metric,
                         "mean": value, "ci95_half_width": 0.0})
    for demand in nasch_demands:
        for metric in (*METRICS, "upstream_speed"):
            _, mean, _, half, _ = interval([nasch_runs[demand, seed][0][metric] for seed in SEEDS])
            rows.append({"model": "nasch", "demand": demand, "metric": metric,
                         "mean": mean, "ci95_half_width": half})
    return rows


def sensitivity(pool, demand, reference):
    """Change one ODE parameter at a time and compare with the reference run."""
    cases = [(name, factor) for name in PARAMETERS for factor in FACTORS]
    jobs = [("roadworks", demand, {name: PARAMETERS[name] * factor}) for name, factor in cases]
    rows = []
    for (name, factor), (averages, _) in zip(cases, pool.map(run_ode, jobs)):
        for metric, value in averages.items():
            rows.append({
                "parameter": name, "multiplier": factor, "value": PARAMETERS[name] * factor,
                "metric": metric, "result": value,
                "change_percent": (value / reference[metric] - 1) * 100,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Compare the ODE model with the stochastic model.")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "ode_analysis")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    # A1 and A2 are the cars only configurations
    configurations = measured_configurations()
    demands = {code: configurations[code][0] for code in ("A1", "A2")}
    nasch_demands = sorted({*demands.values(), *NASCH_DEMANDS})
    ode_demands = sorted({*demands.values(), *ODE_DEMANDS})

    with ProcessPoolExecutor() as pool:
        jobs = [(demand, seed) for demand in nasch_demands for seed in SEEDS]
        print(f"Running {len(jobs)} stochastic simulations")
        nasch_runs = dict(zip(jobs, pool.map(run_nasch, jobs)))
        check_runs(nasch_runs, demands)

        cases = [(code, scenario) for code in demands for scenario in SCENARIOS]
        jobs = [(scenario, demands[code], {}) for code, scenario in cases]
        ode_runs = dict(zip(cases, pool.map(run_ode, jobs)))

        comparison = compare_scenarios(ode_runs)
        write_csv(args.output / "ode_vs_nasch.csv", comparison)
        write_csv(args.output / "closure_timeseries.csv", closure_timeseries(ode_runs, nasch_runs, demands))
        write_csv(args.output / "speed_profile.csv", speed_profile(pool, demands))
        write_csv(args.output / "lane_density.csv", lane_density(demands["A2"]))
        write_csv(args.output / "demand_sweep.csv", demand_sweep(pool, nasch_runs, nasch_demands, ode_demands))
        reference, _ = ode_runs["A2", "roadworks"]
        write_csv(args.output / "ode_sensitivity.csv", sensitivity(pool, demands["A2"], reference))

    for row in comparison:
        print(f"{row['configuration']} {row['scenario']:10} {row['metric']:7} ODE {row['ode']:7.1f}, "
              f"stochastic {row['nasch_mean']:7.1f} ({row['difference_percent']:+.1f}%)")


if __name__ == "__main__":
    main()
