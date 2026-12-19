#One parameter sensitivity analysis using the B2 roadworks reference.
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path
from dataclasses import replace
import math
import os

from models.nagel_schreckenberg import Settings, simulate


#Store all parameter settings and the source of each replication with its metrics.
FIELDS = ("parameter", "value", "seed", "demand", "p", "gap_factor", "hgv_fraction",
          "speed", "flow", "queue", "recovery", "source")
METRICS = ("speed", "flow", "queue", "recovery")


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def reference_setup(results):
    configs = {row["configuration"]: row for row in read_rows(results / "experiment_configurations.csv")}
    #B2 is the reference and A2 provides the matched zero HGV setting.
    b2, a2 = configs["B2"], configs["A2"]
    demand = float(b2["demand_veh_per_h"])
    fraction = float(b2["hgv_fraction"])
    #recover the exact seed range from the completed statistical experiment
    seeds = list(range(int(b2["first_seed"]), int(b2["last_seed"]) + 1))
    assert len(seeds) == int(b2["replications"]) == 30
    #verify that the stored analysis corresponds to the lane closure interval
    assert (int(b2["analysis_start_s"]), int(b2["analysis_end_s"])) == (600, 1050)
    assert b2["analysis_section"] == a2["analysis_section"] == "work_zone"
    assert b2["report_scenario"] == a2["report_scenario"] == "roadworks"
    assert float(a2["demand_veh_per_h"]) == demand and float(a2["hgv_fraction"]) == 0
    #Check that A2 and B2 used the same measurement conditions.
    for field in ("first_seed", "last_seed", "replications", "analysis_start_s", "analysis_end_s"):
        assert b2[field] == a2[field]
    settings = Settings(base_demand_vph=demand, peak_demand_vph=demand,
                        hgv_fraction=fraction, slowdown_probability=0.2)
    return settings, seeds


def settings_for(reference, parameter, value):
    if parameter == "reference":
        return reference
    field = {"p": "slowdown_probability", "gap": "lane_change_gap_factor", "hgv": "hgv_fraction"}[parameter]
    #copy the reference settings with exactly one behavioural parameter changed
    return replace(reference, **{field: value})


def result_row(parameter, value, seed, settings, metrics, source):
    return {"parameter": parameter, "value": value, "seed": seed,
            "demand": settings.base_demand_vph, "p": settings.slowdown_probability,
            "gap_factor": settings.lane_change_gap_factor, "hgv_fraction": settings.hgv_fraction,
            **metrics, "source": source}


def simulate_one(job):
    parameter, value, seed, settings = job
    #Run the same left lane closure under every parameter setting.
    rows, _, events, _ = simulate("roadworks", settings, seed, 0)
    #retain the all lane measurements from the active closure interval only
    windows = [row for row in rows if row["section"] == "work_zone" and row["lane"] == "all_lanes"
               and row["window_start_s"] >= 600 and row["window_end_s"] <= 1050]
    #450 seconds must contain fifteen complete 30 second windows.
    assert len(windows) == 15
    vehicle_seconds = 0.0
    weighted_speed = 0.0
    for row in windows:
        seconds = row["window_end_s"] - row["window_start_s"]
        length = (row["section_end_m"] - row["section_start_m"]) / 1000
        #recover vehicle seconds to combine speeds across windows correctly
        weight = row["density_veh_per_km"] * length * seconds
        if row["mean_speed_km_per_h"] is not None:
            vehicle_seconds += weight
            weighted_speed += weight * row["mean_speed_km_per_h"]
    #Choose the physical closure rule rather than its speed or merge warning.
    event, = [row for row in events if row["rule"] == "block"]
    assert event["lane_reopen_s"] == 1050
    metrics = {"speed": weighted_speed / vehicle_seconds if vehicle_seconds else None,
               #convert work zone crossings during the 450 second closure to an hourly flow
               "flow": sum(row["crossings"] for row in windows) * 3600 / 450,
               "queue": event["max_event_queue_extent_m"],
               "recovery": event["recovery_after_reopen_s"]}
    return result_row(parameter, value, seed, settings, metrics, "new_simulation")


def reused_results(results, reference, seeds):
    data = {(row["configuration"], int(row["seed"])): row
            for row in read_rows(results / "replicate_metrics.csv") if row["scenario"] == "roadworks"}
    #join the queue and recovery measurements to the same configured seed
    recovery = {(row["configuration"], int(row["seed"])): row
                for row in read_rows(results / "replicate_recovery.csv")}
    reused = []
    #Reuse the reference and zero HGV runs instead of simulating them twice.
    for code, parameter, value in (("B2", "reference", 0.0), ("A2", "hgv", 0.0)):
        settings = settings_for(reference, parameter, value)
        for seed in seeds:
            metrics = data[code, seed]
            event = recovery[code, seed]
            values = {"speed": float(metrics["speed"]), "flow": float(metrics["flow"]),
                      "queue": float(event["max_upstream_queue_m"]),
                      "recovery": float(event["recovery_seconds"]) if event["recovery_seconds"] != "" else None}
            reused.append(result_row(parameter, value, seed, settings, values, f"existing_{code}"))
        #Verify the default gap reproduces the stored A2 or B2 result.
        expected = reused[-len(seeds)]
        observed = simulate_one((parameter, value, seeds[0], settings))
        for metric in METRICS:
            a, b = observed[metric], expected[metric]
            #an unavailable metric must remain unavailable in the verification run
            if a is None or b is None:
                assert a is b, (code, metric, a, b)
            else:
                assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8), (code, metric, a, b)
        print(f"Verified {code} at seed {seeds[0]}; reusing {len(seeds)} stored results", flush=True)
    return reused


def row_key(row):
    #Identify every run uniquely by experimental setting and seed.
    return row["parameter"], float(row["value"]), int(row["seed"])


def main():
    parser = argparse.ArgumentParser(
        description="Vary one behavioural parameter at a time in the B2 lane closure experiment."
    )
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "statistical")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "sensitivity")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    reference, seeds = reference_setup(args.results)
    #exclude the shared reference and the existing A2 setting from new runs
    settings = [("p", x) for x in (0.0, 0.1, 0.3, 0.4)] + [
        ("gap", x) for x in (0.5, 0.75, 1.25, 1.5)] + [("hgv", x) for x in (0.03, 0.10, 0.15)]
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "sensitivity_replications.csv"
    #require an explicit resume request before appending to an existing result file
    if path.exists() and not args.resume:
        parser.error(f"{path} already exists; use --resume or choose a new output directory")
    existing = {row_key(row) for row in read_rows(path)} if path.exists() else set()
    reused = reused_results(args.results, reference, seeds)
    #construct the complete set of expected replication records
    expected = {row_key(row) for row in reused} | {
        (parameter, value, seed) for parameter, value in settings for seed in seeds}
    if not existing <= expected:
        raise ValueError("Checkpoint contains unexpected configurations or seeds")
    #Save each completed run immediately so an interrupted experiment can resume.
    with path.open("a" if path.exists() else "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if not existing:
            writer.writeheader()
        for row in reused:
            key = row_key(row)
            if key not in existing:
                writer.writerow(row)
                existing.add(key)
        file.flush()
        #submit only the missing parameter and seed combinations
        jobs = [(parameter, value, seed, settings_for(reference, parameter, value))
                for parameter, value in settings for seed in seeds
                if (parameter, value, seed) not in existing]
        print(f"Running {len(jobs)} new simulations using {args.workers} workers", flush=True)
        #Distribute independent simulations across CPU processes.
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(simulate_one, job) for job in jobs]
            #save each completed result as soon as its worker finishes
            for count, future in enumerate(as_completed(futures), 1):
                row = future.result()
                writer.writerow(row)
                file.flush()
                if count % 15 == 0 or count == len(jobs):
                    print(f"Completed {count}/{len(jobs)} new simulations", flush=True)
    final = read_rows(path)
    #verify that every expected replication is present exactly once
    assert len(final) == len(expected) == 390 and {row_key(row) for row in final} == expected
    print(f"All 390 replication records saved in {path}", flush=True)


if __name__ == "__main__":
    main()
