"""Extract NaSch demand and long-vehicle parameters from M1 MIDAS data.

Run with Python 3 (standard library only):
    python3 extract_m1_parameters.py

Keep the raw or extracted MIDAS CSV alongside the script, in the repository
root, or in its data/ directory. You can also pass a specific CSV path.

Source: Highways England, M1 junction 37 traffic flow, 08 February 2017.
Dataset: https://datamillnorth.org/dataset/m1-junction-37-traffic-flow-e7y8k
Contains Highways England data © Crown copyright (UK Open Government Licence).

The default site is M1/4771A. The selected 30-minute windows represent
midday demand (12:00–12:30) and morning peak demand (07:00–07:30).
Category 4 records vehicles longer than 11.6 m. Its share of traffic in
both windows combined is used as a long-vehicle proxy for the model's
HGV fraction. The detector's length bands do not specify vehicle classes.
"""

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path


SOURCE_URL = "https://datamillnorth.org/dataset/m1-junction-37-traffic-flow-e7y8k"
ATTRIBUTION = "Contains Highways England data © Crown copyright"
RAW_CSV = "10080217.tcd.csv"
CLEAN_CSV = "m1_4771a_2017-02-08.csv"


def repository_csv():
    """Find the bundled dataset relative to this script, independent of cwd."""
    script_dir = Path(__file__).resolve().parent
    repo_root = next(
        (directory for directory in (script_dir, *script_dir.parents)
         if (directory / ".git").exists()),
        script_dir,
    )
    directories = (script_dir, script_dir / "data", repo_root, repo_root / "data")
    for filename in (RAW_CSV, CLEAN_CSV):
        for directory in directories:
            candidate = directory / filename
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        f"Could not find {RAW_CSV} or {CLEAN_CSV} next to the script, "
        "in the repository root, or in its data/ directory."
    )


def extract_site(source, site_id, date):
    """Select one three-lane detector/day and retain its minute-level readings."""
    extracted = []
    with source.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["Geographic Address"] != site_id:
                continue
            row_date = datetime.strptime(row["Date"], "%d/%m/%y").date().isoformat()
            if row_date != date:
                continue
            if int(row["Number of Lanes"]) != 3:
                raise ValueError(f"{site_id} does not have three lanes at {row['Time']}.")

            lane_counts = [int(row[f"Flow(Lane {i})"]) for i in range(1, 4)]
            category_counts = [int(row[f"Flow(Category {i})"]) for i in range(1, 5)]
            lane_speeds = [int(row[f"Speed(Lane {i})"]) for i in range(1, 4)]
            total = sum(lane_counts)

            # Both independent breakdowns must agree on the recorded count.
            if min(lane_counts + category_counts) < 0 or total != sum(category_counts):
                raise ValueError(f"Invalid or inconsistent traffic counts at {row['Time']}.")

            valid_speeds = [
                (count, speed)
                for count, speed in zip(lane_counts, lane_speeds)
                if count > 0 and speed > 0
            ]
            speed_count = sum(count for count, _ in valid_speeds)
            weighted_speed = sum(count * speed for count, speed in valid_speeds)

            record = {
                "site_id": site_id,
                "date": date,
                "time": row["Time"],
                "interval_seconds": 60,
                "lanes": 3,
                "vehicles_total": total,
                "flow_veh_per_h": total * 60,
                "vehicle_weighted_detector_speed_km_per_h": (
                    round(weighted_speed / speed_count, 3) if speed_count else ""
                ),
                "speed_sample_vehicles": speed_count,
            }
            for i, count in enumerate(category_counts, start=1):
                record[f"length_category_{i}_vehicles"] = count

            for i, (count, speed) in enumerate(zip(lane_counts, lane_speeds), start=1):
                occupancy = int(row[f"Occupancy(Lane {i})"])
                headway = int(row[f"Headway(Lane {i})"])
                record[f"lane_{i}_vehicles"] = count
                record[f"lane_{i}_mean_speed_km_per_h"] = speed if count > 0 and speed > 0 else ""
                record[f"lane_{i}_occupancy_percent"] = occupancy if occupancy >= 0 else ""
                record[f"lane_{i}_mean_headway_s"] = headway / 10 if headway > 0 else ""

            record["source_url"] = SOURCE_URL
            record["attribution"] = ATTRIBUTION
            extracted.append(record)

    if not extracted:
        raise ValueError(f"No readings for {site_id} on {date} in {source}.")
    if len({record["time"] for record in extracted}) != len(extracted):
        raise ValueError("The selected site/day has duplicate minute records.")
    return sorted(extracted, key=lambda record: record["time"])


def load_records(source, site_id, date):
    """Accept the original MIDAS CSV or the previously extracted site CSV."""
    with source.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if "site_id" in (reader.fieldnames or []):
            records = []
            for row in reader:
                if row["site_id"] != site_id or row["date"] != date:
                    continue
                if int(row["lanes"]) != 3 or int(row["interval_seconds"]) != 60:
                    raise ValueError(f"Invalid lane count or interval at {row['time']}.")
                for key in ("vehicles_total", "length_category_4_vehicles"):
                    row[key] = int(row[key])
                if not 0 <= row["length_category_4_vehicles"] <= row["vehicles_total"]:
                    raise ValueError(f"Invalid vehicle counts at {row['time']}.")
                records.append(row)
            if not records:
                raise ValueError(f"No readings for {site_id} on {date} in {source}.")
            if len({record["time"] for record in records}) != len(records):
                raise ValueError("The selected site/day has duplicate minute records.")
            return sorted(records, key=lambda record: record["time"])

    return extract_site(source, site_id, date)


def window_totals(records, start, end):
    """Calculate an hourly flow rate from observed counts in a complete window."""
    start_time = datetime.strptime(start, "%H:%M")
    end_time = datetime.strptime(end, "%H:%M")
    minutes = int((end_time - start_time).total_seconds() / 60)
    if minutes <= 0:
        raise ValueError("Each time window must end after it starts on the same day.")

    expected = {
        (start_time + timedelta(minutes=i)).strftime("%H:%M")
        for i in range(minutes)
    }
    selected = [r for r in records if r["time"] in expected]
    if len(selected) != minutes:
        raise ValueError(f"Missing minute readings in {start}–{end}.")

    vehicles = sum(r["vehicles_total"] for r in selected)
    long_vehicles = sum(r["length_category_4_vehicles"] for r in selected)

    return vehicles, long_vehicles, vehicles * 60 / minutes


def write_clean_csv(output, records):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, help="Optional CSV path.")
    parser.add_argument("--site", default="M1/4771A")
    parser.add_argument("--date", default="2017-02-08", help="Observation date (YYYY-MM-DD).")
    parser.add_argument("--base-window", nargs=2, default=("12:00", "12:30"))
    parser.add_argument("--peak-window", nargs=2, default=("07:00", "07:30"))
    parser.add_argument("--output-csv", type=Path, help="Optionally export the selected site/day.")
    args = parser.parse_args()

    try:
        source = args.source if args.source is not None else repository_csv()
        records = load_records(source, args.site, args.date)
        base_count, base_long, base_demand = window_totals(records, *args.base_window)
        peak_count, peak_long, peak_demand = window_totals(records, *args.peak_window)

        # Pool the counts from both windows. Weighting by the number of
        # vehicles gives the share among vehicle passages in these windows.
        total_count = base_count + peak_count
        total_long = base_long + peak_long
        if not total_count:
            raise ValueError("No vehicles passed the detector in the selected windows.")
        hgv_fraction = total_long / total_count

        if args.output_csv:
            if args.output_csv.resolve() == source.resolve():
                raise ValueError("Choose a separate output path for the cleaned CSV.")
            write_clean_csv(args.output_csv, records)

    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    print(f"Dataset: {source.name}")
    print(f"Detector: {args.site}, {args.date}")
    print(f"Selected records: {len(records)}, vehicle passages: {sum(r['vehicles_total'] for r in records):,}")
    print(f"Base {args.base_window[0]}–{args.base_window[1]}: "
          f"{base_count} vehicles, {base_long} longer than 11.6 m")
    print(f"Peak {args.peak_window[0]}–{args.peak_window[1]}: "
          f"{peak_count} vehicles, {peak_long} longer than 11.6 m")
    print()
    print(f"base_demand_vph = {base_demand:g}")
    print(f"peak_demand_vph = {peak_demand:g}")
    print(f"hgv_fraction = {hgv_fraction:.5f}  # long-vehicle proxy")
    print(f"Long-vehicle share: {total_long}/{total_count} = {hgv_fraction:.2%}")
    print()
    print("To run the simulation:")
    print("python3 nagel_schreckenberg.py --scenario compare --runs 5 "
          f"--base-demand {base_demand:g} --peak-demand {peak_demand:g} "
          f"--hgv-fraction {hgv_fraction:.5f}")


if __name__ == "__main__":
    main()
