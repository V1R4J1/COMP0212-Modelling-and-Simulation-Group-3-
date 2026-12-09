"""Three-lane stochastic motorway simulation. Python 3.10+, standard library only.

Run: python3 nagel_schreckenberg.py --scenario compare --runs 5
Geometry and speeds are expressed in metres and mph at the inputs. The
automaton advances in 1 m cells and 1 s steps. Positions mark vehicle fronts.
Scenario times, flow rates, and driver settings are illustrative.

Edit the section boundaries at the top and roadworks() or incident() to change
the geometry or event schedule.
Queue extent is a proxy based on connected slow vehicles upstream of a
reference point. It is bounded by the road length. The entrance queue is
reported separately. Recovery requires 30 consecutive queue-free seconds.
"""

import argparse
from bisect import bisect_left, bisect_right
from collections import deque
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import random


MPH_TO_MPS = 0.44704
LANES = ("left", "middle", "right")
DURATION_S = 1800
WINDOW_S = 30
ROAD_END_M = 3000
WORK_START_M = 1400
WORK_END_M = 1700

# Positions of the start and end of each reporting section.
SECTION_EDGES = (0, WORK_START_M, WORK_END_M, ROAD_END_M)
SECTION_NAMES = ("upstream", "work_zone", "downstream")


@dataclass(frozen=True)
class VehicleType:
    length_m: int
    max_mph: int
    rightmost_lane: int


CAR = VehicleType(length_m=5, max_mph=70, rightmost_lane=2)
HGV = VehicleType(length_m=16, max_mph=60, rightmost_lane=1)


@dataclass
class Vehicle:
    id: int
    lane: int
    front: int
    speed: int
    kind: VehicleType = CAR

    @property
    def rear(self):
        return self.front - self.kind.length_m + 1


@dataclass(frozen=True)
class RoadRule:
    start_s: int
    end_s: int
    start_m: int
    end_m: int
    action: str
    lane: int | None = None
    value: float | None = None

    def active(self, time_s):
        return self.start_s <= time_s < self.end_s


@dataclass(frozen=True)
class Event:
    name: str
    start_s: int
    clear_s: int
    reopen_s: int
    bottleneck_m: int
    rules: tuple[RoadRule, ...]


@dataclass(frozen=True)
class Settings:
    duration_s: int = DURATION_S
    window_s: int = WINDOW_S
    base_demand_vph: float = 2500
    peak_demand_vph: float = 4200
    slowdown_probability: float = 0.20
    hgv_fraction: float = 0.0
    incident_rate_per_hour: float = 0.0
    roadworks_limit_mph: float = 50

    # m/s gained or lost in a 1 s update, expressed as integers on this grid.
    acceleration: int = 2
    random_slowdown: int = 1
    queue_speed_mph: float = 10
    queue_gap_m: int = 100
    recovery_hold_s: int = 30

    def demand_at(self, t):
        return self.peak_demand_vph if 360 <= t < 1200 else self.base_demand_vph


def roadworks(close_lane, lane=0, speed_mph=50):
    """Change these example rules to match the location and signs you model."""
    rules = [RoadRule(540, 1100, 1100, 1900, "posted_limit", value=speed_mph)]
    if close_lane:
        rules.extend([
            RoadRule(540, 1050, 1100, WORK_START_M, "merge", lane),
            RoadRule(600, 1050, WORK_START_M, WORK_END_M, "block", lane),
        ])
    name = "roadworks" if close_lane else "reduced_speed"
    return Event(name, 600 if close_lane else 540, 1050 if close_lane else 1100,
                 1050 if close_lane else 1100, WORK_START_M, tuple(rules))


def incident(start, duration, lane, name="collision"):
    """A local obstacle is followed by a warning, signed closure, and release."""
    detect = start + 15
    clear = start + duration
    reopen = clear + 15
    x = WORK_START_M
    rules = (
        RoadRule(start, clear, x, x + 10, "block", lane),
        RoadRule(detect, reopen, x - 120, x + 100, "block", lane),
        RoadRule(detect, reopen, x - 400, x - 120, "merge", lane),
        RoadRule(detect, reopen + 30, x - 400, x + 200, "posted_limit", value=40),
    )
    return Event(name, start, clear, reopen, x - 120, rules)


def scenario_events(scenario, settings, seed, closed_lane):
    if scenario == "baseline":
        return []
    if scenario in ("speed-only", "roadworks"):
        return [roadworks(scenario == "roadworks", closed_lane, settings.roadworks_limit_mph)]
    if scenario == "incident":
        return [incident(600, 180, closed_lane)]
    if scenario == "weather":
        rules = (
            RoadRule(540, 1050, 950, 2050, "desired_speed", value=55),
            RoadRule(540, 1050, 950, 2050, "gap_factor", value=1.5),
        )
        return [Event("wet_weather", 540, 1050, 1050, WORK_START_M, rules)]

    rng = random.Random(f"{seed}:incidents")
    events = []
    if settings.incident_rate_per_hour > 0:
        rate_per_second = settings.incident_rate_per_hour / 3600
        time = rng.expovariate(rate_per_second)
        while time < settings.duration_s:
            events.append(incident(
                int(time), rng.randint(90, 240), rng.randrange(len(LANES)),
                rng.choice(("collision", "breakdown", "debris")),
            ))
            time += rng.expovariate(rate_per_second)
    return events


@dataclass
class RoadState:
    blocks: list
    merge_zones: list
    speed_zones: list
    gap_zones: list

    @classmethod
    def at(cls, rules, time_s):
        state = cls([[] for _ in LANES], [[] for _ in LANES], [], [])
        for rule in rules:
            if not rule.active(time_s):
                continue
            if rule.action == "block":
                state.blocks[rule.lane].append((rule.start_m, rule.end_m))
            elif rule.action == "merge":
                state.merge_zones[rule.lane].append((rule.start_m, rule.end_m))
            elif rule.action == "gap_factor":
                state.gap_zones.append(rule)
            else:
                state.speed_zones.append(rule)
        return state

    def overlaps_block(self, lane, rear, front):
        return any(rear < end and front >= start for start, end in self.blocks[lane])

    def needs_merge(self, car):
        warned = any(a <= car.front < b for a, b in self.merge_zones[car.lane])
        visible_block = any(
            car.rear < end and car.front >= start - 100
            for start, end in self.blocks[car.lane]
        )
        return warned or visible_block

    def front_gap(self, lane, front, leader):
        gap = ROAD_END_M if leader is None else leader.rear - front - 1
        for start, _ in self.blocks[lane]:
            # A vehicle already inside when a restriction begins can clear it.
            if front < start:
                gap = min(gap, start - front - 1)
        return gap

    def speed_cap(self, car, proposed_speed, lane):
        cap = math.floor(car.kind.max_mph * MPH_TO_MPS)
        for rule in self.speed_zones:
            if rule.lane is None or rule.lane == lane:
                if car.front < rule.end_m and car.front + proposed_speed >= rule.start_m:
                    cap = min(cap, math.floor(rule.value * MPH_TO_MPS))
        return cap

    def gap_factor(self, front):
        return max((rule.value for rule in self.gap_zones
                    if rule.start_m <= front < rule.end_m), default=1.0)

    def reported_speed(self, lane, position):
        return min((rule.value for rule in self.speed_zones
                    if rule.action == "posted_limit"
                    and rule.lane in (None, lane)
                    and rule.start_m <= position < rule.end_m), default=70)


def lane_snapshot(cars):
    lanes = [[] for _ in LANES]
    for car in cars:
        lanes[car.lane].append(car)
    for lane in lanes:
        lane.sort(key=lambda car: car.front)
    return lanes, [[car.front for car in lane] for lane in lanes]


def neighbours(lane, positions, front):
    i = bisect_right(positions, front)
    follower = lane[i - 1] if i else None
    leader = lane[i] if i < len(lane) else None
    return follower, leader


def safe_to_merge(car, target, follower, leader, road, urgent):
    if road.overlaps_block(target, car.rear, car.front):
        return False
    front_gap = road.front_gap(target, car.front, leader)
    # Urgent merges can occur at low speed. The longitudinal rule brakes the
    # merging vehicle if necessary. The following car still needs a clear gap.
    required_front = max(2 if urgent else car.speed, 1)
    if front_gap < required_front:
        return False
    if follower is not None:
        rear_gap = car.rear - follower.front - 1
        if rear_gap < max(1, math.ceil(follower.speed * road.gap_factor(follower.front))):
            return False
    return True


def change_lanes(cars, road, acceleration):
    lanes, positions = lane_snapshot(cars)
    proposals = []

    for car in cars:
        urgent = road.needs_merge(car)
        _, own_leader = neighbours(lanes[car.lane], positions[car.lane], car.front)
        own_gap = road.front_gap(car.lane, car.front, own_leader)
        current_cap = road.speed_cap(car, car.speed + acceleration, car.lane)
        for target in (car.lane - 1, car.lane + 1):
            if target < 0 or target > car.kind.rightmost_lane:
                continue
            follower, leader = neighbours(lanes[target], positions[target], car.front)
            target_gap = road.front_gap(target, car.front, leader)
            # Return left when the new lane still offers room to maintain speed.
            return_left = target < car.lane and target_gap >= min(
                own_gap, car.speed + acceleration, current_cap
            )
            overtake = target > car.lane and own_gap < current_cap and target_gap > own_gap + 3
            if (urgent or return_left or overtake) and safe_to_merge(
                car, target, follower, leader, road, urgent
            ):
                proposals.append((urgent, car, target))
                break

    # Prioritise approaching closures, then the downstream-most vehicle.
    proposals.sort(key=lambda item: (not item[0], -item[1].front, item[1].id))
    reservations = [[] for _ in LANES]
    accepted = []
    for urgent, car, target in proposals:
        reserved = reservations[target]
        i = bisect_right([other.front for other in reserved], car.front)
        follower = reserved[i - 1] if i else None
        leader = reserved[i] if i < len(reserved) else None
        if safe_to_merge(car, target, follower, leader, road, urgent):
            reserved.insert(i, car)
            accepted.append((car, target))
    for car, target in accepted:
        car.lane = target


def poisson_arrivals(mean, rng):
    """Count exponential inter-arrivals within one step in rate-scaled time."""
    count = 0
    waiting_time = rng.expovariate(1)
    while waiting_time < mean:
        count += 1
        waiting_time += rng.expovariate(1)
    return count


def admit_cars(cars, pending, road):
    lanes, _ = lane_snapshot(cars)
    for lane_id, lane in enumerate(lanes):
        if not pending:
            break
        vehicle_id, kind = pending[0]
        front = kind.length_m - 1
        if lane_id > kind.rightmost_lane or road.overlaps_block(lane_id, 0, front):
            continue
        leader = lane[0] if lane else None
        gap = road.front_gap(lane_id, front, leader)
        if gap < 2:
            continue
        car = Vehicle(vehicle_id, lane_id, front, 0, kind)
        incoming_cap = math.floor(kind.max_mph * MPH_TO_MPS)
        car.speed = min(road.speed_cap(car, incoming_cap, lane_id), gap)
        cars.append(car)
        pending.popleft()


def advance_cars(cars, road, settings, rng):
    """Yield (lane, old front, new front) for measurement after each update."""
    lanes, _ = lane_snapshot(cars)
    updates = []
    for lane_id, lane in enumerate(lanes):
        for i, car in enumerate(lane):
            # Nagel-Schreckenberg: accelerate, respect the gap, randomise, move.
            desired = car.speed + settings.acceleration
            speed = min(desired, road.speed_cap(car, desired, lane_id))
            leader = lane[i + 1] if i + 1 < len(lane) else None
            gap = road.front_gap(lane_id, car.front, leader)
            speed = min(speed, math.floor(gap / road.gap_factor(car.front)))
            if speed > 0 and rng.random() < settings.slowdown_probability:
                speed = max(0, speed - settings.random_slowdown)
            updates.append((car, speed))
    for car, speed in updates:
        old_front = car.front
        car.speed = speed
        car.front += speed
        yield car.lane, old_front, car.front


class Measurements:
    """Collect fixed-point crossings and section-wide density and speed."""

    def __init__(self):
        self.totals = [[[0, 0.0, 0] for _ in LANES] for _ in SECTION_NAMES]

    def add(self, lane, old, new):
        first = bisect_right(SECTION_EDGES, old) - 1
        distance = new - old
        for i in range(first, len(SECTION_NAMES)):
            start, end = SECTION_EDGES[i:i + 2]
            if start > new:
                break
            tally = self.totals[i][lane]
            if old < end <= new:
                tally[0] += 1
            if distance == 0:
                tally[1] += 1
                break
            in_section = max(0, min(new, end) - max(old, start))
            tally[1] += in_section / distance
            tally[2] += in_section

    def rows(self, scenario, seed, start_s, end_s):
        window = end_s - start_s
        road_totals = [
            (self.totals[-1][lane][0],
             sum(section[lane][1] for section in self.totals),
             sum(section[lane][2] for section in self.totals))
            for lane in range(len(LANES))
        ]
        section_totals = [*self.totals, road_totals]
        names = (*SECTION_NAMES, "whole_motorway")

        for i, (name, totals) in enumerate(zip(names, section_totals)):
            if name == "whole_motorway":
                start_m, end_m = 0, ROAD_END_M
            else:
                start_m, end_m = SECTION_EDGES[i:i + 2]
            length_km = (end_m - start_m) / 1000
            all_lanes = tuple(sum(values) for values in zip(*totals))
            for lane, (crossings, vehicle_seconds, vehicle_metres) in zip(
                (*LANES, "all_lanes"), (*totals, all_lanes)
            ):
                yield {
                    "scenario": scenario, "seed": seed,
                    "window_start_s": start_s, "window_end_s": end_s,
                    "section": name, "section_start_m": start_m, "section_end_m": end_m,
                    "detector_m": end_m, "lane": lane, "crossings": crossings,
                    "flow_veh_per_h": round(crossings * 3600 / window, 3),
                    "density_veh_per_km": round(vehicle_seconds / window / length_km, 3),
                    "mean_speed_km_per_h": round(3.6 * vehicle_metres / vehicle_seconds, 3)
                    if vehicle_seconds else None,
                }


@dataclass
class QueueMonitor:
    position_m: int
    start_s: int = 0
    reopen_s: int | None = None
    max_extent_m: int = 0
    max_vehicles: int = 0
    clear_since_s: int | None = None
    recovery_s: int | None = None

    def observe(self, cars, now, settings):
        if now <= self.start_s:
            return 0, 0
        tail = self.position_m
        count = 0
        slow_positions = sorted((
            car.front for car in cars
            if car.front < self.position_m
            and car.speed <= settings.queue_speed_mph * MPH_TO_MPS
        ), reverse=True)
        for position in slow_positions:
            if tail - position > settings.queue_gap_m:
                break
            tail = position
            count += 1
        extent = self.position_m - tail
        self.max_extent_m = max(self.max_extent_m, extent)
        self.max_vehicles = max(self.max_vehicles, count)
        if self.reopen_s is None or now <= self.reopen_s or self.recovery_s is not None:
            return extent, count
        if count:
            self.clear_since_s = None
        else:
            if self.clear_since_s is None:
                self.clear_since_s = now
            if now - self.clear_since_s + 1 >= settings.recovery_hold_s:
                self.recovery_s = self.clear_since_s - 1 - self.reopen_s
        return extent, count


def simulate(scenario, settings, seed=42, closed_lane=0):
    """Return traffic measurements, a run summary, events, and road states."""
    events = scenario_events(scenario, settings, seed, closed_lane)
    rules = [rule for event in events for rule in event.rules]
    throughput = 0
    demand_count = 0
    peak_entrance_queue = 0
    pending = deque()
    cars = []
    measurements = Measurements()
    rows = []
    states = []

    arrivals_rng = random.Random(f"{seed}:arrivals")
    vehicle_rng = random.Random(f"{seed}:vehicle-types")
    driver_rng = random.Random(f"{seed}:driving")

    corridor_queue = QueueMonitor(WORK_START_M)
    monitors = [
        QueueMonitor(event.bottleneck_m, min(rule.start_s for rule in event.rules),
                     event.reopen_s)
        for event in events
    ]

    for t in range(settings.duration_s):
        road = RoadState.at(rules, t)
        for _ in range(poisson_arrivals(settings.demand_at(t) / 3600, arrivals_rng)):
            kind = HGV if vehicle_rng.random() < settings.hgv_fraction else CAR
            pending.append((demand_count, kind))
            demand_count += 1
        admit_cars(cars, pending, road)
        peak_entrance_queue = max(peak_entrance_queue, len(pending))
        change_lanes(cars, road, settings.acceleration)
        for lane, old_front, new_front in advance_cars(cars, road, settings, driver_rng):
            measurements.add(lane, old_front, new_front)
            if new_front >= ROAD_END_M:
                throughput += 1
        cars = [car for car in cars if car.front < ROAD_END_M]

        now = t + 1
        extent, queued = corridor_queue.observe(cars, now, settings)
        for monitor in monitors:
            monitor.observe(cars, now, settings)

        open_lanes = [not road.overlaps_block(lane, WORK_START_M, WORK_START_M)
                      for lane in range(len(LANES))]
        states.append({
            "scenario": scenario, "seed": seed, "step_start_s": t,
            "work_zone_entry_m": WORK_START_M, "lanes_open": sum(open_lanes),
            "left_open": int(open_lanes[0]), "middle_open": int(open_lanes[1]),
            "right_open": int(open_lanes[2]),
            "posted_limit_mph": road.reported_speed(0, WORK_START_M),
            "desired_arrival_rate_veh_per_h": settings.demand_at(t),
            "upstream_queue_extent_m": extent, "upstream_queued_vehicles": queued,
            "waiting_at_entrance": len(pending),
        })

        if now % settings.window_s == 0 or now == settings.duration_s:
            start = t - (t % settings.window_s)
            rows.extend(measurements.rows(scenario, seed, start, now))
            measurements = Measurements()

    assert demand_count == throughput + len(cars) + len(pending), "Vehicle count mismatch"
    summary = {
        "scenario": scenario, "seed": seed, "demand_vehicles": demand_count,
        "admitted_vehicles": demand_count - len(pending), "exited_vehicles": throughput,
        "vehicles_on_motorway_at_end": len(cars), "waiting_at_entrance_at_end": len(pending),
        "max_entrance_waiting_vehicles": peak_entrance_queue,
        "max_upstream_queue_extent_m": corridor_queue.max_extent_m,
        "max_upstream_queued_vehicles": corridor_queue.max_vehicles,
        "event_count": len(events),
    }

    event_rows = []
    for event_id, (event, monitor) in enumerate(zip(events, monitors), start=1):
        for rule in event.rules:
            event_rows.append({
                "scenario": scenario, "seed": seed, "event_id": event_id,
                "event": event.name, "event_start_s": event.start_s,
                "physical_clear_s": event.clear_s, "lane_reopen_s": event.reopen_s,
                "all_restrictions_end_s": max(rule.end_s for rule in event.rules),
                "rule": rule.action, "rule_start_s": rule.start_s, "rule_end_s": rule.end_s,
                "rule_start_m": rule.start_m, "rule_end_m": rule.end_m,
                "rule_lane": LANES[rule.lane] if rule.lane is not None else "all_lanes",
                "rule_value": rule.value, "queue_reference_m": event.bottleneck_m,
                "max_event_queue_extent_m": monitor.max_extent_m,
                "max_event_queued_vehicles": monitor.max_vehicles,
                "recovery_after_reopen_s": monitor.recovery_s,
            })
    return rows, summary, event_rows, states


def write_csv(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


EVENT_FIELDS = (
    "scenario", "seed", "event_id", "event", "event_start_s", "physical_clear_s",
    "lane_reopen_s", "all_restrictions_end_s", "rule", "rule_start_s", "rule_end_s",
    "rule_start_m", "rule_end_m", "rule_lane", "rule_value", "queue_reference_m",
    "max_event_queue_extent_m", "max_event_queued_vehicles", "recovery_after_reopen_s",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="compare", choices=(
        "compare", "baseline", "speed-only", "roadworks", "incident", "random-incidents", "weather"
    ), help="compare runs baseline, speed-only, and roadworks for each seed")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration", type=int, default=DURATION_S, help="simulated seconds")
    parser.add_argument("--window", type=int, default=WINDOW_S, help="reporting interval in seconds")
    parser.add_argument("--base-demand", type=float, default=2500, help="vehicles/hour")
    parser.add_argument("--peak-demand", type=float, default=4200, help="vehicles/hour from 360 to 1200 s")
    parser.add_argument("--slowdown-probability", type=float, default=0.20)
    parser.add_argument("--closed-lane", choices=LANES, default="left")
    parser.add_argument("--roadworks-limit", type=float, default=50, help="posted limit in mph")
    parser.add_argument("--hgv-fraction", type=float, default=0.0)
    parser.add_argument("--incident-rate", type=float, default=0.0,
                        help="incidents per modelled motorway-hour for random-incidents")
    parser.add_argument("--output-dir", type=Path, default=Path("traffic_results"))
    args = parser.parse_args()

    if min(args.runs, args.duration, args.window) < 1:
        parser.error("runs, duration, and window must be positive")
    for value in (args.base_demand, args.peak_demand, args.incident_rate):
        if not math.isfinite(value) or value < 0:
            parser.error("demand and incident rates must be finite and nonnegative")
    for value in (args.slowdown_probability, args.hgv_fraction):
        if not 0 <= value <= 1:
            parser.error("slowdown probability and HGV fraction must be between zero and one")
    if not 0 < args.roadworks_limit <= 70:
        parser.error("the roadworks limit must be positive and at most 70 mph")
    if args.scenario == "random-incidents" and args.incident_rate == 0:
        parser.error("set a positive --incident-rate for random-incidents")

    settings = Settings(
        duration_s=args.duration, window_s=args.window, base_demand_vph=args.base_demand,
        peak_demand_vph=args.peak_demand, slowdown_probability=args.slowdown_probability,
        hgv_fraction=args.hgv_fraction, incident_rate_per_hour=args.incident_rate,
        roadworks_limit_mph=args.roadworks_limit,
    )
    scenarios = ("baseline", "speed-only", "roadworks") if args.scenario == "compare" else (args.scenario,)
    all_rows, summaries, all_events, all_states = [], [], [], []
    for seed in range(args.seed, args.seed + args.runs):
        for scenario in scenarios:
            rows, summary, events, states = simulate(
                scenario, settings, seed, LANES.index(args.closed_lane)
            )
            all_rows.extend(rows)
            summaries.append(summary)
            all_events.extend(events)
            all_states.extend(states)
            print(f"{scenario}, seed {seed}: {summary['exited_vehicles']} exited, "
                  f"maximum upstream queue {summary['max_upstream_queue_extent_m']} m")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "measurements.csv", all_rows)
    write_csv(args.output_dir / "summary.csv", summaries)
    write_csv(args.output_dir / "events.csv", all_events, EVENT_FIELDS)
    write_csv(args.output_dir / "road_state.csv", all_states)
    print(f"CSV results written to {args.output_dir}")


if __name__ == "__main__":
    main()
