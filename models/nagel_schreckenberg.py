#Stochastic motorway model. Each cell is 1 m and each update is 1 s.

import argparse
from bisect import bisect_left, bisect_right
from collections import deque
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import random


#Convert posted mph limits to the model's metres per second.
MPH_TO_MPS = 0.44704
#lanes are numbered from left to right, starting at zero
LANES = ("left", "middle", "right")
#Default duration and measurement window, in seconds.
DURATION_S = 1800
WINDOW_S = 30
#motorway length and work zone positions
ROAD_END_M = 3000
WORK_START_M = 1400
WORK_END_M = 1700

#section boundaries in metres
SECTION_EDGES = (0, WORK_START_M, WORK_END_M, ROAD_END_M)
SECTION_NAMES = ("upstream", "work_zone", "downstream")


#vehicle type constants shared by all vehicles of that class
@dataclass(frozen=True)
class VehicleType:
    length_m: int
    max_mph: int
    rightmost_lane: int


#Vehicle lengths, speed caps and permitted rightmost lanes.
CAR = VehicleType(length_m=5, max_mph=70, rightmost_lane=2)
HGV = VehicleType(length_m=16, max_mph=60, rightmost_lane=1)


#Individual vehicle state updated during each simulation step.
@dataclass
class Vehicle:
    id: int
    lane: int
    front: int
    speed: int
    kind: VehicleType = CAR

    @property
    def rear(self):
        #Positions refer to occupied cells, including the rear cell.
        return self.front - self.kind.length_m + 1


#a rule describes one spatial and temporal restriction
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
        #the end time is exclusive so adjacent rules do not overlap at their boundaries
        return self.start_s <= time_s < self.end_s


#An event groups restrictions and tracks clearance and reopening times.
@dataclass(frozen=True)
class Event:
    name: str
    start_s: int
    clear_s: int
    reopen_s: int
    bottleneck_m: int
    #Each event can activate several separate road rules.
    rules: tuple[RoadRule, ...]


#configurable inputs for one independently seeded run
@dataclass(frozen=True)
class Settings:
    duration_s: int = DURATION_S
    window_s: int = WINDOW_S
    #arrival rates in vehicles per hour, overridden by the experiment inputs
    base_demand_vph: float = 2500
    peak_demand_vph: float = 4200
    #Probability that a moving vehicle randomly reduces its speed.
    slowdown_probability: float = 0.20
    hgv_fraction: float = 0.0
    incident_rate_per_hour: float = 0.0
    roadworks_limit_mph: float = 50

    #Speed changes per second, expressed in whole cells.
    acceleration: int = 2
    random_slowdown: int = 1
    #congestion detection uses slow vehicles and a maximum gap between them
    queue_speed_mph: float = 10
    queue_gap_m: int = 100
    recovery_hold_s: int = 30
    #Scale the clearance required ahead of and behind a merging vehicle.
    lane_change_gap_factor: float = 1.0

    def demand_at(self, t):
        #use peak demand from minute 6 to minute 20
        return self.peak_demand_vph if 360 <= t < 1200 else self.base_demand_vph


def roadworks(close_lane, lane=0, speed_mph=50):
    #Set the warning, closure and temporary speed limit schedule.
    rules = [RoadRule(540, 1100, 1100, 1900, "posted_limit", value=speed_mph)]
    #The merge warning begins 60 seconds before the physical lane closure.
    if close_lane:
        rules.extend([
            RoadRule(540, 1050, 1100, WORK_START_M, "merge", lane),
            RoadRule(600, 1050, WORK_START_M, WORK_END_M, "block", lane),
        ])
    name = "roadworks" if close_lane else "reduced_speed"
    return Event(name, 600 if close_lane else 540, 1050 if close_lane else 1100,
                 1050 if close_lane else 1100, WORK_START_M, tuple(rules))


def incident(start, duration, lane, name="collision"):
    #a sudden obstruction expands into a signed lane closure
    detect = start + 15
    clear = start + duration
    #allow time to restore lane availability after physical clearance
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
    #normal conditions have no restrictions
    if scenario == "baseline":
        return []
    if scenario in ("speed-only", "roadworks"):
        return [roadworks(scenario == "roadworks", closed_lane, settings.roadworks_limit_mph)]
    if scenario == "incident":
        return [incident(600, 180, closed_lane)]
    #Wet weather reduces desired speed and increases following distances.
    if scenario == "weather":
        rules = (
            RoadRule(540, 1050, 950, 2050, "desired_speed", value=55),
            RoadRule(540, 1050, 950, 2050, "gap_factor", value=1.5),
        )
        return [Event("wet_weather", 540, 1050, 1050, WORK_START_M, rules)]

    #generate incident times independently of vehicle arrivals and driver behaviour
    rng = random.Random(f"{seed}:incidents")
    events = []
    if settings.incident_rate_per_hour > 0:
        #Convert the hourly incident intensity before sampling exponential waiting times.
        rate_per_second = settings.incident_rate_per_hour / 3600
        time = rng.expovariate(rate_per_second)
        #Only include events that start within the simulation horizon.
        while time < settings.duration_s:
            events.append(incident(
                int(time), rng.randint(90, 240), rng.randrange(len(LANES)),
                rng.choice(("collision", "breakdown", "debris")),
            ))
            time += rng.expovariate(rate_per_second)
    return events


#The active motorway restrictions at one instant.
@dataclass
class RoadState:
    blocks: list
    merge_zones: list
    speed_zones: list
    gap_zones: list

    @classmethod
    def at(cls, rules, time_s):
        #rebuild the active road state at the current second
        state = cls([[] for _ in LANES], [[] for _ in LANES], [], [])
        for rule in rules:
            if not rule.active(time_s):
                continue
            #Separate physical closures, merge warnings and speed or gap restrictions.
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
        #Check the whole vehicle footprint against the restricted interval.
        return any(rear < end and front >= start for start, end in self.blocks[lane])

    def needs_merge(self, car):
        #merge if the vehicle is in the warning zone or sees a closure ahead
        warned = any(a <= car.front < b for a, b in self.merge_zones[car.lane])
        #A closure becomes visible when within 100 m of its start.
        visible_block = any(
            car.rear < end and car.front >= start - 100
            for start, end in self.blocks[car.lane]
        )
        return warned or visible_block

    def front_gap(self, lane, front, leader):
        #distance in empty cells, measured to the rear of the leading vehicle
        gap = ROAD_END_M if leader is None else leader.rear - front - 1
        for start, _ in self.blocks[lane]:
            #allow vehicles already inside the newly restricted section to leave
            if front < start:
                gap = min(gap, start - front - 1)
        return gap

    def speed_cap(self, car, proposed_speed, lane):
        #Round speed down to a whole number of cells per second.
        cap = math.floor(car.kind.max_mph * MPH_TO_MPS)
        for rule in self.speed_zones:
            if rule.lane is None or rule.lane == lane:
                #apply restrictions that the vehicle will enter during this movement
                if car.front < rule.end_m and car.front + proposed_speed >= rule.start_m:
                    cap = min(cap, math.floor(rule.value * MPH_TO_MPS))
        return cap

    def gap_factor(self, front):
        #select the largest active following gap multiplier, or 1 in normal conditions
        return max((rule.value for rule in self.gap_zones
                    if rule.start_m <= front < rule.end_m), default=1.0)

    def reported_speed(self, lane, position):
        #Record the posted limit rather than the vehicle's actual speed.
        return min((rule.value for rule in self.speed_zones
                    if rule.action == "posted_limit"
                    and rule.lane in (None, lane)
                    and rule.start_m <= position < rule.end_m), default=70)


def lane_snapshot(cars):
    #Group vehicles by lane for efficient neighbour lookups.
    lanes = [[] for _ in LANES]
    for car in cars:
        lanes[car.lane].append(car)
    for lane in lanes:
        #sort by increasing position so adjacent list entries are nearby vehicles
        lane.sort(key=lambda car: car.front)
    return lanes, [[car.front for car in lane] for lane in lanes]


def neighbours(lane, positions, front):
    #Locate the insertion point for a vehicle at this position.
    i = bisect_right(positions, front)
    #A missing neighbour means there is no vehicle on that side of the insertion point.
    follower = lane[i - 1] if i else None
    leader = lane[i] if i < len(lane) else None
    return follower, leader


def safe_to_merge(car, target, follower, leader, road, urgent, gap_multiplier=1.0):
    #reject entry if any part of the merging vehicle would occupy a closed lane
    if road.overlaps_block(target, car.rear, car.front):
        return False
    front_gap = road.front_gap(target, car.front, leader)
    #Urgent merges need less space ahead, but the rear safety gap still applies.
    required_front = max(1, math.ceil((2 if urgent else car.speed) * gap_multiplier))
    if front_gap < required_front:
        return False
    if follower is not None:
        #Check the free space behind the vehicle against the follower's speed.
        rear_gap = car.rear - follower.front - 1
        required_rear = max(1, math.ceil(
            follower.speed * road.gap_factor(follower.front) * gap_multiplier
        ))
        if rear_gap < required_rear:
            return False
    return True


def change_lanes(cars, road, acceleration, gap_multiplier=1.0):
    #make lane change decisions from the same initial vehicle positions
    lanes, positions = lane_snapshot(cars)
    proposals = []

    for car in cars:
        urgent = road.needs_merge(car)
        _, own_leader = neighbours(lanes[car.lane], positions[car.lane], car.front)
        own_gap = road.front_gap(car.lane, car.front, own_leader)
        current_cap = road.speed_cap(car, car.speed + acceleration, car.lane)
        #Consider adjacent lanes only, respecting each vehicle type's lane limits.
        for target in (car.lane - 1, car.lane + 1):
            if target < 0 or target > car.kind.rightmost_lane:
                continue
            follower, leader = neighbours(lanes[target], positions[target], car.front)
            target_gap = road.front_gap(target, car.front, leader)
            #return left when there is enough space to maintain speed
            return_left = target < car.lane and target_gap >= min(
                own_gap, car.speed + acceleration, current_cap
            )
            #overtake when the current lane limits speed and the right lane offers more room
            overtake = target > car.lane and own_gap < current_cap and target_gap > own_gap + 3
            if (urgent or return_left or overtake) and safe_to_merge(
                car, target, follower, leader, road, urgent, gap_multiplier
            ):
                #Store proposed changes first instead of altering the lane immediately.
                proposals.append((urgent, car, target))
                break

    #Prioritise urgent merges, followed by vehicles furthest downstream.
    proposals.sort(key=lambda item: (not item[0], -item[1].front, item[1].id))
    #reserve destination space so simultaneous lane changes cannot conflict
    reservations = [[] for _ in LANES]
    accepted = []
    for urgent, car, target in proposals:
        #check new reservations against previously accepted lane changes
        reserved = reservations[target]
        i = bisect_right([other.front for other in reserved], car.front)
        follower = reserved[i - 1] if i else None
        leader = reserved[i] if i < len(reserved) else None
        if safe_to_merge(car, target, follower, leader, road, urgent, gap_multiplier):
            reserved.insert(i, car)
            accepted.append((car, target))
    #Apply the accepted lane changes before the longitudinal movement step.
    for car, target in accepted:
        car.lane = target


def poisson_arrivals(mean, rng):
    #Count exponential interarrival times within one simulation step.
    count = 0
    #Unit rate waiting times are compared with the expected arrivals for this second.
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
        #use the first waiting vehicle to preserve arrival order
        vehicle_id, kind = pending[0]
        #Place the rear of an entering vehicle at the start of the motorway.
        front = kind.length_m - 1
        if lane_id > kind.rightmost_lane or road.overlaps_block(lane_id, 0, front):
            continue
        leader = lane[0] if lane else None
        gap = road.front_gap(lane_id, front, leader)
        #leave the vehicle in the entrance queue when there is insufficient space
        if gap < 2:
            continue
        car = Vehicle(vehicle_id, lane_id, front, 0, kind)
        incoming_cap = math.floor(kind.max_mph * MPH_TO_MPS)
        #Limit entry speed to the available space and applicable restriction.
        car.speed = min(road.speed_cap(car, incoming_cap, lane_id), gap)
        cars.append(car)
        #remove the vehicle from the waiting queue after successful admission
        pending.popleft()


def advance_cars(cars, road, settings, rng):
    #return old and new vehicle fronts for the measurements
    lanes, _ = lane_snapshot(cars)
    updates = []
    for lane_id, lane in enumerate(lanes):
        for i, car in enumerate(lane):
            #NaSch rules: accelerate, respect the gap, randomise, then move.
            desired = car.speed + settings.acceleration
            speed = min(desired, road.speed_cap(car, desired, lane_id))
            #braking rule: use the leading vehicle's rear position to prevent overlap
            leader = lane[i + 1] if i + 1 < len(lane) else None
            gap = road.front_gap(lane_id, car.front, leader)
            speed = min(speed, math.floor(gap / road.gap_factor(car.front)))
            #Random deceleration represents variations in driver behaviour.
            if speed > 0 and rng.random() < settings.slowdown_probability:
                speed = max(0, speed - settings.random_slowdown)
            #store speeds before changing positions to preserve simultaneous updates
            updates.append((car, speed))
    #Apply the movement only after all new speeds have been calculated.
    for car, speed in updates:
        old_front = car.front
        car.speed = speed
        car.front += speed
        yield car.lane, old_front, car.front


class Measurements:
    #Collect boundary crossings, vehicle time and distance travelled.

    def __init__(self):
        #Each tally stores crossings, vehicle seconds and vehicle metres for a lane and section.
        self.totals = [[[0, 0.0, 0] for _ in LANES] for _ in SECTION_NAMES]

    def add(self, lane, old, new):
        #find the reporting section where the vehicle starts this step
        first = bisect_right(SECTION_EDGES, old) - 1
        distance = new - old
        for i in range(first, len(SECTION_NAMES)):
            start, end = SECTION_EDGES[i:i + 2]
            #Stop accounting once the next section lies beyond the new position.
            if start > new:
                break
            tally = self.totals[i][lane]
            #register a crossing at the downstream detector when the vehicle front passes it
            if old < end <= new:
                tally[0] += 1
            #Stationary vehicles contribute time to density but no distance to speed.
            if distance == 0:
                tally[1] += 1
                break
            #split the distance and fractional travel time across section boundaries
            in_section = max(0, min(new, end) - max(old, start))
            tally[1] += in_section / distance
            tally[2] += in_section

    def rows(self, scenario, seed, start_s, end_s):
        window = end_s - start_s
        #Combine travel time and distance across sections; whole motorway flow uses exits.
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
            #aggregate lane counts before calculating section speed, flow and density
            all_lanes = tuple(sum(values) for values in zip(*totals))
            for lane, (crossings, vehicle_seconds, vehicle_metres) in zip(
                (*LANES, "all_lanes"), (*totals, all_lanes)
            ):
                yield {
                    "scenario": scenario, "seed": seed,
                    "window_start_s": start_s, "window_end_s": end_s,
                    "section": name, "section_start_m": start_m, "section_end_m": end_m,
                    "detector_m": end_m, "lane": lane, "crossings": crossings,
                    #Flow is an hourly rate; density divides vehicle time by duration and section length.
                    "flow_veh_per_h": round(crossings * 3600 / window, 3),
                    "density_veh_per_km": round(vehicle_seconds / window / length_km, 3),
                    #mean speed is total distance over total vehicle time, converted to km/h
                    "mean_speed_km_per_h": round(3.6 * vehicle_metres / vehicle_seconds, 3)
                    if vehicle_seconds else None,
                }


#track the extent and recovery of a connected upstream queue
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
        #Do not register congestion for an event before its monitoring period starts.
        if now <= self.start_s:
            return 0, 0
        #start at the bottleneck and follow connected slow vehicles upstream
        tail = self.position_m
        count = 0
        #filter slow vehicles upstream and inspect them from downstream to upstream
        slow_positions = sorted((
            car.front for car in cars
            if car.front < self.position_m
            and car.speed <= settings.queue_speed_mph * MPH_TO_MPS
        ), reverse=True)
        for position in slow_positions:
            #End the connected queue when a gap exceeds the configured threshold.
            if tail - position > settings.queue_gap_m:
                break
            tail = position
            count += 1
        extent = self.position_m - tail
        #maintain the largest queue extent and vehicle count observed during the run
        self.max_extent_m = max(self.max_extent_m, extent)
        self.max_vehicles = max(self.max_vehicles, count)
        #Only measure recovery after lane reopening and record it once.
        if self.reopen_s is None or now <= self.reopen_s or self.recovery_s is not None:
            return extent, count
        #any returning queue interrupts the required queue free period
        if count:
            self.clear_since_s = None
        else:
            if self.clear_since_s is None:
                self.clear_since_s = now
            #Confirm recovery only after the full 30 second clear interval.
            if now - self.clear_since_s + 1 >= settings.recovery_hold_s:
                self.recovery_s = self.clear_since_s - 1 - self.reopen_s
        return extent, count


def simulate(scenario, settings, seed=42, closed_lane=0):
    #Run one scenario and return its four CSV datasets.
    events = scenario_events(scenario, settings, seed, closed_lane)
    #combine the restrictions from all events before starting the simulation
    rules = [rule for event in events for rule in event.rules]
    throughput = 0
    demand_count = 0
    peak_entrance_queue = 0
    #Store arrivals that cannot yet enter separately from admitted vehicles.
    pending = deque()
    cars = []
    measurements = Measurements()
    rows = []
    states = []

    #Separate random streams keep demand and vehicle mix comparable across runs.
    arrivals_rng = random.Random(f"{seed}:arrivals")
    vehicle_rng = random.Random(f"{seed}:vehicle-types")
    driver_rng = random.Random(f"{seed}:driving")

    #measure queues at the work zone entrance and at each event bottleneck
    corridor_queue = QueueMonitor(WORK_START_M)
    monitors = [
        QueueMonitor(event.bottleneck_m, min(rule.start_s for rule in event.rules),
                     event.reopen_s)
        for event in events
    ]

    for t in range(settings.duration_s):
        #Update restrictions before admitting any vehicles in this second.
        road = RoadState.at(rules, t)
        for _ in range(poisson_arrivals(settings.demand_at(t) / 3600, arrivals_rng)):
            #sample vehicle type using the calibrated HGV share
            kind = HGV if vehicle_rng.random() < settings.hgv_fraction else CAR
            pending.append((demand_count, kind))
            demand_count += 1
        #Try admitting waiting traffic, then record the remaining entrance backlog.
        admit_cars(cars, pending, road)
        peak_entrance_queue = max(peak_entrance_queue, len(pending))
        #resolve merging before calculating the new vehicle speeds
        change_lanes(cars, road, settings.acceleration, settings.lane_change_gap_factor)
        for lane, old_front, new_front in advance_cars(cars, road, settings, driver_rng):
            measurements.add(lane, old_front, new_front)
            #Count each vehicle leaving the motorway once.
            if new_front >= ROAD_END_M:
                throughput += 1
        cars = [car for car in cars if car.front < ROAD_END_M]

        #monitor the traffic state after this second's movement
        now = t + 1
        extent, queued = corridor_queue.observe(cars, now, settings)
        for monitor in monitors:
            monitor.observe(cars, now, settings)

        #record availability at the work zone entrance for the time series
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

        #Export complete reporting windows and the final partial interval if necessary.
        if now % settings.window_s == 0 or now == settings.duration_s:
            start = t - (t % settings.window_s)
            rows.extend(measurements.rows(scenario, seed, start, now))
            measurements = Measurements()

    #conservation check: arrivals must be accounted for by exits, remaining traffic or waiting vehicles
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
    #write each active rule with the event's shared clearance and queue measurements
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


#Keep the event CSV header defined even when a scenario has no incidents.
EVENT_FIELDS = (
    "scenario", "seed", "event_id", "event", "event_start_s", "physical_clear_s",
    "lane_reopen_s", "all_restrictions_end_s", "rule", "rule_start_s", "rule_end_s",
    "rule_start_m", "rule_end_m", "rule_lane", "rule_value", "queue_reference_m",
    "max_event_queue_extent_m", "max_event_queued_vehicles", "recovery_after_reopen_s",
)


def main():
    parser = argparse.ArgumentParser(
        description="Simulate three motorway lanes with the stochastic Nagel–Schreckenberg model."
    )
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
    parser.add_argument("--lane-change-gap-factor", type=float, default=1.0,
                        help="multiplier on front and rear lane change safety gaps")
    parser.add_argument("--closed-lane", choices=LANES, default="left")
    parser.add_argument("--roadworks-limit", type=float, default=50, help="posted limit in mph")
    parser.add_argument("--hgv-fraction", type=float, default=0.0)
    parser.add_argument("--incident-rate", type=float, default=0.0,
                        help="incidents per modelled motorway-hour for random-incidents")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "nasch")
    args = parser.parse_args()

    #Check parameter ranges before starting long simulations.
    if min(args.runs, args.duration, args.window) < 1:
        parser.error("runs, duration, and window must be positive")
    for value in (args.base_demand, args.peak_demand, args.incident_rate):
        if not math.isfinite(value) or value < 0:
            parser.error("demand and incident rates must be finite and nonnegative")
    for value in (args.slowdown_probability, args.hgv_fraction):
        if not 0 <= value <= 1:
            parser.error("slowdown probability and HGV fraction must be between zero and one")
    if not math.isfinite(args.lane_change_gap_factor) or args.lane_change_gap_factor <= 0:
        parser.error("lane change gap factor must be finite and positive")
    if not 0 < args.roadworks_limit <= 70:
        parser.error("the roadworks limit must be positive and at most 70 mph")
    if args.scenario == "random-incidents" and args.incident_rate == 0:
        parser.error("set a positive --incident-rate for random-incidents")

    settings = Settings(
        duration_s=args.duration, window_s=args.window, base_demand_vph=args.base_demand,
        peak_demand_vph=args.peak_demand, slowdown_probability=args.slowdown_probability,
        hgv_fraction=args.hgv_fraction, incident_rate_per_hour=args.incident_rate,
        roadworks_limit_mph=args.roadworks_limit,
        lane_change_gap_factor=args.lane_change_gap_factor,
    )
    scenarios = ("baseline", "speed-only", "roadworks") if args.scenario == "compare" else (args.scenario,)
    all_rows, summaries, all_events, all_states = [], [], [], []
    #Run every requested scenario on the same set of seeds.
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

    #save measurement, summary, event and road state datasets together
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "measurements.csv", all_rows)
    write_csv(args.output_dir / "summary.csv", summaries)
    write_csv(args.output_dir / "events.csv", all_events, EVENT_FIELDS)
    write_csv(args.output_dir / "road_state.csv", all_states)
    print(f"CSV results written to {args.output_dir}")


if __name__ == "__main__":
    main()
