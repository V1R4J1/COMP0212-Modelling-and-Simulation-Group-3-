"""Deterministic ODE model of the three-lane motorway (cars only). Python 3.10+, numpy + scipy.

Run: python3 -m models.ode_model --scenario compare
Plot: python3 -m visualisation.plot_ode

Each lane of each 50 m section is one cell holding N vehicles (continuous).
The model is deterministic, so every row has seed 0. Integration is split at each event time; 
flows within each segment are determined by the speed limit, closures and demand that apply in that segment.
"""

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp


MPH_TO_MPS = 0.44704
LANES = ("left", "middle", "right")
DURATION_S = 1800
WINDOW_S = 30
ROAD_END_M = 3000
WORK_START_M = 1400
WORK_END_M = 1700
PEAK_START_S = 360
PEAK_END_S = 1200
CAR_MAX_MPH = 70

# Positions of the start and end of each reporting section.
SECTION_EDGES = (0, WORK_START_M, WORK_END_M, ROAD_END_M)
SECTION_NAMES = ("upstream", "work_zone", "downstream")

CELL_M = 50
JAM_DENSITY = 0.2
WAVE_SPEED = 3.72
LANE_CHANGE_S = 10
KEEP_LEFT_BIAS = 0.1
MERGE_BIAS = 1.0
QUEUE_RELEASE_S = 5
MEAN_SLOWDOWN = 0.2         # m/s: slowdown probability 0.20 x 1 m/s in the microscopic model


@dataclass(frozen=True)
class Settings:
    duration_s: int = DURATION_S
    window_s: int = WINDOW_S
    base_demand_vph: float = 2500
    peak_demand_vph: float = 4200
    roadworks_limit_mph: float = 50

    # Queue proxy
    queue_speed_mph: float = 10
    queue_gap_m: int = 100
    recovery_hold_s: int = 30
    queue_min_vehicles: float = 0.5

    def demand_at(self, t):
        return self.peak_demand_vph if PEAK_START_S <= t < PEAK_END_S else self.base_demand_vph


def free_flow_speed(limit_mph):
    return math.floor(limit_mph * MPH_TO_MPS) - MEAN_SLOWDOWN


def capacity(v):
    return v * WAVE_SPEED * JAM_DENSITY / (v + WAVE_SPEED)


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
    rules: tuple[RoadRule, ...]


def roadworks(close_lane, lane=0, speed_mph=50):
    """Same schedule as roadworks() in nagel_schreckenberg.py (blueprint page 2)."""
    rules = [RoadRule(540, 1100, 1100, 1900, "posted_limit", value=speed_mph)]
    if close_lane:
        rules.extend([
            RoadRule(540, 1050, 1100, WORK_START_M, "merge", lane),
            RoadRule(600, 1050, WORK_START_M, WORK_END_M, "block", lane),
        ])
    name = "roadworks" if close_lane else "reduced_speed"
    return Event(name, 600 if close_lane else 540, 1050 if close_lane else 1100,
                 1050 if close_lane else 1100, tuple(rules))


def scenario_events(scenario, settings, closed_lane):
    if scenario == "baseline":
        return []
    if scenario in ("speed-only", "roadworks"):
        return [roadworks(scenario == "roadworks", closed_lane, settings.roadworks_limit_mph)]
    raise ValueError(f"scenario {scenario!r} is not implemented in the ODE model")


class RoadState:
    """Piecewise-constant road state on the cell grid at one instant."""

    def __init__(self, rules, time_s, cell_m=CELL_M):
        n = ROAD_END_M // cell_m
        centre = (np.arange(n) + 0.5) * cell_m
        self.limit_mph = np.full(n, float(CAR_MAX_MPH))
        self.closed = np.zeros((n, len(LANES)), bool)
        self.merge = np.zeros((n, len(LANES)), bool)
        for rule in rules:
            if not rule.active(time_s):
                continue
            inside = (centre >= rule.start_m) & (centre < rule.end_m)
            if rule.action == "block":
                self.closed[inside, rule.lane] = True
            elif rule.action == "merge":
                self.merge[inside, rule.lane] = True
            else:
                self.limit_mph[inside] = np.minimum(self.limit_mph[inside], rule.value)
        self.v = np.array([free_flow_speed(x) for x in self.limit_mph])
        self.cap = capacity(self.v)
        # No entry into the first closed cell, none sideways into a closed cell or
        # into the closing lane inside the merge zone. Vehicles inside can still leave.
        above = np.vstack([np.zeros((1, len(LANES)), bool), self.closed[:-1]])
        self.entry_blocked = self.closed & ~above
        self.lateral_blocked = self.closed | self.merge


class Model:
    """State: N (cells x lanes), entrance queue B, then running integrals used for
    the window measurements (crossings, vehicle-seconds, vehicle-metres) and totals."""

    def __init__(self, cell_m=CELL_M):
        for edge in SECTION_EDGES:
            if edge % cell_m:
                raise ValueError(f"cell length {cell_m} m does not align with edge {edge} m")
        self.cell_m = cell_m
        self.n = ROAD_END_M // cell_m
        self.edges = [edge // cell_m for edge in SECTION_EDGES]
        k = len(SECTION_NAMES)
        self.members = np.zeros((k, self.n))
        for i in range(k):
            self.members[i, self.edges[i]:self.edges[i + 1]] = 1
        nl = len(LANES)
        self.i_B = self.n * nl
        self.sl_cross = slice(self.i_B + 1, self.i_B + 1 + k * nl)
        self.sl_vsec = slice(self.sl_cross.stop, self.sl_cross.stop + k * nl)
        self.sl_vmet = slice(self.sl_vsec.stop, self.sl_vsec.stop + k * nl)
        self.i_arrived = self.sl_vmet.stop
        self.i_exited = self.i_arrived + 1
        self.size = self.i_exited + 1

    def counts(self, y):
        return np.maximum(y[:self.i_B].reshape(self.n, len(LANES)), 0.0)

    def flows(self, N, B, arrivals, road):
        """Return dN, flow into each cell, flow out of each cell and density."""
        rho = N / self.cell_m
        v, cap = road.v[:, None], road.cap[:, None]
        demand = np.minimum(v * rho, cap)
        supply = np.maximum(np.minimum(cap, WAVE_SPEED * (JAM_DENSITY - rho)), 0.0)

        # Demand arriving from upstream; the entrance splits evenly
        arriving = np.empty_like(demand)
        arriving[0] = (arrivals + B / QUEUE_RELEASE_S) / len(LANES)
        arriving[1:] = demand[:-1]
        arriving = np.where(road.entry_blocked, 0.0, arriving)

        def tendency(own, other, bias):
            total = own + other
            ratio = np.divide(own - other, total, out=np.zeros_like(total), where=total > 1e-12)
            return np.clip(ratio + bias, 0.0, 1.0)

        merge_bias = MERGE_BIAS * road.merge
        to_left = np.zeros_like(N)
        to_right = np.zeros_like(N)
        to_left[:, 1:] = N[:, 1:] * tendency(
            N[:, 1:], N[:, :-1], KEEP_LEFT_BIAS + merge_bias[:, 1:]) / LANE_CHANGE_S
        to_right[:, :-1] = N[:, :-1] * tendency(
            N[:, :-1], N[:, 1:], merge_bias[:, :-1]) / LANE_CHANGE_S
        to_left[:, 1:] *= ~road.lateral_blocked[:, :-1]
        to_right[:, :-1] *= ~road.lateral_blocked[:, 1:]

        requested = arriving.copy()
        requested[:, :-1] += to_left[:, 1:]
        requested[:, 1:] += to_right[:, :-1]
        gamma = np.ones_like(requested)
        np.divide(supply, requested, out=gamma, where=requested > 0)
        gamma = np.minimum(gamma, 1.0)

        flow_in = gamma * arriving
        flow_out = np.empty_like(flow_in)
        flow_out[:-1] = flow_in[1:]
        flow_out[-1] = demand[-1]
        left = np.zeros_like(N)
        right = np.zeros_like(N)
        left[:, 1:] = gamma[:, :-1] * to_left[:, 1:]
        right[:, :-1] = gamma[:, 1:] * to_right[:, :-1]

        dN = flow_in - flow_out - left - right
        dN[:, :-1] += left[:, 1:]
        dN[:, 1:] += right[:, :-1]
        return dN, flow_in, flow_out, rho

    def derivative(self, t, y, road, arrivals):
        N, B = self.counts(y), max(y[self.i_B], 0.0)
        dN, flow_in, flow_out, _ = self.flows(N, B, arrivals, road)
        dy = np.zeros_like(y)
        dy[:self.i_B] = dN.ravel()
        dy[self.i_B] = arrivals - flow_in[0].sum()
        dy[self.sl_cross] = flow_out[[e - 1 for e in self.edges[1:]]].ravel()
        dy[self.sl_vsec] = (self.members @ N).ravel()
        # u = F / rho, so vehicle-metres in a cell accumulate at cell_m * F.
        dy[self.sl_vmet] = self.cell_m * (self.members @ flow_out).ravel()
        dy[self.i_arrived] = arrivals
        dy[self.i_exited] = flow_out[-1].sum()
        return dy

    def integrate(self, rules, settings, rtol, atol):
        y = np.zeros(self.size)
        times, states = [0.0], [y.copy()]
        breaks = {0, settings.duration_s, PEAK_START_S, PEAK_END_S}
        for rule in rules:
            breaks.update((rule.start_s, rule.end_s))
        breaks = sorted(t for t in breaks if 0 <= t <= settings.duration_s)
        for start, end in zip(breaks[:-1], breaks[1:]):
            road = RoadState(rules, start, self.cell_m)
            arrivals = settings.demand_at(start) / 3600
            grid = np.arange(start + 1, end + 1, dtype=float)
            sol = solve_ivp(self.derivative, (start, end), y, args=(road, arrivals),
                            t_eval=grid, rtol=rtol, atol=atol, first_step=0.1, max_step=2.0)
            if not sol.success:
                raise RuntimeError(f"solver failed on {start}-{end} s: {sol.message}")
            times.extend(sol.t)
            states.extend(sol.y.T)
            y = sol.y[:, -1].copy()
        return np.array(times), np.array(states)


def queue_series(model, rules, settings, times, states):
    """Queue extent (m) and queued vehicles at the 1,400 m reference, every second."""
    threshold = settings.queue_speed_mph * MPH_TO_MPS
    centres = (np.arange(model.n) + 0.5) * model.cell_m
    extents, counts = [], []
    for t, y in zip(times, states):
        road = RoadState(rules, min(t, settings.duration_s - 1e-9), model.cell_m)
        N = model.counts(y)
        _, _, flow_out, rho = model.flows(N, max(y[model.i_B], 0.0),
                                          settings.demand_at(t) / 3600, road)
        speed = np.divide(flow_out, rho, out=np.zeros_like(rho), where=rho > 1e-12)
        slow = ((N >= settings.queue_min_vehicles) & (speed <= threshold)).any(axis=1)
        tail, vehicles = float(WORK_START_M), 0.0
        for cell in range(WORK_START_M // model.cell_m - 1, -1, -1):
            if not slow[cell]:
                continue
            if tail - centres[cell] > settings.queue_gap_m:
                break
            tail = centres[cell]
            vehicles += N[cell].sum()
        extents.append(WORK_START_M - tail)
        counts.append(vehicles)
    return np.array(extents), np.array(counts)


def recovery_after_reopen(extent, reopen_s, hold_s):
    """Seconds from reopening to the start of the first queue-free run of hold_s seconds."""
    clear_since = None
    for now in range(reopen_s + 1, len(extent)):
        if extent[now] > 0:
            clear_since = None
            continue
        if clear_since is None:
            clear_since = now
        if now - clear_since + 1 >= hold_s:
            return clear_since - 1 - reopen_s
    return None


def measurement_rows(model, scenario, settings, times, states):
    index = {int(round(t)): i for i, t in enumerate(times)}
    k, nl = len(SECTION_NAMES), len(LANES)
    for start in range(0, settings.duration_s, settings.window_s):
        end = min(start + settings.window_s, settings.duration_s)
        d = states[index[end]] - states[index[start]]
        crossings = d[model.sl_cross].reshape(k, nl)
        vehicle_s = d[model.sl_vsec].reshape(k, nl)
        vehicle_m = d[model.sl_vmet].reshape(k, nl)
        sections = [(name, SECTION_EDGES[i], SECTION_EDGES[i + 1],
                     crossings[i], vehicle_s[i], vehicle_m[i])
                    for i, name in enumerate(SECTION_NAMES)]
        sections.append(("whole_motorway", 0, ROAD_END_M, crossings[-1],
                         vehicle_s.sum(axis=0), vehicle_m.sum(axis=0)))
        window = end - start
        for name, start_m, end_m, cross, vs, vm in sections:
            length_km = (end_m - start_m) / 1000
            for lane, c, s, m in zip((*LANES, "all_lanes"), (*cross, cross.sum()),
                                     (*vs, vs.sum()), (*vm, vm.sum())):
                yield {
                    "scenario": scenario, "seed": 0,
                    "window_start_s": start, "window_end_s": end,
                    "section": name, "section_start_m": start_m, "section_end_m": end_m,
                    "detector_m": end_m, "lane": lane, "crossings": round(c, 4),
                    "flow_veh_per_h": round(c * 3600 / window, 3),
                    "density_veh_per_km": round(s / window / length_km, 3),
                    "mean_speed_km_per_h": round(3.6 * m / s, 3) if s > 1e-9 else None,
                }


def simulate(scenario, settings, closed_lane=0, cell_m=CELL_M, rtol=1e-6, atol=1e-8):
    """Return traffic measurements, a run summary, events, and road states"""
    events = scenario_events(scenario, settings, closed_lane)
    rules = [rule for event in events for rule in event.rules]
    model = Model(cell_m)
    times, states = model.integrate(rules, settings, rtol, atol)
    extent, queued = queue_series(model, rules, settings, times, states)
    rows = list(measurement_rows(model, scenario, settings, times, states))

    final, waiting = states[-1], states[:, model.i_B]
    cells = states[:, :model.i_B]
    on_road = final[:model.i_B].sum()
    summary = {
        "scenario": scenario, "seed": 0,
        "demand_vehicles": round(final[model.i_arrived], 3),
        "exited_vehicles": round(final[model.i_exited], 3),
        "vehicles_on_motorway_at_end": round(on_road, 3),
        "waiting_at_entrance_at_end": round(final[model.i_B], 3),
        "max_entrance_waiting_vehicles": round(waiting.max(), 3),
        "max_upstream_queue_extent_m": round(extent.max(), 1),
        "conservation_error_veh": f"{on_road + final[model.i_B] + final[model.i_exited] - final[model.i_arrived]:.2e}",
        "max_cell_fill_fraction": round(cells.max() / (JAM_DENSITY * cell_m), 4),
        "event_count": len(events),
    }

    event_rows = []
    for event_id, event in enumerate(events, start=1):
        recovery = recovery_after_reopen(extent, event.reopen_s, settings.recovery_hold_s)
        for rule in event.rules:
            event_rows.append({
                "scenario": scenario, "seed": 0, "event_id": event_id,
                "event": event.name, "event_start_s": event.start_s,
                "physical_clear_s": event.clear_s, "lane_reopen_s": event.reopen_s,
                "all_restrictions_end_s": max(r.end_s for r in event.rules),
                "rule": rule.action, "rule_start_s": rule.start_s, "rule_end_s": rule.end_s,
                "rule_start_m": rule.start_m, "rule_end_m": rule.end_m,
                "rule_lane": LANES[rule.lane] if rule.lane is not None else "all_lanes",
                "rule_value": rule.value, "queue_reference_m": WORK_START_M,
                "max_event_queue_extent_m": round(extent.max(), 1),
                "max_event_queued_vehicles": round(queued.max(), 3),
                "recovery_after_reopen_s": recovery,
            })

    entry = WORK_START_M // cell_m
    state_rows = []
    for t in range(settings.duration_s):
        road = RoadState(rules, t, cell_m)
        open_lanes = [not road.closed[entry, lane] for lane in range(len(LANES))]
        state_rows.append({
            "scenario": scenario, "seed": 0, "step_start_s": t,
            "work_zone_entry_m": WORK_START_M, "lanes_open": sum(open_lanes),
            "left_open": int(open_lanes[0]), "middle_open": int(open_lanes[1]),
            "right_open": int(open_lanes[2]),
            "posted_limit_mph": int(road.limit_mph[entry - 1]),
            "desired_arrival_rate_veh_per_h": settings.demand_at(t),
            "upstream_queue_extent_m": round(extent[t + 1], 1),
            "upstream_queued_vehicles": round(queued[t + 1], 3),
            "waiting_at_entrance": round(waiting[t + 1], 3),
        })
    return rows, summary, event_rows, state_rows


def write_csv(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="compare", choices=(
        "compare", "baseline", "speed-only", "roadworks"
    ), help="compare runs baseline, speed-only, and roadworks")
    parser.add_argument("--duration", type=int, default=DURATION_S, help="simulated seconds")
    parser.add_argument("--window", type=int, default=WINDOW_S, help="reporting interval in seconds")
    parser.add_argument("--base-demand", type=float, default=2500, help="vehicles/hour")
    parser.add_argument("--peak-demand", type=float, default=4200, help="vehicles/hour from 360 to 1200 s")
    parser.add_argument("--closed-lane", choices=LANES, default="left")
    parser.add_argument("--roadworks-limit", type=float, default=50, help="posted limit in mph")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "ode")
    args = parser.parse_args()

    if min(args.duration, args.window) < 1:
        parser.error("duration and window must be positive")
    for value in (args.base_demand, args.peak_demand):
        if not math.isfinite(value) or value < 0:
            parser.error("demand must be finite and nonnegative")
    if not 0 < args.roadworks_limit <= CAR_MAX_MPH:
        parser.error("the roadworks limit must be positive and at most 70 mph")

    settings = Settings(
        duration_s=args.duration, window_s=args.window, base_demand_vph=args.base_demand,
        peak_demand_vph=args.peak_demand, roadworks_limit_mph=args.roadworks_limit,
    )
    scenarios = ("baseline", "speed-only", "roadworks") if args.scenario == "compare" else (args.scenario,)
    all_rows, summaries, all_events, all_states = [], [], [], []
    for scenario in scenarios:
        rows, summary, events, states = simulate(scenario, settings, LANES.index(args.closed_lane))
        all_rows.extend(rows)
        summaries.append(summary)
        all_events.extend(events)
        all_states.extend(states)
        print(f"{scenario}: {summary['exited_vehicles']} exited, "
              f"maximum upstream queue {summary['max_upstream_queue_extent_m']} m")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "measurements.csv", all_rows)
    write_csv(args.output_dir / "summary.csv", summaries)
    if all_events:
        write_csv(args.output_dir / "events.csv", all_events)
    write_csv(args.output_dir / "road_state.csv", all_states)
    print(f"CSV results written to {args.output_dir}")


if __name__ == "__main__":
    main()
