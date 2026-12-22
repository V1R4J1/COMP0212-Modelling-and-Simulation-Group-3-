# Modelling the Flow of Traffic on a Multi Lane Motorway

**COMP0212 Modelling and Simulation | Group 3**

Ibrahim Syawwal Sofian, Viraj Naker and Zeina Hosni

## Overview

This project investigates how traffic demand, motorway restrictions and vehicle composition affect traffic speed, flow, density and congestion. It compares a stochastic microscopic Nagel–Schreckenberg (NaSch) cellular automaton with a deterministic macroscopic ordinary differential equation (ODE) model.

The microscopic model simulates individual cars and HGVs, while the ODE model represents traffic using continuous vehicle counts within road sections. Both generate measurements in a compatible CSV format to support comparison. The additional stochastic experiments assess replication uncertainty, HGV inclusion and sensitivity to model assumptions. The ODE experiments compare the two models during a lane closure and test the ODE parameters.

## Repository guide

| Location | Purpose |
| --- | --- |
| [`models/nagel_schreckenberg.py`](models/nagel_schreckenberg.py) | Stochastic vehicle movement, arrivals, lane changes and disruptions |
| [`models/ode_model.py`](models/ode_model.py) | Deterministic macroscopic motorway model |
| [`data/extract_m1_parameters.py`](data/extract_m1_parameters.py) | Extracts calibrated traffic demand and vehicle composition |
| [`data/m1_4771a_2017-02-08.csv`](data/m1_4771a_2017-02-08.csv) | Bundled MIDAS detector data |
| [`experiments/run_statistical_analysis.py`](experiments/run_statistical_analysis.py) | Runs the four stochastic configurations and calculates statistics |
| [`experiments/run_sensitivity_analysis.py`](experiments/run_sensitivity_analysis.py) | Varies behavioural parameters relative to configuration B2 |
| [`experiments/run_ode_analysis.py`](experiments/run_ode_analysis.py) | Compares the ODE model with the stochastic model and varies the ODE parameters |
| [`visualisation/`](visualisation/) | Plotting scripts for the two models and the report experiments |
| [`results/`](results/) | Report figures, summary statistics and generated simulation data |
| [`requirements.txt`](requirements.txt) | Python dependencies |

## Installation

Use Python 3.10 or newer. Clone the repository and navigate into its root directory before running any commands. If the repository is already available locally, start in that directory.

```bash
git clone https://github.com/V1R4J1/COMP0212-Modelling-and-Simulation-Group-3-.git
cd COMP0212-Modelling-and-Simulation-Group-3-
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. A virtual environment is optional, but keeps NumPy, SciPy and Matplotlib dependencies isolated from other projects. The NaSch simulation and the data extraction script use the Python standard library.

All subsequent commands assume the repository root is the current directory.

## Input data and calibration

The MIDAS observations originate from the M1 junction 37 traffic flow dataset, detector M1/4771A, on 8 February 2017. The bundled CSV contains 1,440 minute observations. The extraction script verifies the lane and vehicle length counts and calculates hourly demand using the selected observation windows.

| Parameter | Observation window | Value |
| --- | --- | --- |
| Baseline demand | 12:00 to 12:30 | 2,106 veh/h |
| Peak demand | 07:00 to 07:30 | 4,046 veh/h |
| HGV proxy | Both windows combined | 6.567% |

Vehicles longer than 11.6 m are classified in MIDAS length category 4. Their combined share, 202 out of 3,076 vehicle passages, is used as the HGV proportion. This is an estimate based on vehicle length. The detector categories do not identify individual vehicle classes.

Reproduce the extraction with the supplied CSV.

```bash
python3 -m data.extract_m1_parameters
```

The script can also accept the original MIDAS file or an alternative extracted CSV as its positional argument. Use `--site`, `--date`, `--base-window`, `--peak-window` and `--output-csv` to change the selection or export a cleaned file. Run `python3 -m data.extract_m1_parameters --help` for parameter details.

**Source and attribution**

Highways England, M1 junction 37 traffic flow, 8 February 2017. Contains Highways England data © Crown copyright, under the UK Open Government Licence. [MIDAS dataset](https://datamillnorth.org/dataset/m1-junction-37-traffic-flow-e7y8k)

## Motorway configuration

| Property | Value |
| --- | --- |
| Road length | 3,000 m |
| Number of lanes | 3 |
| Upstream section | 0 to 1,400 m |
| Work zone | 1,400 to 1,700 m |
| Downstream section | 1,700 to 3,000 m |
| Default simulation duration | 1,800 s |
| Default reporting interval | 30 s |
| Normal speed limit | 70 mph |
| Roadworks speed restriction | 50 mph, active from 540 to 1,100 s |
| Lane closure | Left lane by default, active from 600 to 1,050 s |

In a run with different base and peak demand settings, the peak demand applies from 360 to 1,200 seconds. Equal demand settings produce a constant arrival rate. The motorway geometry, event schedules and behavioural parameters are modelling assumptions for the experiments.

## 1. Stochastic model

The NaSch automaton advances in one metre cells with one second time steps. Vehicles arrive according to a Poisson process and are admitted where sufficient space is available. At each step, the model determines the active restrictions, evaluates lane changes and updates vehicle speeds using acceleration, available gaps, speed limits and random deceleration. All longitudinal positions are then updated simultaneously and measurements are recorded.

Cars occupy 5 m and have a maximum speed of 70 mph. HGVs occupy 16 m, have a maximum speed of 60 mph and are restricted to the left and middle lanes. Separate random streams are used for arrivals, vehicle types and driver behaviour so configurations can be compared using the same seed.

Run the three standard motorway conditions with the MIDAS demand settings.

```bash
python3 -m models.nagel_schreckenberg --scenario compare --runs 5 --base-demand 2106 --peak-demand 4046 --hgv-fraction 0.06567
python3 -m visualisation.plot_traffic
```

This generates the CSV data in `results/nasch/` and produces `results/nasch/motorway_traffic.png`. The explicit MIDAS values replace the illustrative command defaults for these runs.

### Available scenarios

| Scenario argument | Behaviour |
| --- | --- |
| `baseline` | All lanes open under the normal speed limit |
| `speed-only` | Scheduled 50 mph speed restriction |
| `roadworks` | Speed restriction, advance merge warning and lane closure |
| `incident` | A fixed obstruction followed by detection, a signed closure and reopening |
| `random-incidents` | Stochastic obstruction events generated from the specified incident rate |
| `weather` | Reduced desired speed and increased following distance |
| `compare` | Runs baseline, speed restriction and roadworks for every selected seed |

### Runtime parameters

| Option | Meaning |
| --- | --- |
| `--runs` | Replications per scenario |
| `--seed` | First random seed |
| `--base-demand`, `--peak-demand` | Desired arrival rates in veh/h |
| `--hgv-fraction` | HGV share from 0 to 1 |
| `--slowdown-probability` | Probability of a random deceleration at each moving vehicle update |
| `--lane-change-gap-factor` | Multiplier on the front and rear gaps required to change lanes |
| `--closed-lane` | Lane affected by closure or fixed incident |
| `--roadworks-limit` | Temporary posted speed limit in mph |
| `--incident-rate` | Modelled incidents per motorway hour for random incidents |
| `--duration`, `--window` | Simulation duration and measurement interval in seconds |
| `--output-dir` | Custom directory for the generated CSVs |

Use `python3 -m models.nagel_schreckenberg --help` to see all supported options.

The general plot accepts a results directory or an individual `measurements.csv` file. Select a section or lane with `--section` and `--lane`, or filter the scenarios and random seeds. With multiple replications, the general visualisation shows the observed range around the mean. The report figures in Section 3 below use statistical confidence intervals.

```bash
python3 -m visualisation.plot_traffic results/nasch --section work_zone --lane all_lanes --output results/nasch/work_zone.pdf
```

## 2. Deterministic ODE model

The deterministic model divides the motorway into 50 m sections in each lane. Vehicle counts evolve continuously through ordinary differential equations. The integration is divided at event times so the traffic flow equations use the restrictions applicable to each time interval. It models cars and records a single deterministic trajectory with seed 0.

```bash
python3 -m models.ode_model --scenario compare --base-demand 2106 --peak-demand 4046
python3 -m visualisation.plot_ode
```

Results are written to `results/ode/`. The scenarios supported by the ODE model are `baseline`, `speed-only`, `roadworks` and `compare`. The deterministic model accepts the same demand, duration, reporting interval, closed lane and speed restriction inputs as the equivalent stochastic scenarios. For comparison with a constant demand statistical configuration, set both demand inputs to 2,106 or both to 4,046 and use cars only in the stochastic model.

Use `python3 -m models.ode_model --help` to view the available options. The comparison with the stochastic model is described in Section 5.

## 3. Stochastic statistical experiments

The four configurations use fixed demand throughout each simulation. Demand and HGV share are obtained from the bundled MIDAS CSV by the extraction functions.

| Configuration | Demand (veh/h) | HGV share |
| --- | ---: | ---: |
| A1 | 2,106 | 0% |
| A2 | 4,046 | 0% |
| B1 | 2,106 | 6.567% |
| B2 | 4,046 | 6.567% |

Each configuration is run under normal operation, reduced speed and roadworks using 30 independent replications with seeds 42 to 71. This gives 360 simulation runs. Matched seeds are used across settings to facilitate comparisons.

To reproduce the experiments and report figures, run

```bash
python3 -m experiments.run_statistical_analysis --runs 30
python3 -m visualisation.plot_improved_results
```

Each replication contributes one observation for each principal metric over the lane closure interval, 600 to 1,050 seconds. Speed is weighted by vehicle time, flow is measured at the downstream work zone boundary and density is averaged over time. The summary reports sample means, sample standard deviations and Student t 95% confidence intervals. The relative interval half width is assessed against a 5% target for nonzero means.

The improved plots calculate pointwise 95% confidence intervals across replications for each time interval. Relative HGV effects use 20,000 paired bootstrap resamples of the matched seeds. Queue recovery is displayed at five second resolution around lane reopening.

The primary results are stored in `results/statistical/`, with the three improved PDF figures in `results/statistical/improved_figures/`. If the existing raw CSVs are available locally, regenerate the summaries and figures without rerunning the model.

```bash
python3 -m experiments.run_statistical_analysis --analyse-only
python3 -m visualisation.plot_improved_results
```

Use `--output-dir` to run a separate experiment without replacing the existing report outputs. The `--runs` option must be at least 2. The complete report experiment uses 30 replications.

## 4. Sensitivity analysis

The sensitivity analysis uses configuration B2 during the lane closure. One parameter is varied at a time, retaining the same demand, scenario, 30 seeds, duration and analysis interval.

| Parameter | Tested values | Reference |
| --- | --- | --- |
| Random deceleration probability | 0, 0.1, 0.2, 0.3, 0.4 | 0.2 |
| Lane change gap multiplier | 0.5, 0.75, 1, 1.25, 1.5 | 1 |
| HGV share (%) | 0, 3, 6.567, 10, 15 | 6.567 |

The shared reference configuration and the existing cars only A2 experiment are reused after checking that the unchanged model reproduces their results. The remaining 330 runs give 390 replication records across 13 unique parameter settings.

To regenerate the experiment in a separate directory and plot it, run

```bash
python3 -m experiments.run_sensitivity_analysis --output results/sensitivity_new
python3 -m visualisation.plot_sensitivity --results results/sensitivity_new
```

The sensitivity script requires the completed 30 replication statistical summaries. It records each finished simulation immediately, allowing an interrupted run to continue using `--resume` with the same output directory. If the supplied sensitivity results are already present, regenerate their figure directly.

```bash
python3 -m visualisation.plot_sensitivity
```

The sensitivity output contains mean work zone speed, throughput, mean maximum upstream queue extent and recovery time. The statistics CSV includes absolute means, standard deviations, Student t intervals, percentage changes relative to B2 and paired bootstrap 95% intervals based on 20,000 resamples.

## 5. ODE comparison and sensitivity

These experiments compare the ODE model with the stochastic model using cars only and constant demand. Results are averaged over the lane closure interval, 600 to 1,050 seconds, unless stated otherwise.

| Experiment | Description |
| --- | --- |
| Comparison | Work zone speed, flow and density for A1 and A2 under the three motorway conditions |
| Time series | Both models in each 30 second interval of the roadworks scenario |
| Speed profile | Mean speed in each 50 m of road during the closure |
| Lane density | ODE density in each lane and 50 m section at peak demand, every 10 seconds |
| Demand sweep | Both models as demand increases to 5,500 veh/h |
| Parameter sensitivity | Each fitted or assumed ODE parameter varied by up to 30% at peak demand |

The stochastic results use the same 30 seeds as Section 3. The demand sweep runs the stochastic model at eight demands from 2,106 to 5,500 veh/h, and the ODE model every 100 veh/h from 2,000 veh/h.

The sensitivity analysis multiplies one parameter at a time by 0.7 to 1.3 in steps of 0.1. Its reference is configuration A2, because the ODE model does not include HGVs.

| Parameter | Name in `ode_model.py` | Reference |
| --- | --- | ---: |
| Backward wave speed | `WAVE_SPEED` | 3.72 m/s |
| Lane change time | `LANE_CHANGE_S` | 10 s |
| Merge bias | `MERGE_BIAS` | 1 |
| Keep left bias | `KEEP_LEFT_BIAS` | 0.1 |
| Queue release time | `QUEUE_RELEASE_S` | 5 s |

To reproduce the results and figures, run

```bash
python3 -m experiments.run_ode_analysis
python3 -m visualisation.plot_ode_results
```

The first command runs 300 stochastic simulations, 240 for the comparison and demand sweep and 60 for the speed profile. This takes a few minutes. It reads the summaries in `results/statistical/`, which are included in the repository, and stops if its A1 and A2 runs do not match them. The results are written to `results/ode_analysis/`, with the PDF figures in `results/ode_analysis/figures/`. Use a separate directory to keep the supplied results.

```bash
python3 -m experiments.run_ode_analysis --output results/ode_new
python3 -m visualisation.plot_ode_results --data results/ode_new
```

Add `--only` with `closure`, `profile`, `density`, `demand` or `sensitivity` to redraw a single figure, and `--preview-dir` to save PNG copies.

## Output files and measurements

The model and experiment scripts generate the following files. The experiment outputs record the seed and configuration, permitting the statistics to be reproduced from the underlying data.

| File | Contents |
| --- | --- |
| `measurements.csv` | Lane and section flow (veh/h), density (veh/km), speed (km/h) and vehicle crossings for each reporting interval |
| `summary.csv` | Total demand, admitted and exited vehicles, vehicles remaining and maximum queues per run |
| `road_state.csv` | Lane availability, speed limits, desired demand and measured queue extent every second |
| `events.csv` | Event times, physical clearance, lane reopening, restrictions and recovery measurements |
| `experiment_configurations.csv` | Demand, vehicle mix, seed range and statistical analysis window |
| `replicate_metrics.csv` and `statistics.csv` | Individual replication means and statistical summaries |
| `hgv_effects.csv` | Percentage changes in principal metrics following HGV inclusion |
| `replicate_recovery.csv` and `queue_recovery.csv` | Maximum upstream queue extent, recovery times and uncertainty |
| `statistical_reliability.tex` | LaTeX summary table for the report |
| `sensitivity_replications.csv` and `sensitivity_statistics.csv` | Sensitivity records and summaries, including paired uncertainty estimates |
| `ode_vs_nasch.csv` | ODE results next to the stochastic means, with percentage differences |
| `closure_timeseries.csv` | Both models in every reporting interval of the roadworks scenario |
| `speed_profile.csv` | Mean speed of both models in each 50 m of road during the closure |
| `lane_density.csv` | ODE density by lane, position and time at peak demand |
| `demand_sweep.csv` | Closure averages of both models at each demand |
| `ode_sensitivity.csv` | ODE results and percentage changes for each parameter value |

The queue metric identifies connected slow vehicles upstream of the bottleneck, using speeds of at most 10 mph and gaps of up to 100 m between successive vehicles. It is bounded by the modelled road length. The entrance waiting queue is recorded separately. Recovery is the start of the first period lasting 30 consecutive seconds without an upstream queue following lane reopening. Missing recovery values indicate that recovery was not observed before the simulation ended.

### Report figures

| Figure | Location |
| --- | --- |
| Traffic performance with 95% confidence intervals | `results/statistical/improved_figures/traffic_performance_ci.pdf` |
| Paired percentage effects of HGV inclusion | `results/statistical/improved_figures/hgv_effects_ci.pdf` |
| Upstream queue formation and recovery | `results/statistical/improved_figures/upstream_queue_ci.pdf` |
| Behavioural sensitivity across three parameters | `results/sensitivity/sensitivity_analysis.pdf` |
| Speed along the motorway in both models | `results/ode_analysis/figures/ode_speed_profile.pdf` |
| ODE density in each lane | `results/ode_analysis/figures/ode_lane_density.pdf` |
| Both models at increasing demand | `results/ode_analysis/figures/ode_demand_sweep.pdf` |
| Sensitivity of the ODE model | `results/ode_analysis/figures/ode_sensitivity.pdf` |

An additional time series comparison, `ode_vs_stochastic_closure.pdf`, is saved in the same folder as the ODE figures but is not used in the report.

The PDF figures can be inserted directly into LaTeX using the `graphicx` package. Generated summary CSVs and report figures can be shared in Git. Large raw experiment CSVs under `results/statistical/raw/` and ad hoc outputs under `results/nasch/` and `results/ode/` are excluded by `.gitignore`. They remain available locally when generated, and can be recreated using the commands above.

## Model assumptions and limitations

The calibrated demand and HGV proxy describe one motorway detector and observation date. They provide real traffic inputs, while the roadwork schedule, vehicle movement parameters and queue definitions remain modelling assumptions. The sensitivity analysis measures variation within the tested parameter ranges and reference scenario. Interactions between parameters require further experiments. The deterministic model provides a cars only comparison against the corresponding stochastic configurations.

The ODE model has no acceleration, so vehicles return to full speed immediately after merging. Its free flow speeds and wave speed were set using the stochastic model. Agreement between the two models is therefore partly built in and is not an independent validation.

## Troubleshooting

| Issue | Resolution |
| --- | --- |
| Python cannot find a project module | Run the `python3 -m ...` command from the repository root. |
| Missing NumPy, SciPy or Matplotlib | Install the packages using `python3 -m pip install -r requirements.txt`. |
| Statistical plotting cannot find the raw CSVs | Run the full statistical experiment first to generate the local raw data. |
| Sensitivity analysis requires matching A2 and B2 results | Generate the standard 30 replication statistical experiment before running the sensitivity analysis. |
| Sensitivity output already exists | Replot completed results, resume an incomplete run, or choose a separate output directory. |
| ODE analysis reports that a run does not match | The stochastic model has changed since `results/statistical/` was generated. Run the full statistical experiment again first. |
| ODE plotting cannot find a CSV | Run `python3 -m experiments.run_ode_analysis` first, or check the `--data` directory. |
| Git shows changed ODE results after a rerun | Small rounding differences and new PDF files are expected. Use `git restore results/ode_analysis` to return to the supplied versions. |
