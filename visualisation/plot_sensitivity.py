#summarise sensitivity results and plot paired changes relative to B2
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
from scipy.stats import t


#consistent labels, colours and markers for the four sensitivity outputs
METRICS = {
    "speed": ("Mean speed", "#176b92", "o", "-"),
    "flow": ("Throughput", "#595e68", "D", (0, (1, 2))),
    "queue": ("Mean maximum queue extent", "#b14425", "s", "-"),
    "recovery": ("Recovery time", "#187151", "^", (0, (5, 2))),
}
PARAMETERS = {
    "p": ("Random deceleration", "Probability $p$"),
    "gap": ("Lane change safety gap", "Gap multiplier $g/g_0$"),
    "hgv": ("Vehicle composition", "HGV proportion (%)"),
}


def read_replications(path):
    groups = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            #Separate results by the parameter varied and its experimental value.
            key = row["parameter"], float(row["value"])
            seed = int(row["seed"])
            if seed in groups[key]:
                raise ValueError(f"Duplicate replication for {key}, seed {seed}")
            #retain missing recovery measurements as undefined, not zero
            groups[key][seed] = {metric: float(row[metric]) if row[metric] else np.nan
                                 for metric in METRICS}
            if key[0] == "reference":
                reference_values = (float(row["p"]), float(row["gap_factor"]), float(row["hgv_fraction"]))
    #Separate the shared B2 replication records from the twelve alternative settings.
    baseline = groups.pop(("reference", 0.0))
    seeds = sorted(baseline)
    expected = {"p": 4, "gap": 4, "hgv": 4}
    if len(seeds) != 30 or len(groups) != 12 or any(
        sum(1 for key in groups if key[0] == parameter) != count
        for parameter, count in expected.items()
    ):
        raise ValueError("Expected the 13 complete experimental settings with 30 replications each")
    for key, samples in groups.items():
        #ensure every parameter setting has the same 30 matched seeds
        if sorted(samples) != seeds:
            raise ValueError(f"Incomplete matched seed coverage for {key}")
    #Use the same reference records in all three panels.
    for parameter, value in zip(PARAMETERS, reference_values):
        groups[parameter, value] = baseline
    return groups, baseline, seeds, dict(zip(PARAMETERS, reference_values))


def absolute_interval(sample):
    #remove undefined observations before calculating the absolute statistics
    sample = sample[np.isfinite(sample)]
    n = len(sample)
    if not n:
        return 0, np.nan, np.nan, np.nan, np.nan
    center = sample.mean()
    #A lone observation gives a mean but cannot estimate the sample variance.
    if n < 2:
        return n, center, np.nan, np.nan, np.nan
    #Use the sample standard deviation with one degree of freedom removed.
    sd = sample.std(ddof=1)
    half = t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return n, center, sd, center - half, center + half


def paired_interval(sample, reference, rng):
    #use only matched observed recovery times if a run is censored
    valid = np.isfinite(sample) & np.isfinite(reference)
    sample, reference = sample[valid], reference[valid]
    n = len(sample)
    #a relative change is undefined without observed pairs or a nonzero reference mean
    if not n or reference.mean() == 0:
        return n, np.nan, np.nan, np.nan
    change = (sample.mean() / reference.mean() - 1) * 100
    #Do not estimate a bootstrap interval with fewer than two matched pairs.
    if n < 2:
        return n, change, np.nan, np.nan
    #Resample the same seed indices for both the reference and the varied setting.
    indices = rng.integers(n, size=(20000, n))
    denominator = reference[indices].mean(axis=1)
    #avoid reporting a bootstrap interval when a resampled reference mean equals zero
    if (denominator == 0).any():
        return n, change, np.nan, np.nan
    bootstrap = (sample[indices].mean(axis=1) / denominator - 1) * 100
    #take the percentile endpoints of the paired bootstrap estimates
    low, high = np.quantile(bootstrap, (0.025, 0.975))
    return n, change, low, high


def summarise(groups, reference, seeds, reference_values):
    #Use a fixed random seed for reproducible sensitivity intervals.
    rng = np.random.default_rng(20261219)
    rows = []
    for parameter in PARAMETERS:
        values = sorted(value for name, value in groups if name == parameter)
        for value in values:
            group = groups[parameter, value]
            for metric in METRICS:
                #align the varied and reference metrics by seed before comparing them
                sample = np.array([group[seed][metric] for seed in seeds])
                base = np.array([reference[seed][metric] for seed in seeds])
                #store both the absolute confidence interval and the relative paired interval
                n, center, sd, lower, upper = absolute_interval(sample)
                paired_n, change, change_low, change_high = paired_interval(sample, base, rng)
                rows.append({"parameter": parameter, "value": value, "metric": metric,
                             "is_reference": value == reference_values[parameter],
                             "replications": len(seeds), "n_observed": n, "mean": center,
                             "standard_deviation": sd, "ci95_lower": lower, "ci95_upper": upper,
                             "paired_n": paired_n, "change_percent": change,
                             "change_ci95_lower": change_low, "change_ci95_upper": change_high})
    return rows


def write_summary(path, result):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)


def display_value(parameter, value):
    #display HGV shares as percentages while keeping the other parameters in their own units
    return value * 100 if parameter == "hgv" else value


def plot(result, reference_values, output, preview=None):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "axes.titlesize": 10.5, "axes.titleweight": "bold",
                         "axes.labelsize": 10, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#929aa2",
                         "axes.linewidth": 0.75, "text.color": "#202a33",
                         "axes.labelcolor": "#28323d", "pdf.fonttype": 42})
    #One panel per behavioural parameter, with a shared percentage change scale.
    fig, axes = plt.subplots(1, 3, figsize=(8.7, 4.35), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.20, top=0.69, wspace=0.19)
    all_limits = []
    handles = []
    for axis, (parameter, (title, xlabel)) in zip(axes, PARAMETERS.items()):
        ref = display_value(parameter, reference_values[parameter])
        #reference lines indicate zero change and the reference parameter value
        axis.axhline(0, color="#8a939c", linewidth=0.9, zorder=1)
        axis.axvline(ref, color="#b2b9bf", linewidth=0.9, linestyle=(0, (3, 3)), zorder=1)
        axis.set_title(title, pad=10)
        axis.set_xlabel(xlabel, labelpad=8)
        axis.grid(axis="y", color="#e0e4e8", linewidth=0.7)
        axis.set_axisbelow(True)
        for index, (metric, (label, color, marker, style)) in enumerate(METRICS.items()):
            selected = [row for row in result if row["parameter"] == parameter and row["metric"] == metric]
            x = np.array([display_value(parameter, row["value"]) for row in selected])
            center = np.array([row["change_percent"] for row in selected])
            lower = np.array([row["change_ci95_lower"] for row in selected])
            upper = np.array([row["change_ci95_upper"] for row in selected])
            all_limits.extend(lower[np.isfinite(lower)])
            all_limits.extend(upper[np.isfinite(upper)])
            spacing = np.min(np.diff(x))
            #shift markers slightly to make narrow overlapping intervals visible
            shifted = x + (index - 1.5) * 0.045 * spacing
            line, = axis.plot(shifted, center, color=color, linestyle=style, marker=marker,
                              markersize=4.05, linewidth=1.6, zorder=3 + index, label=label)
            #Draw paired confidence intervals using their actual calculated endpoints.
            axis.vlines(shifted, lower, upper, color=color, linewidth=1.1, alpha=0.7, zorder=2)
            cap = spacing * 0.042
            axis.hlines(lower, shifted - cap, shifted + cap, color=color, alpha=0.7, linewidth=0.9)
            axis.hlines(upper, shifted - cap, shifted + cap, color=color, alpha=0.7, linewidth=0.9)
            #collect one shared legend entry per metric from the first panel only
            if parameter == "p":
                handles.append(line)
        axis.set_xticks(x, [f"{value:.2f}".rstrip("0").rstrip(".") for value in x])
        axis.set_xlim(x.min() - spacing * 0.28, x.max() + spacing * 0.28)
    for axis in axes:
        #Use the complete confidence interval range to set identical vertical limits.
        axis.set_ylim(min(all_limits) - 4, max(all_limits) + 4)
        axis.yaxis.set_major_locator(MaxNLocator(6))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    axes[0].set_ylabel("Change relative to B2", labelpad=7)
    fig.text(0.105, 0.97, "Sensitivity of motorway performance", fontsize=17,
             fontweight="bold", va="top")
    fig.text(0.105, 0.89, "30 matched seeds per setting | Percentage change and paired 95% CI",
             fontsize=10, color="#46515c", va="top")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.09, 0.86),
               ncol=2, frameon=False, columnspacing=2, handlelength=2.2, fontsize=9.4)
    fig.text(0.105, 0.045, "Vertical guides indicate the B2 reference. Points are offset slightly for readability.",
             fontsize=9, color="#46515c")
    fig.savefig(output)
    if preview:
        fig.savefig(preview, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Calculate sensitivity statistics and plot paired changes relative to B2."
    )
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "sensitivity")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    groups, baseline, seeds, reference_values = read_replications(args.results / "sensitivity_replications.csv")
    result = summarise(groups, baseline, seeds, reference_values)
    #export numerical statistics alongside the report figure for reproducibility
    write_summary(args.results / "sensitivity_statistics.csv", result)
    plot(result, reference_values, args.results / "sensitivity_analysis.pdf", args.preview)
    for row in result:
        if not row["is_reference"]:
            print(f"{row['parameter']:3} {row['value']:6g} {row['metric']:8} "
                  f"{row['change_percent']:+6.2f}% [{row['change_ci95_lower']:+6.2f}, "
                  f"{row['change_ci95_upper']:+6.2f}] (n={row['n_observed']})")


if __name__ == "__main__":
    main()
