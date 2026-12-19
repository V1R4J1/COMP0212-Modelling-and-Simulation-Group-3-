"""Plot the deterministic motorway results using the shared visualisation code.

Run from the repository root: python3 -m visualisation.plot_ode
"""

from pathlib import Path
from visualisation import plot_traffic


def main():
    results = Path(__file__).resolve().parents[1] / "results" / "ode"
    plot_traffic.main([str(results), "--output", str(results / "ode_traffic.png")])


if __name__ == "__main__":
    main()
