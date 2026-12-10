"""Plot the ODE results with plot_traffic.py.

Run: python3 plot_ode.py   (after running ode_model.py)
Reads ode_results and saves ode_traffic.png next to this file.
"""

import sys
from pathlib import Path

import plot_traffic

here = Path(__file__).resolve().parent
sys.argv = ["plot_traffic.py", str(here / "ode_results"),
            "--output", str(here / "ode_traffic.png")]
plot_traffic.main()
