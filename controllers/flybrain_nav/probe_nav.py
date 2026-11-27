"""Poke every MiniFly-Nav input and print what the descending neurons do (like `flydrones inspect`).

    python3 controllers/flybrain_nav/probe_nav.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from minifly_nav import POPULATIONS  # noqa: E402
from nav_brain import NavBrain  # noqa: E402

STIMULI = {
    "rest": {},
    "wall on the LEFT  (T4a_lat_L 80 Hz)": {"T4a_lat_L": 80},
    "wall on the RIGHT (T4a_lat_R 80 Hz)": {"T4a_lat_R": 80},
    "narrow corridor (both sides 80 Hz)": {"T4a_lat_L": 80, "T4a_lat_R": 80},
    "floor close (T4a_ven 80 Hz)": {"T4a_ven_L": 80, "T4a_ven_R": 80},
    "ceiling close (T4a_dor 80 Hz)": {"T4a_dor_L": 80, "T4a_dor_R": 80},
    "obstacle ahead-left (LPLC2/LC4 L)": {"LPLC2_L": 150, "LC4_L": 100},
    "obstacle dead ahead (LPLC2/LC4 both)": {"LPLC2_L": 150, "LC4_L": 100, "LPLC2_R": 150, "LC4_R": 100},
    "yawing right (haltere R 50 Hz)": {"haltere_R": 50},
}

if __name__ == "__main__":
    b = NavBrain()
    c = b.connectome
    print(f"{c.name}: {c.n} neurons, {c.weights.nnz} connections, {int(abs(c.weights.data).sum())} synapses")
    print("per side:", ", ".join(f"{n} {k}" for n, k, *_ in POPULATIONS))
    cols = ["DNg02_L", "DNg02_R", "DNfwd_L", "DNfwd_R", "DNslip_L", "DNslip_R", "DNp03_L", "DNp03_R", "DNp01_L", "DNp01_R"]
    print(f"\n{'stimulus':40s}" + "".join(f"{k:>9s}" for k in cols))
    for name, stim in STIMULI.items():
        b.net.reset()
        b.tick({}, 300)
        r = b.tick(stim, 1000)
        print(f"{name:40s}" + "".join(f"{r[k]:9.1f}" for k in cols))
