"""MiniFly-Nav: a hand-wired navigation connectome (an extension of FlyDrones' MiniFly).

MiniFly can climb, hold, turn and escape, but it only sees forward and only steers
with DNg02. MiniFly-Nav adds the visual tricks flying insects use to travel through
clutter without touching anything, and more motor outputs:

  circuit            sensing                                   output
  -----------------  ----------------------------------------  -----------------------------
  centering          side-eye front-to-back flow, L vs R        DNslip (sidestep) + DNg02 yaw
                     (flow ~ speed / distance: the closer wall   away from the closer side
                     streams past faster; Srinivasan 1991,
                     bees; also Drosophila)
  speed control      total side flow (narrow = slow down)        DNfwd (forward speed)
                     + looming ahead (brake)                     (David 1982, Fry 2009: flies
                                                                  hold optic-flow speed constant)
  altitude           ventral vs dorsal flow (floor vs ceiling)   DNg02 L+R (lift)
                                                                  (Baird 2005/2010, bees)
  obstacles ahead    front expansion per half (LPLC2 / LC4)      DNp03 saccade away, DNfwd brake,
                                                                  DNp01 giant fiber -> back off
  yaw damping        haltere afferents (gyro)                    DNg02 L vs R

Cell types with a real fly counterpart keep the real name (T4a, LPLC2, LC4, PVLP,
LAL, DNg02, DNp03, DNp01, haltere). Populations that stand for a function with no
single identified cell type are marked ENGINEERED below and in POPULATIONS.
Same conventions as MiniFly: weights are signed synapse counts, the sign comes
from the presynaptic transmitter (Dale's law).
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from flydrones.brain.connectome import Connectome

# retinotopic grid per eye region (rows, cols). One cell -> 2 T4 neurons.
FRONT_HALF = (4, 3)   # each half of the front camera
LATERAL = (4, 6)      # side camera
VENTRAL_HALF = (4, 3)  # each half of the down camera
DORSAL_HALF = (4, 3)   # each half of the up camera
T4_PER_CELL = 2

# name, neurons per side, sign, role, real?/note
POPULATIONS = [
    # ---------------- inputs
    ("T4a_front", FRONT_HALF[0] * FRONT_HALF[1] * T4_PER_CELL, +1, "input", "T4a in the frontal visual field (front-to-back motion)"),
    ("T4a_lat", LATERAL[0] * LATERAL[1] * T4_PER_CELL, +1, "input", "T4a in the lateral visual field"),
    ("T4a_ven", VENTRAL_HALF[0] * VENTRAL_HALF[1] * T4_PER_CELL, +1, "input", "T4a in the ventral field (floor streaming back)"),
    ("T4a_dor", DORSAL_HALF[0] * DORSAL_HALF[1] * T4_PER_CELL, +1, "input", "T4a in the dorsal field (ceiling streaming back)"),
    ("LPLC2", 24, +1, "input", "looming size (Ache et al. 2019)"),
    ("LC4", 12, +1, "input", "looming velocity (Ache et al. 2019)"),
    ("haltere", 16, +1, "input", "haltere afferents = gyroscope"),
    # ---------------- interneurons
    ("LPTC_tr", 16, +1, "hidden", "ENGINEERED translation-sensitive lobula plate cell: how close is the wall on my side"),
    ("SPD_inh", 8, -1, "hidden", "ENGINEERED inhibitory speed governor"),
    ("VNT", 12, +1, "hidden", "ENGINEERED ventral-flow integrator (floor close -> lift)"),
    ("DRS_inh", 12, -1, "hidden", "ENGINEERED dorsal-flow inhibitor (ceiling close -> less lift)"),
    ("PVLP", 20, +1, "hidden", "looming integrators (as in MiniFly)"),
    ("LAL_inh", 12, -1, "hidden", "steering inhibition (as in MiniFly)"),
    ("PVLP_inh", 6, -1, "hidden", "left/right winner-take-all (as in MiniFly)"),
    # ---------------- outputs
    ("DNg02", 15, +1, "output", "wing-stroke amplitude: lift (L+R) and yaw (R-L) (Namiki et al. 2022)"),
    ("DNp03", 2, +1, "output", "looming-evoked flight saccades (Curr Biol 2024/2025)"),
    ("DNp01", 1, +1, "output", "giant fiber"),
    ("DNfwd", 10, +1, "output", "ENGINEERED forward-thrust descending neurons"),
    ("DNslip", 6, +1, "output", "ENGINEERED sideslip descending neurons (DNslip_R -> move right)"),
]

# tonic "I am flying" drive (mV), like MiniFly's DNg02 bias
BIAS = {"DNg02": 9.0, "DNfwd": 9.0}


def build_minifly_nav(seed: int = 11) -> Connectome:
    rng = np.random.default_rng(seed)
    types, sides, sign = [], [], []
    index: dict[tuple[str, str], np.ndarray] = {}
    start = 0
    for s in ("L", "R"):
        for name, n, sg, _role, _note in POPULATIONS:
            index[(name, s)] = np.arange(start, start + n)
            types += [name] * n
            sides += [s] * n
            sign += [sg] * n
            start += n
    N = start
    sign = np.asarray(sign, np.float32)
    rows, cols, vals = [], [], []

    def connect(pre, post, syn, p=1.0, jitter=0.3):
        P, Q = np.meshgrid(pre, post)
        mask = rng.random(P.shape) < p
        w = np.clip(np.round(syn * (1 + jitter * rng.standard_normal(P.shape))), 1, None)
        rows.append(Q[mask]); cols.append(P[mask]); vals.append(w[mask])

    def g(name, side):
        return index[(name, side)]

    for s, o in (("L", "R"), ("R", "L")):
        # ---- A. centering: a close wall on side s streams past fast on eye s
        connect(g("T4a_lat", s), g("LPTC_tr", s), 5, p=0.5)
        connect(g("T4a_front", s), g("LPTC_tr", s), 3, p=0.4)
        connect(g("LPTC_tr", s), g("DNslip", o), 14, p=0.9)      # sidestep away from the wall
        connect(g("LPTC_tr", s), g("DNg02", o), 5, p=0.8)       # yaw away: other side up ...
        connect(g("LPTC_tr", s), g("LAL_inh", s), 12, p=0.8)     # ... own side down

        # ---- B. speed: narrow passage or looming -> slow down
        connect(g("LPTC_tr", s), g("SPD_inh", s), 12, p=0.8)
        connect(g("SPD_inh", s), g("DNfwd", s), 8, p=0.8)
        connect(g("SPD_inh", s), g("DNfwd", o), 8, p=0.8)

        # ---- C. altitude: floor flow lifts, ceiling flow lowers
        connect(g("T4a_ven", s), g("VNT", s), 8, p=0.6)
        connect(g("VNT", s), g("DNg02", s), 10, p=0.9)
        connect(g("VNT", s), g("DNg02", o), 7, p=0.7)
        connect(g("T4a_dor", s), g("DRS_inh", s), 8, p=0.6)
        connect(g("DRS_inh", s), g("DNg02", s), 10, p=0.9)
        connect(g("DRS_inh", s), g("DNg02", o), 7, p=0.7)

        # ---- D. obstacle ahead: looming (kept from MiniFly) + brake + sidestep
        connect(g("LPLC2", s), g("PVLP", s), 6, p=0.7)
        connect(g("LC4", s), g("PVLP", s), 5, p=0.6)
        connect(g("LPLC2", s), g("DNp01", s), 3, p=1.0)
        connect(g("LC4", s), g("DNp01", s), 3, p=1.0)
        connect(g("PVLP", s), g("DNp03", s), 12, p=0.9)
        connect(g("PVLP", s), g("LAL_inh", s), 2, p=0.4)
        connect(g("PVLP", s), g("SPD_inh", s), 8, p=0.8)         # brake
        connect(g("LPLC2", s), g("SPD_inh", s), 4, p=0.5)
        connect(g("DNp03", s), g("LAL_inh", s), 20, p=1.0)       # saccade away from the threat
        connect(g("DNp03", s), g("DNslip", o), 30, p=1.0)        # and sidestep away
        connect(g("DNp03", s), g("PVLP_inh", o), 60, p=1.0)      # winner-take-all (stronger than MiniFly,
        connect(g("PVLP_inh", o), g("DNp03", o), 60, p=1.0)      # whose 25/40 lets both sides fire)
        connect(g("PVLP_inh", o), g("PVLP", o), 6, p=0.5)

        # ---- E. haltere yaw damping (as in MiniFly)
        connect(g("haltere", s), g("DNg02", o), 4, p=0.7)
        connect(g("haltere", s), g("LAL_inh", s), 5, p=0.7)
        connect(g("LAL_inh", s), g("DNg02", s), 10, p=0.9)

    r, c = np.concatenate(rows), np.concatenate(cols)
    v = np.concatenate(vals).astype(np.float32) * sign[c]
    W = sparse.csc_matrix((v, (r, c)), shape=(N, N), dtype=np.float32)
    W.sum_duplicates()
    con = Connectome(name="minifly-nav", weights=W, types=np.asarray(types), sides=np.asarray(sides),
                     superclass=None, body_ids=np.arange(N, dtype=np.int64),
                     meta={"synthetic": True, "seed": seed})
    for (name, s), idx in index.items():
        con.groups[f"{name}_{s}"] = idx
    roles = {name: role for name, _n, _s, role, _note in POPULATIONS}
    con.meta["roles"] = {f"{n}_{s}": roles[n] for n in roles for s in "LR"}
    return con
