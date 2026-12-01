"""Watch a connectome in 3D without Webots: cycles through stimuli in real time.

    python3 controllers/brainviz/demo.py            # MiniFly-Nav (584 neurons)
    python3 controllers/brainviz/demo.py minifly    # FlyDrones' MiniFly (850 neurons)

then open http://localhost:8765
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "flybrain_nav"))
try:
    import flydrones  # noqa: F401
except ImportError:
    sys.path.insert(0, str(HERE.parents[1] / "FlyDrones" / "src"))

from brainviz import BrainViz, build_layout  # noqa: E402

NAV_PROGRAM = [
    ("repos (vol droit, rien autour)", {}),
    ("mur à GAUCHE -> glisse et tourne à droite, ralentit", {"T4a_lat_L": 70}),
    ("mur à DROITE -> glisse et tourne à gauche, ralentit", {"T4a_lat_R": 70}),
    ("couloir étroit -> freine", {"T4a_lat_L": 70, "T4a_lat_R": 70}),
    ("sol proche -> monte (DNg02 L+R)", {"T4a_ven_L": 80, "T4a_ven_R": 80}),
    ("plafond proche -> descend", {"T4a_dor_L": 80, "T4a_dor_R": 80}),
    ("obstacle devant-gauche -> saccade DNp03, fibre géante", {"LPLC2_L": 150, "LC4_L": 100}),
    ("rotation à droite (haltères) -> contre-braque", {"haltere_R": 50}),
]
MINIFLY_PROGRAM = [
    ("repos (DNg02 tonique)", {}),
    ("paume ouverte : scène monte -> T4c -> VS -> DNg02 -> monte", {"T4c_L": 100, "T4c_R": 100}),
    ("main à droite : mouvement vers la droite -> HS_R -> tourne", {"T4a_R": 100, "T4b_L": 100}),
    ("main qui fonce : looming -> LPLC2/LC4 -> fibre géante", {"LPLC2_L": 200, "LPLC2_R": 200, "LC4_L": 150, "LC4_R": 150}),
    ("main baissée : scène descend -> LPi_v -> DNg02 se tait", {"T4d_L": 100, "T4d_R": 100}),
]


def nav_setup():
    from minifly_nav import POPULATIONS
    from nav_brain import NavBrain
    import yaml
    cfg = yaml.safe_load((HERE.parent / "flybrain_nav" / "nav_config.yaml").read_text())
    brain = NavBrain(cfg["brain"]["lif"])
    c = brain.connectome
    role_of = {n: r for n, _k, _s, r, _note in POPULATIONS}
    layout = build_layout(c.types, c.sides, [role_of[t] for t in c.types.astype(str)], c.weights,
                          notes={n: note for n, _k, _s, _r, note in POPULATIONS}, name="MiniFly-Nav")
    noise = {k: 6.0 for k in c.groups if k.startswith("T4a_")}

    def tick(stim, ms):
        rates = brain.tick({**noise, **stim}, ms)
        return brain.last_counts, rates
    return layout, tick, NAV_PROGRAM


def minifly_setup():
    from flydrones.brain import Brain, build_minifly
    from flydrones.config import load_config
    brain = Brain(build_minifly(), load_config())
    c = brain.connectome
    roles = np.array(["hidden"] * c.n, dtype=object)
    for k in brain.input_specs:
        roles[c.group(k)] = "input"
    for k in brain.output_specs:
        roles[c.group(k)] = "output"
    layout = build_layout(c.types, c.sides, roles, c.weights, name="MiniFly (FlyDrones)")
    noise = {k: 6.0 for k in brain.input_specs if k.startswith("T4")}

    def tick(stim, ms):
        rates = brain.tick({**noise, **stim}, ms)
        return brain.last_counts, rates
    return layout, tick, MINIFLY_PROGRAM


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "nav"
    layout, tick, program = minifly_setup() if which == "minifly" else nav_setup()
    viz = BrainViz(layout).start()
    ms, t, k = 32.0, 0.0, 0
    print("Ctrl+C pour arrêter.")
    try:
        while True:
            label, stim = program[(k // 125) % len(program)]  # 4 s per stimulus
            if k % 125 == 0:
                print(f"[demo] {label}", flush=True)
            t0 = time.perf_counter()
            counts, rates = tick(stim, ms)
            viz.push(counts, t, rates, status=label)
            t += ms / 1000
            k += 1
            time.sleep(max(0.0, ms / 1000 - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        pass
