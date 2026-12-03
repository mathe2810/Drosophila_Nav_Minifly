# MiniFly-Nav: a fly connectome that explores a cave without crashing

MiniFly (FlyDrones) can climb, hold, turn and escape, but only reflexively:
- it only sees forward,
- it only steers with DNg02,
- it never decides to *go* anywhere.

**MiniFly-Nav** is a bigger hand-wired connectome with more eyes and more outputs. It flies laps of a cave on optic-flow reflexes alone. There is **no map, no path planner and no range sensor in the loop**. The Crazyflie's range sensors are only used to *score* the flight.

```
worlds/make_cave.py                 procedural cave generator  →  worlds/flybrain_cave*.wbt
controllers/flybrain_nav/
  minifly_nav.py                    THE CONNECTOME (all populations + every connection rule)
  nav_senses.py                     5 cameras → angular optic flow → Poisson rates
  nav_brain.py                      LIF network (FlyDrones' simulator) + linear read-out
  probe_nav.py                      poke each input, print the motor response (no Webots needed)
  flybrain_nav.py                   Webots controller: loop, HUD, collision/lap scoring
  nav_config.yaml                   every gain and threshold
```

## 1. The idea: four tricks real insects use

| trick | what the insect measures | why it works | literature |
|---|---|---|---|
| **centering** | front-to-back flow on the left eye vs the right eye | flow from a wall = speed / distance, so the faster side is the closer wall | Srinivasan et al. 1991 (bees); Drosophila do the same in tunnels |
| **speed control** | total sideways flow | narrow passage = lots of flow = slow down | David 1982; Fry, Rohrseitz, Straw & Dickinson 2009 |
| **altitude** | ventral flow (floor) vs dorsal flow (ceiling) | the closer surface streams faster, so move away from it | Baird et al. 2005/2010 (bees) |
| **obstacle ahead** | expansion of the front image (LPLC2, LC4) | expansion rate = 1 / time-to-contact | Ache et al. 2019; DNp03 saccades, Curr Biol 2024/25 |

All four need translational flow, which only exists because the fly keeps moving. So the drone gets a tonic **"keep flying forward"** drive, just as MiniFly's DNg02 gets a tonic "I am flying" drive. Everything else is brakes and steering.

## 2. Eyes

Five 64×48 cameras with a 90° field of view are mounted in the Crazyflie's `extensionSlot`:
- left, front and right give a ~270° panorama (a real fly sees ~330°),
- down and up give the ventral and dorsal fields.

`nav_senses.py` does three things:
1. Runs Lucas–Kanade flow per "ommatidium" cell: 4×6 cells per camera.
2. Converts the flow to **rad/s**. Physical units let us set the input gains from geometry. At 0.3 m/s, a wall 1 m away streams past at 0.3 rad/s. An object 1 m ahead expands at 0.3 /s, i.e. a time-to-contact of 3.3 s.
3. **Derotates** (engineering). It subtracts the image motion that the gyro-measured body rotation alone would cause, so only translational (distance-carrying) flow reaches the T4 inputs. This was essential: without it, the Crazyflie's own pitching looked like the floor rushing up.

## 3. The connectome (`minifly_nav.py`)

There are **584 neurons, 7,201 connections and 53,990 synapses**, built with the same rules as MiniFly:
- `connect(pre, post, mean_synapses, probability)`,
- ±30 % synapse-count jitter,
- the sign comes from the presynaptic transmitter.

Per side:

| group | n | real? | role |
|---|---|---|---|
| `T4a_front`, `T4a_lat`, `T4a_ven`, `T4a_dor` | 24, 48, 24, 24 | T4a in different parts of the visual field | front-to-back flow, 2 neurons per eye cell |
| `LPLC2`, `LC4` | 24, 12 | ✔ | looming size / speed |
| `haltere` | 16 | ✔ | gyroscope |
| `LPTC_tr` | 16 | engineered | "how close is the wall on my side" |
| `SPD_inh` | 8 | engineered, inhibitory | speed governor |
| `VNT` / `DRS_inh` | 12 / 12 | engineered | floor close → lift / ceiling close → less lift |
| `PVLP`, `LAL_inh`, `PVLP_inh` | 20, 12, 6 | as in MiniFly | looming relay, steering inhibition, left/right winner-take-all |
| **`DNg02`** | 15 | ✔ | lift (L+R) and yaw (R−L) |
| **`DNp03`** | 2 | ✔ | saccade away from a threat |
| **`DNp01`** | 1 | ✔ (giant fiber) | emergency: back off |
| **`DNfwd`** | 10 | **new output**, engineered | forward thrust (tonic +9 mV, like DNg02) |
| **`DNslip`** | 6 | **new output**, engineered | sideslip (`DNslip_R` → move right) |

### Wiring (s = this side, o = other side)

```
CENTERING     T4a_lat_s ─5─► LPTC_tr_s ─14─► DNslip_o            sidestep away from the wall
              T4a_front_s ─3─┘          ─5──► DNg02_o             yaw away …
                                        ─12─► LAL_inh_s ─10─┤ DNg02_s   … (own side down)
SPEED                                   ─12─► SPD_inh_s ─8─┤ DNfwd_s, DNfwd_o
ALTITUDE      T4a_ven_s ─8─► VNT_s ─10/7─► DNg02_s/o          floor close → climb
              T4a_dor_s ─8─► DRS_inh_s ─10/7─┤ DNg02_s/o      ceiling close → descend
OBSTACLE      LPLC2_s, LC4_s ─6/5─► PVLP_s ─12─► DNp03_s ─20─► LAL_inh_s  (saccade away)
                                     PVLP_s ─8─► SPD_inh_s                (brake)
              DNp03_s ─30─► DNslip_o                                       (sidestep away)
              DNp03_s ─60─► PVLP_inh_o ─60─┤ DNp03_o                       (pick ONE side)
              LPLC2_s, LC4_s ─3 (p=1)─► DNp01_s                            (giant fiber)
DAMPING       haltere_s ─4─► DNg02_o ; haltere_s ─5─► LAL_inh_s
```

### How the weights were chosen: the synaptic budget

With Shiu et al.'s parameters, one presynaptic spike with `w` synapses adds `0.275·w` mV to the conductance. That conductance decays with τsyn = 5 ms. So a population firing at a total rate `R` (spikes/s, summed over all presynaptic partners) holds the target about

```
ΔV ≈ R × w × 0.275 mV × 0.005 s
```

above rest. A silent neuron needs ΔV > 7 mV to fire. A neuron with the +9 mV tonic bias is already 2 mV over threshold, so any input moves it.

The first version of the wall circuit failed this test. LPTC_tr→DNslip gave ΔV ≈ 4 mV, so DNslip never fired. Growing LPTC_tr from 8 to 16 cells and raising the synapses from 9 to 14 brought it to ~12 mV. Every pathway is sized this way.

MiniFly's own winner-take-all (25/40 synapses) doesn't actually pick a side for a dead-ahead obstacle: both DNp03 fire. MiniFly-Nav uses 60/60, so one side wins.

### Measured responses (`python3 controllers/flybrain_nav/probe_nav.py`, Hz)

| stimulus | DNg02 L / R | DNfwd | DNslip L / R | DNp03 L / R | GF |
|---|---|---|---|---|---|
| rest | 31 / 31 | 31 | 0 / 0 | 0 / 0 | 0 |
| wall on the left | **4 / 54** → yaw right | **14** slower | 0 / **43** → move right | 0 / 0 | 0 |
| wall on the right | **53 / 6** → yaw left | **13** | **42** / 0 → move left | 0 / 0 | 0 |
| narrow corridor (both) | 30 / 32 | **1** brake | 44 / 43 (cancel) | 0 / 0 | 0 |
| floor close | **69 / 70** climb | 31 | 0 / 0 | 0 / 0 | 0 |
| ceiling close | **1 / 1** descend | 31 | 0 / 0 | 0 / 0 | 0 |
| obstacle ahead-left | 26 / 31 → right | **1** | 0 / 17 → right | **79** / 0 | 61 |
| obstacle dead ahead | 28 / 31 | **1** | 0 / 15 | **76 / 10** (one side wins) | 57 |
| yawing right (haltere) | 48 / 31 → counter-yaw | 31 | 0 / 0 | 0 / 0 | 0 |

## 4. From spikes to motors

`nav_brain.NavDecoder` is a transparent linear read-out:
- **Rates:** spike counts smoothed over ~120 ms. A 32 ms tick only holds ~10 DNfwd spikes, and that noise flipped the drone in the first version.
- **Axes:**
  - `throttle = 0.02·(mean DNg02 − rest)`
  - `yaw = 0.025·(DNg02_R − DNg02_L) + 0.012·(DNp03_L − DNp03_R)`
  - `forward = 0.03·(mean DNfwd − 8 Hz)`. The tonic DNfwd activity *is* the cruise; silencing DNfwd means backing off.
  - `lateral = 0.015·(DNslip_R − DNslip_L)`
- **Giant fiber:** smoothed DNp01 > 45 Hz → back off for 0.6 s. This replaces MiniFly's jump, which is the wrong reflex in a cave.

After the read-out, the command goes through FlyDrones' `SafetyGovernor` (limits, 0.35–1.9 m altitude band), then a low-pass on the setpoints, then Bitcraze's velocity/height PID. That PID differentiates the velocity error, so setpoints must be smooth.

## 5. Running it

```bash
python3 worlds/make_cave.py                                   # default cave (seed 3)
python3 worlds/make_cave.py --seed 8 --density 1.7 --out worlds/flybrain_cave_dense.wbt
python3 controllers/flybrain_nav/probe_nav.py                 # check the wiring
```

Open `worlds/flybrain_cave.wbt` in Webots and press play.
- The brain settles for 1.5 s on the ground, takes off, then flies.
- The HUD shows every neuron's spikes grouped by cell type, plus the five DN output pairs and the lap and collision counters.
- Keys: `L` land / take off, `R` respawn.
- The ceiling is a single-sided surface: the drone sees it from below, and you look in through it from above.

Headless scoring run:

```bash
FLYNAV_TEST=240 xvfb-run -a webots --batch --mode=fast --no-rendering --stdout --minimize worlds/flybrain_cave.wbt
# → [flynav] SUMMARY flight … | distance … m | laps … | collisions … | flips … | min clearance … m
```

## 6. Results

The full, reproducible results are in [results/SUMMARY.md](../results/SUMMARY.md). Every number there is regenerated from the raw CSVs by `python3 experiments/make_summary.py`, and every CSV by one command in `experiments/`. In brief: Webots R2025a, GPU rendering, 240 s of flight per run, 5 normal and 5 dense caves.

| controller | caves | contacts (runs with 0) | flips | net loop progress (m) | min clearance (m) |
|---|---|---|---|---|---|
| MiniFly-Nav, original gains | normal / dense | 5/5 / 5/5 | 0 | 25.5 ± 18.0 / 28.5 ± 9.9 | 0.30 / 0.16 |
| MiniFly-Nav, tuned gains (`nav_config.yaml`) | normal / dense | 5/5 / 5/5 | 0 | 7.0 ± 5.0 / 4.0 ± 1.8 | 0.31 / 0.29 |
| Bitcraze wall-follower (range sensors) | normal / dense | 5/5 / 4/5 | 0 | 52.3 ± 4.8 / 35.2 ± 14.9 | 0.15 / 0.10 |
| No brain (constant speed) | normal / dense | 0/5 / 0/5 | 0 | stuck at the first obstacle | 0.05 |

What this shows:

- **Collisions.** The brain never touched the cave in 20 runs of 240 s (both gain sets) and never flipped.
- **Progress.** It explores much less efficiently than the range-sensor wall-follower. It flies about 75 m per run, but much of that is lateral zig-zag. The original gains make more net progress around the loop than the tuned ones, which are more cautious: they keep more clearance in dense caves but often turn back.
- **Sensitivity.** In the sensitivity grid, progress rises with `flow_sat_rad_s` (≥ 0.8) and `loom_floor_per_s`, at a cost of fewer than one contact per run (n = 3).
- **Reflexes.** The reflex probe passes 8/8 criteria on 30 networks (10 wirings × 3 LIF seeds), and each lesion removes exactly the reflexes of its pathway.

The limitations are in the same file:
- contacts are counted as onsets, not time in contact;
- clearance only uses the horizontal sensors;
- runs are deterministic, so n = number of caves;
- only one wiring has flown.

## 7. Honest notes and next steps

- **What's engineered.** LPTC_tr, SPD_inh, VNT, DRS_inh, DNfwd and DNslip are functional stand-ins with no single identified fly cell type. The real circuits for flow-based centering and speed control in Drosophila are only partly mapped. Derotation is done in software.
- **Textureless walls are invisible.** Optic flow needs texture, and white walls give no flow. The Bitcraze apartment world has plain walls, so expect the drone to fly into them unless you texture them.
- **It never stops.** The tonic DNfwd drive means it always explores. A hover state would need a second internal state (like the real fly's flight / no-flight switch).
- **Next steps:** see [FUTURE_WORK.md](FUTURE_WORK.md): reinforcement learning on the connectome, stronger evaluation, rear eye, real cell types.
