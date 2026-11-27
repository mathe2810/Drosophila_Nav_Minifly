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

These are headless Webots R2025a runs on a CPU-only machine with software rendering (≈0.15× real time). The runs were **stopped early, before the planned 240 s**, so the numbers below are partial. Distance and laps come from the once-per-second position log. "Hits" are any physical contact counted by the supervisor while the brain was flying.

| run | world | config | brain flight time | distance | laps | hits | flips | altitude band | mean speed |
|---|---|---|---|---|---|---|---|---|---|
| A | `flybrain_cave.wbt` (34 rocks, seed 3) | original (`flow_sat` 1.0, loom floor 0.35) | 101 s | ~29 m | 0.65 | **0** | 0 | 0.97–1.35 m | 0.32 m/s |
| B | `flybrain_cave_dense.wbt` (57 rocks, seed 8) | original | 74 s | ~21 m | 0.39 | **2** | 0 | 0.96–1.40 m | 0.32 m/s |
| C | `flybrain_cave_dense.wbt` | **tuned** (current `nav_config.yaml`: `flow_sat` 0.6, loom floor 0.25 / sat 0.8) | 38 s | ~7.5 m | 0.03 | **0** | 0 | 1.04–1.58 m | 0.28 m/s |

What these show:

- **Run A** flew two thirds of the loop with no contact. It went through two 90° corners and past rock outcrops, stalactites and stalagmites. It stayed in the 1.0–1.35 m height band of the 2.2 m cave purely from the ventral/dorsal flow balance.
- **Run B**, the dense cave with the original tuning, hit twice. The analysed hit happened while it was hugging the outer wall after a corner: a hanging rock protruding 0.4 m from the wall produced only weak expansion (1/TTC ≈ 0.43 /s → LPLC2 ≈ 16 Hz). The fix was making the side-flow and looming inputs more sensitive, which gives run C's config.
- **Run C**, the tuned config in the dense cave, had no hits in 38 s. But it was much more cautious: it braked and turned around repeatedly in a cluttered stretch near the start (y ≈ 1–2 m), so it made almost no forward progress. Run C is **too short to conclude** that the tuning fixed the collisions. It only shows the trade-off: more sensitivity means fewer risky approaches but slower exploration.
- **No flips** happened in any of these runs, after the fixes in §4 (rate/command/setpoint smoothing and full derotation). The very first version flipped about 17 times per minute.

To get a complete result, run the headless scoring command above on a machine with a GPU, or just watch it in the Webots window.

## 7. Honest notes and next steps

- **What's engineered.** LPTC_tr, SPD_inh, VNT, DRS_inh, DNfwd and DNslip are functional stand-ins with no single identified fly cell type. The real circuits for flow-based centering and speed control in Drosophila are only partly mapped. Derotation is done in software.
- **Textureless walls are invisible.** Optic flow needs texture, and white walls give no flow. The Bitcraze apartment world has plain walls, so expect the drone to fly into them unless you texture them.
- **It never stops.** The tonic DNfwd drive means it always explores. A hover state would need a second internal state (like the real fly's flight / no-flight switch).
- **Ideas to try next:**
  - Rear eye: backing off is currently blind.
  - Learning: dopamine-like weight changes on collisions, in the style of DOOMFLY.
  - Replace the engineered populations with real MaleCNS cell types (e.g. search the connectome for neurons downstream of lobula-plate T4a that reach descending neurons).
