# FlyDrones → Webots: how it works, how MiniFly was wired, and the Webots port

This file has three parts:

1. **How FlyDrones runs the simulation in the browser**
2. **How the MiniFly connectome was hand-built** (which neurons, which synapses, and why)
3. **The Webots replication** (`worlds/flybrain_crazyflie.wbt` + `controllers/flybrain_crazyflie/`)

---

## 1. How the browser simulation works

### The one idea behind it

The brain never receives a command like "climb" or "turn left". The loop is:

```
camera image ─► fake fly eyes ─► spiking network ─► descending neurons ─► stick commands ─► drone
     ▲                                                                                      │
     └──────────────────────────── the drone moves, so the image changes ◄──────────────────┘
```

Everything is in `FlyDrones/src/flydrones/runtime.py` (`Pilot.tick`), one tick at 20 Hz:

| step | Python file | browser file (`docs/live/engine.js`) | what happens |
|---|---|---|---|
| 1. render | `drones/sim.py` | `RayCamera.render` | a 96×72 grey image from the drone's point of view |
| 2. eyes | `senses/retina.py` | `Retina` | image is split into a **left and right eye**, each a 6×8 grid of "ommatidia". Per cell: brightness, Lucas–Kanade optic flow → `ftb`, `btf`, `up`, `down`. Over the whole field: an affine fit of the flow gives **expansion** → `loom`, `loom_speed` |
| 3. illusions | `senses/gestures.py` | `GestureIllusion` | optional: a hand gesture adds *fake* optic flow (palm → scene drifts up, etc.) |
| 4. encode | `senses/encoder.py` | `Encoder` | each feature value 0..1 × `max_hz` → a **Poisson firing rate** for the neurons of the matching input group. Neuron *k* of a group gets grid cell `k·cells/n` (crude retinotopy) |
| 5. brain | `brain/lif.py` | `Brain.tick` | leaky integrate-and-fire network, dt = 0.5 ms → 100 steps per 50 ms tick |
| 6. decode | `motor/decoder.py` | `Decoder` | rates of DNg02 L/R, DNp03 L/R, DNp01 → `throttle`, `yaw`, `forward` + an escape reflex |
| 7. safety | `safety.py` | `Safety` | clamps, slew limit, floor/ceiling, geofence: always has the last word |
| 8. physics | `drones/sim.py` | `SimDrone.step` | first-order velocity model (like a Tello in stick mode), 4 sub-steps |

### What runs in the browser specifically

- **`docs/index.html`**: the page. It uses an import map to load a **vendored three.js** (`docs/vendor/`). No server-side code is involved, so it runs on GitHub Pages.
- **`docs/live/engine.js`**: a line-by-line **JavaScript port** of the Python modules above (LIF, retina, encoder, illusions, decoder, safety, sim drone). The LIF loop is a plain `for` loop over 850 neurons. Spikes are pushed into a ring buffer `buf[(t % D)·n + post]` that implements the 1.8 ms synaptic delay.
- **`docs/live/minifly.json`**: the brain itself, exported from Python by `tools/export_web_brain.py`. It contains the CSC sparse matrix (`indptr`, `indices`, `data` = signed synapse counts), the population list, the resolved input/output groups and the whole config (LIF parameters, decoder gains, safety limits). Python and JS therefore run *exactly* the same network.
- **`tools/check_web_engine.mjs`**: a CI test that runs the JS engine under Node and checks that it still climbs, holds, escapes and descends like the Python one.
- **`docs/live/app.js`**: the HUD (raster, brain panel), the swat game, clicking neurons (`Brain.poke` adds 150 Hz Poisson input to a population), webcam hands (MediaPipe) and sound.
- **`docs/live/models.js` / `room.js`**: the drone, fly mascot, swatter and bedroom built from three.js primitives.
- **Two things exist only in the browser.** One is the swat game's escape, `SimDrone.jump()`, a direct velocity kick. The other is moving obstacles that the camera sees but the physics ignores.

The camera the brain uses is **not** the pretty three.js render. It is a separate tiny ray-caster (`RayCamera`) that sees striped walls, a checkered floor and boxes. Those textures are what make optic flow measurable.

> ⚠️ In your copy, `FlyDrones/docs/live/minifly.json` is **0 bytes**. The committed version is 41 KB, so the local browser demo can't load its brain. Restore it with
> `cd FlyDrones && git checkout -- docs/live/minifly.json` or regenerate it with `python3 tools/export_web_brain.py`.

---

## 2. How MiniFly was hand-built

MiniFly (`src/flydrones/brain/synthetic.py`) is **not real connectome data**. It is an 850-neuron cartoon of four real fly circuits. It uses real cell-type names, so the same config file can select the same groups in the real 166k-neuron MaleCNS connectome.

### 2.1 The neuron model it plugs into (from the literature)

Shiu et al., *Nature* 2024. Every neuron is a point LIF neuron:

```
dv/dt = (v_rest − v + g + bias) / τm     v_rest = −52 mV, threshold −45 mV, τm = 20 ms
dg/dt = −g / τsyn                         τsyn = 5 ms, refractory 2.2 ms, delay 1.8 ms
spike from neuron j → g_i += 0.275 mV × W[i, j]       (W = signed synapse count)
external input spike  → g_i += 0.275 × 250 = 68.75 mV  (one Poisson spike ≈ forces a spike)
```

So a weight of **W = 1 synapse ≈ 0.275 mV** kick. The gap between rest and threshold is 7 mV. Because g decays with τsyn = 5 ms and v integrates with τm = 20 ms, a single presynaptic spike with W synapses raises v by about 0.275·W·(5/20)… mV. In practice, **a postsynaptic neuron needs a few coincident presynaptic spikes with ~5–15 synapses each to fire**. That is the scale all of MiniFly's weights are chosen on.

### 2.2 Step 1: choose populations (cell type, count, sign)

Each population is created **once per side** (L and R). Its sign is the sign of its neurotransmitter, as in the real connectome: acetylcholine is excitatory, GABA and glutamate are inhibitory, histamine is inhibitory.

| population | n per side | sign | real fly role | why it's in MiniFly |
|---|---|---|---|---|
| `R1-R6` | 96 (2 × 48 cells) | − (histamine) | photoreceptors | brightness input (almost unused) |
| `T4a`, `T4b`, `T4c`, `T4d` | 48 each (one per eye cell) | + | motion detectors: front→back, back→front, up, down (Maisak 2013) | **the optic-flow input**. 48 = 6×8 grid, so one neuron per ommatidium |
| `LPLC2` | 24 | + | looming *size* detector (Ache 2019) | looming input |
| `LC4` | 12 | + | looming *velocity* detector | looming input |
| `haltere` | 16 | + | gyroscope organs | IMU yaw-rate input |
| `LPi_h`, `LPi_v` | 10 each | − (glutamate) | lobula-plate intrinsic inhibitory cells | turn "wrong-direction" motion into inhibition (motion opponency) |
| `HS` | 3 | + | horizontal-system tangential cells (3 per side in the real fly: HSN/HSE/HSS) | sum horizontal motion |
| `VS` | 6 | + | vertical-system tangential cells (real fly: VS1–6) | sum vertical motion |
| `PVLP` | 20 | + | ventrolateral protocerebrum looming integrators | relay looming → DNp03 |
| `LAL_inh` | 12 | − | lateral-accessory-lobe steering inhibition | lets one side *subtract* from the other side |
| `PVLP_inh` | 6 | − | — (invented) | winner-take-all between left and right saccades |
| `DNg02` | 15 | + | descending neurons, a population of ≥15 pairs that sets **wing-stroke amplitude** (Namiki 2022) | **lift and steering output** |
| `DNp03` | 2 | + | looming-evoked **flight saccades** (Curr Biol 2024/25) | evasive turn output |
| `DNp01` | 1 | + | the **giant fiber**: escape takeoff | escape output |

Total: 425 per side × 2 = **850 neurons**.

The counts follow a rule of thumb. **Inputs are wide**: one neuron per eye cell, so the encoder can map retinotopically. **Integrators are narrow**, with small counts like the real fly (3 HS, 6 VS). **Outputs are tiny**: 1 giant fiber, 2 DNp03, and a 15-cell DNg02 population, because Namiki showed DNg02 acts as a graded *population*.

### 2.3 Step 2: wire them with one function

Every synapse comes from a single helper:

```python
connect(pre, post, syn, p=1.0, jitter=0.3)
```

- For each (pre, post) pair, a connection exists with probability **p** (sparse, random, seeded with `seed=7`, so it's reproducible).
- Its synapse count is `round(syn × (1 + 0.3·N(0,1)))`, at least 1. That mimics the variability of EM synapse counts.
- At the end, the count is multiplied by the **sign of the presynaptic population** (Dale's law): `W = count × sign[pre]`.

So a "hand-chosen synapse" is really **a hand-chosen triplet per pathway: mean synapse count, connection probability, and who connects to whom**. 25 pathway types become 4,928 individual connections (31,904 synapses).

### 2.4 Step 3: the four circuits and the reasoning behind each weight

Below, `s` = this side and `o` = the other side. Counts are the mean synapses per connection; p is the connection probability.

#### A. Optomotor turning (horizontal motion → yaw)

```
T4a_s ─(6, p .8)─► HS_s ─(11, p .9)─► DNg02_s            (+)
                    HS_s ─(14, p .9)─► LAL_inh_o ─(12, p .9)─┤ DNg02_o   (−)
T4b_s ─(5, p .5)─► LPi_h_s ─(6, p .8)─┤ HS_s              (motion opponency)
```

- **T4a** in the *right* eye fires when the image moves front-to-back, which for the right eye is **rightward**. It drives **HS_R**.
- **HS_R** excites DNg02_R *and* (through LAL_inh_L) **inhibits DNg02_L**. This is Namiki's finding: rightward visual motion raises right DNg02 and lowers left. The decoder reads `yaw = R − L`, so the result is a **turn to the right, following the motion**. That is the classic optomotor reflex, and it stabilises the drone against unwanted rotation.
- **Why 14 → 12 on the cross-inhibition, but 11 on the direct path?** Inhibition must go through two synapses (HS → LAL_inh → DNg02). Each relay loses spikes, so it needs bigger weights to have a comparable effect.
- **T4b → LPi_h ⊣ HS** is the real lobula-plate opponency: the opposite direction *inhibits* HS instead of just not exciting it.

Measured: `T4a_R` at 100 Hz → DNg02_R 31 → **51 Hz**, DNg02_L stays at 31 Hz.

#### B. Altitude (vertical motion → lift)

```
T4c_s (scene up = sinking) ─(5, p .8)─► VS_s ─(10, p .9)─► DNg02_s     (+)
                                         VS_s ─(6,  p .6)─► DNg02_o     (+, weaker crossing)
T4d_s (scene down = rising) ─(5, p .6)─► LPi_v_s ─(4, p .6)─┤ VS_s
                                          LPi_v_s ─(7, p .7)─┤ DNg02_s   (−, less lift)
```

- If the scene drifts **up**, the fly must be **sinking**. VS then drives DNg02 on **both** sides: more wing-stroke amplitude, so `throttle = (L+R)/2` goes up and the drone climbs.
- If the scene drifts **down** (rising), LPi_v inhibits DNg02 and the drone descends.
- The crossing projection VS_s → DNg02_o is weaker (6 vs 10, p .6 vs .9), so vertical motion seen by only one eye still gives a little yaw. Seen by both eyes, it gives pure lift.

Measured: up on both eyes → DNg02 31 → **70 Hz**. Down on both eyes → **1 Hz**.

#### C. Haltere yaw damping (IMU → counter-steer)

```
haltere_s ─(4, p .7)─► DNg02_o          (+)
haltere_s ─(5, p .7)─► LAL_inh_s ─(4, p .5)─┤ DNg02_s   (−)
```

Rotating toward side s raises DNg02 on the opposite side and lowers it on the same side, which opposes the rotation. The weights are deliberately small (4–5) so the halteres *damp* turns rather than freeze them. Otherwise the drone could never follow a visual turn.

#### D. Looming escape (expansion → saccade + giant fiber)

```
LPLC2_s ─(3, p 1)─► DNp01_s (giant fiber)           ← direct, like Ache et al. 2019
LC4_s   ─(3, p 1)─► DNp01_s
LPLC2_s ─(6, p .7)─► PVLP_s ─(12, p .9)─► DNp03_s ─(20, p 1)─► LAL_inh_s ─┤ DNg02_s
LC4_s   ─(5, p .6)─► PVLP_s
DNp03_s ─(25, p 1)─► PVLP_inh_o ─(40, p 1)─┤ DNp03_o     (winner-take-all)
                      PVLP_inh_o ─(3, p .5)─┤ PVLP_o
```

- **Giant fiber.** The weights are only 3 synapses, but *every* one of the 24 LPLC2 + 12 LC4 cells connects (p = 1). The GF fires only when **many looming cells fire together**, so one noisy cell isn't enough. This is the real logic of the GF as a coincidence detector.
- **DNp03 saccade.** The threatened side's DNp03 strongly (20) excites the same side's LAL_inh. That silences the same side's DNg02, so `yaw = R − L` points **away from the threat**.
- **Winner-take-all.** With a head-on threat both eyes loom equally, but a fly must still pick one direction. Each DNp03 drives the *other* side's PVLP_inh at 25, which inhibits the other DNp03 at **40**: the biggest weight in the network. Whichever side spikes first wins. This circuit is engineered and doesn't come from a paper.

Measured: looming on the left eye only → DNp03_L **88 Hz**, DNp03_R 0, GF_L 71 Hz, DNg02_L drops to 8 Hz (turn right, away).

#### E. A leftover

`R1-R6 (first 2 rows = dorsal) → PVLP` with weight 1 at p = .05 is almost nothing. Photoreceptors are histaminergic (inhibitory), so this connection mostly exists so that the brightness input is wired at all.

### 2.5 Step 4: the engineered parts that aren't synapses

These were tuned by hand so the loop works. They live in `defaults.yaml`, not in the wiring:

| knob | value | why |
|---|---|---|
| `brain.bias` DNg02_L/R | **+9 mV** tonic | "I am flying" drive. Rest is −52 mV and threshold −45 mV, so +9 mV makes DNg02 fire spontaneously at ~**31 Hz**. Without it, a still scene gives silence, and inhibition (descend) would have nothing to subtract from |
| `max_hz` inputs | T4 120, LPLC2 200, LC4 150, haltere 50 | input strength per channel |
| decoder `throttle` | 0.022 × (½L + ½R − baseline) | 40 Hz above rest ≈ full throttle |
| decoder `yaw` | 0.05 × (R − L + 0.8·DNp03_L − 0.8·DNp03_R) | |
| escape | GF EMA > 20 Hz → 0.7 s climb | |
| baseline | measured during the first 1.5 s ("settling") | the decoder subtracts each neuron's resting rate |

### 2.6 How they most likely tuned it (the design loop)

1. Write the pathway as an arrow diagram from the papers (the ASCII diagrams above are in `docs/SCIENCE.md`).
2. Pick the smallest population sizes that keep the real names.
3. Pick a mean synapse count so that **one stage of relay fires its target at a sensible rate**: ~5–6 for wide inputs converging onto few cells, 10–14 for single relays to the outputs, 20–40 for "must win" inhibition.
4. Run `flydrones inspect`: poke each input group and check the motor neurons respond with the right sign (the table in §2.4).
5. Close the loop in the simulator (`flydrones demo`) and adjust decoder gains, not wiring, until climb / hold / turn / escape / descend look right. The CI test `check_web_engine.mjs` locks that behaviour in.

To reproduce the measurements yourself:

```python
from flydrones.brain import Brain, build_minifly
from flydrones.config import load_config
b = Brain(build_minifly(), load_config())
b.tick({}, 500)                                   # settle
print(b.tick({"T4c_L": 100, "T4c_R": 100}, 1000))  # scene moving up → DNg02 ↑
```

---

## 3. The Webots replication

### Files added

```
worlds/flybrain_crazyflie.wbt            textured 6×6×2.7 m room, chair, swatter, Crazyflie (supervisor) + brain Display
worlds/textures/flybrain_*.png           wall and checker textures (optic flow needs texture!)
controllers/flybrain_crazyflie/
  flybrain_crazyflie.py                  the closed loop + HUD + swatter + scripted tests
  webots_flybrain.yaml                   overrides of FlyDrones' defaults.yaml
  pid_controller.py                      Bitcraze's velocity/height PID (copied from crazyflie_py_wallfollowing)
```

### What maps to what

| FlyDrones | Webots |
|---|---|
| `SimDrone.frame()` / `RayCamera` | Crazyflie `camera` (324×324, FOV 0.87 rad), BGRA → BGR → `Retina` (96×96 to keep the square aspect) |
| `telemetry().yaw_rate_dps` → haltere | `gyro` z, sign flipped (FlyDrones: + = clockwise) |
| altitude, x, y | `gps` |
| `drone.send(cmd)` | like FlyDrones' real Crazyflie adapter: `throttle` integrates a **height target** (0.3 m/s at 1.0), `yaw` → yaw-rate setpoint (±1.6 rad/s), `forward` → vx (0.5 m/s), fed to **Bitcraze's PID** → 4 motors |
| warm-up / settle | 1.6 s on the ground with motors off (the decoder measures resting rates), then a 3 s PID-only takeoff to 1 m, then the brain takes over |
| brain, retina, encoder, decoder, safety | **imported unchanged** from the `flydrones` package |
| browser Brain panel | a Webots `Display` overlay: a scrolling spike raster of all 850 neurons grouped by cell type (cyan = input, white = hidden, green = output, pink = giant fiber), plus DN rate bars |
| browser swat game | `S` swings a non-solid checkered paddle at the drone camera. This is real looming on the real camera image |
| `SimDrone.jump()` | on the giant fiber's rising edge: height target +0.45 m **plus** a short supervisor `addForce` kick (1.2 m/s up, 0.8 m/s back) |

### Running it

1. Open `worlds/flybrain_crazyflie.wbt` in Webots R2025a and press play.
2. **Click the 3D view** so it gets keyboard focus.
3. Use these keys:

| key | what it does |
|---|---|
| `1` | open palm: the scene drifts up → climb |
| `2` | fist: hold |
| `3` / `4` | hand left / right: optomotor turn |
| `5` | rush: illusory looming → escape |
| `6` | drop hand: descend |
| `0` | camera only (pure closed loop, no illusions) |
| `S` | swing the swatter (gets faster after each dodge) |
| `C` | toggle cruise: it flies forward, and looming from the chair or walls brakes it or makes it jump over |
| `L` | land / take off again |
| `P` | poke the giant fiber directly |

The console prints the DN rates and commands twice a second.

To use the **real MaleCNS connectome**, build it with FlyDrones (`flydrones download malecns && flydrones build-brain --core-hops 3 --out data/malecns_brain.npz`). Then set the Crazyflie's `controllerArgs` to `["--brain", "/abs/path/malecns_brain.npz"]`. At full size it will run slower than real time in Python.

Headless test runs (each one quits by itself):

```bash
FLYBRAIN_SCRIPT=1      xvfb-run -a webots --batch --mode=fast --stdout --minimize worlds/flybrain_crazyflie.wbt   # gestures + 3 swats
FLYBRAIN_SCRIPT=cruise xvfb-run -a webots --batch --mode=fast --stdout --minimize worlds/flybrain_crazyflie.wbt   # cruise at the chair
```

### What the test flights showed (Webots R2025a, MiniFly)

| phase | DNg02 L/R (Hz) | drone |
|---|---|---|
| hold (camera only) | 31 / 31 (rest) | holds 1.0 m |
| palm, 3 s | ~60 / ~60 | climbs 1.0 → 1.78 m |
| fist | 31 / 31 | holds |
| hand right, 4 s | R > L | yaws right by about 32° |
| swatter ×3 (1.6 / 1.9 / 2.2 m/s) | GF 62–94 Hz, DNp03 62–78 Hz | dodged, dodged, swatted (near the ceiling, no room to jump) |
| drop hand | 0 / 0 | descends at 0.18 m/s |
| cruise at the chair | DNp03_L 62 Hz, GF 31 Hz at ~0.3 m | jumps from 1.0 to 1.5 m and clears the 1.2 m chair |

The brain runs at **~9× real time** in Webots.

### Honest differences from the browser version

- **Physics.** The Webots Crazyflie is a real rigid body with a cascaded PID, not a first-order velocity model. Pitching forward to cruise tilts the camera, which looks like vertical optic flow to the fly, so there is some small altitude wobble in cruise.
- **Looming timing.** The retina detects looming from the *expansion rate*. That means the giant fiber fires at a roughly constant time-to-contact (~0.2–0.3 s), too late for the PID alone to move the drone. The escape therefore adds a supervisor force kick, the Webots equivalent of the browser's `SimDrone.jump()`. That kick is game engineering, not brain output.
- **Crash respawn.** A flipped Crazyflie becomes numerically unstable in Webots, so a flip (roll or pitch > 69°) respawns the drone at the start.
- **Narrower eyes.** The Crazyflie camera sees 50°, while the browser ray camera sees 82°.
