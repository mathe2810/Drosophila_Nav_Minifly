"""FlyBrain Crazyflie: a FlyDrones connectome pilots the Webots Crazyflie.

This is the FlyDrones closed loop (FlyDrones/src/flydrones/runtime.py) with Webots
as the "drone backend":

    Crazyflie camera ─► Retina (optic flow, looming) ─► InputEncoder (Poisson Hz)
    gyro (yaw rate)  ─► haltere afferents               │
                                                        ▼
                         MiniFly / MaleCNS LIF network (brain.tick)
                                                        │
          DNg02 L/R, DNp03 L/R, DNp01 (giant fiber) rates
                                                        ▼
    MotorDecoder (linear read-out) ─► SafetyGovernor ─► FlightCommand
                                                        ▼
    throttle -> height target, yaw -> yaw-rate, forward -> vx
                     ─► Bitcraze velocity/height PID ─► 4 motors

The brain, retina, encoder, decoder and safety code are imported unchanged from
the `flydrones` package, so this is the same model as the browser demo.

Keys (click the 3D view first):
  1 open palm  (scene drifts up    -> sinking illusion -> climb)
  2 fist       (still scene        -> hold)
  3 / 4        hand left / right   (scene rotates -> optomotor turn)
  5 rush       (expansion          -> LPLC2/LC4 -> giant fiber escape)
  6 drop hand  (scene drifts down  -> rising illusion -> descend)
  0            camera only (no gesture illusion)
  S            swing the swatter at the drone (real looming on the real camera)
  C            toggle cruise (constant forward speed, looming neurons brake it)
  L            land / take off again
  P            poke the giant fiber DNp01 directly (like clicking it in the browser)

controllerArgs (optional): --config file.yaml   --brain data/malecns_brain.npz
Environment: FLYBRAIN_SCRIPT=1 (gestures + swatter) or FLYBRAIN_SCRIPT=cruise runs a scripted test flight and quits.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
from controller import Display, Keyboard, Supervisor

HERE = Path(__file__).resolve().parent
try:
    import flydrones  # noqa: F401
except ImportError:  # use the cloned repo if the package is not pip-installed
    sys.path.insert(0, str(HERE.parents[1] / "FlyDrones" / "src"))

from flydrones.brain import Brain, load_connectome  # noqa: E402
from flydrones.config import load_config  # noqa: E402
from flydrones.motor import FlightCommand, MotorDecoder  # noqa: E402
from flydrones.safety import SafetyGovernor, Telemetry  # noqa: E402
from flydrones.senses import GestureIllusion, GestureState, InputEncoder, Retina  # noqa: E402

from pid_controller import pid_velocity_fixed_height_controller  # noqa: E402


def parse_args(argv: list[str]) -> dict:
    out = {}
    for i, a in enumerate(argv):
        if a in ("--config", "--brain") and i + 1 < len(argv):
            out[a[2:]] = argv[i + 1]
    return out


# ---------------------------------------------------------------------------- HUD
class BrainDisplay:
    """Scrolling spike raster of every MiniFly neuron + descending-neuron bars,
    drawn on a Webots Display overlay (like the Brain panel of the browser demo)."""

    W, H, LABEL_W, RASTER_H = 420, 300, 72, 228

    def __init__(self, display: Display, brain: Brain):
        self.d = display
        c = brain.connectome
        types = c.types.astype(str)
        roles = np.zeros(c.n, np.int8)  # 0 hidden, 1 input, 2 output
        for k in brain.input_specs:
            roles[c.group(k)] = 1
        for k in brain.output_specs:
            roles[c.group(k)] = 2
        order = list(dict.fromkeys(types))  # population order as built
        self.row = np.zeros(c.n, np.int64)
        self.labels = []
        y = 0
        for t in order:
            idx = np.flatnonzero(types == t)
            idx = idx[np.argsort(c.sides.astype(str)[idx], kind="stable")]  # L then R
            rows = int(np.clip(round(idx.size / 3), 6, 20))
            self.row[idx] = y + (np.arange(idx.size) * rows) // idx.size
            self.labels.append((t, y, rows, int(roles[idx].max())))
            y += rows + 1
        self.n_rows = min(y, self.RASTER_H)
        self.row = np.minimum(self.row, self.n_rows - 1)
        palette = {0: (200, 205, 215), 1: (240, 201, 76), 2: (136, 255, 57)}  # BGR: hidden, input (cyan), output (green)
        self.row_color = np.zeros((self.n_rows, 3), np.uint8)
        for t, y0, rows, role in self.labels:
            col = (141, 77, 255) if t == "DNp01" else palette[role]  # giant fiber in pink
            self.row_color[y0: min(y0 + rows, self.n_rows)] = col
        self.raster = np.zeros((self.n_rows, self.W - self.LABEL_W, 3), np.uint8)
        self.d.setFont("Lucida Console", 9, True)

    def push(self, counts: np.ndarray) -> None:
        col = np.zeros(self.n_rows, bool)
        col[self.row[counts > 0]] = True
        self.raster[:, :-1] = self.raster[:, 1:]
        self.raster[:, -1] = 0
        self.raster[col, -1] = self.row_color[col]

    def draw(self, rates: dict, cmd: FlightCommand, status: str) -> None:
        img = np.zeros((self.H, self.W, 4), np.uint8)
        img[..., :3] = (20, 12, 8)
        img[..., 3] = 230
        img[: self.n_rows, self.LABEL_W:, :3] = self.raster
        # descending-neuron bars
        y0 = self.RASTER_H + 6
        bars = [("DNg02_L", 120), ("DNg02_R", 120), ("DNp03_L", 120), ("DNp03_R", 120), ("DNp01_L", 120), ("DNp01_R", 120)]
        for i, (k, full) in enumerate(bars):
            x = self.LABEL_W + (i % 2) * 175
            y = y0 + (i // 2) * 14
            w = int(np.clip(rates.get(k, 0.0) / full, 0, 1) * 110)
            color = (141, 77, 255) if k.startswith("DNp01") else (240, 201, 76) if k.startswith("DNp03") else (136, 255, 57)
            img[y + 2: y + 10, x + 52: x + 52 + w, :3] = color
        ir = self.d.imageNew(img.tobytes(), Display.BGRA, self.W, self.H)
        self.d.imagePaste(ir, 0, 0, False)
        self.d.imageDelete(ir)
        for t, y, rows, role in self.labels:
            if y + 7 <= self.n_rows:
                self.d.setColor(0x39FF88 if role == 2 else 0x4CC9F0 if role == 1 else 0xC8CDD7)
                self.d.drawText(t, 2, y + max(0, rows // 2 - 4))
        self.d.setColor(0xE8EEF5)
        for i, (k, _) in enumerate(bars):
            x = self.LABEL_W + (i % 2) * 175
            y = y0 + (i // 2) * 14
            self.d.drawText(f"{k[:5]}{k[-1]} {rates.get(k, 0):3.0f}", x - 70 if i % 2 == 0 else x - 4, y)
        self.d.drawText(f"thr {cmd.throttle:+.2f} yaw {cmd.yaw:+.2f} fwd {cmd.forward:+.2f}", 2, self.H - 22)
        self.d.drawText(status[:68], 2, self.H - 11)


# ---------------------------------------------------------------------------- swatter
class Swatter:
    """A non-solid checkered paddle swung at the drone camera (real looming)."""

    def __init__(self, robot: Supervisor):
        self.node = robot.getFromDef("SWATTER")
        self.tr = self.node.getField("translation") if self.node else None
        self.rot = self.node.getField("rotation") if self.node else None
        self.active = False
        self.speed = 1.6
        self.hits = self.dodges = 0
        self._hit_this_swing = False

    def swing(self, pos: np.ndarray, yaw: float) -> None:
        if self.tr is None or self.active:
            return
        fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        self.p = pos + 2.2 * fwd
        self.target = pos.copy()
        self.dir = -fwd
        self.travel = 0.0
        self.active = True
        self._hit_this_swing = False
        self.rot.setSFRotation([0, 0, 1, yaw])

    def step(self, dt: float, drone_pos: np.ndarray) -> str | None:
        if not self.active:
            return None
        self.p = self.p + self.dir * self.speed * dt
        self.travel += self.speed * dt
        self.tr.setSFVec3f(self.p.tolist())
        if np.linalg.norm(self.p - drone_pos) < 0.13:
            self._hit_this_swing = True
        if self.travel > 2.5:
            self.active = False
            self.tr.setSFVec3f([0, 0, -3])
            if self._hit_this_swing:
                self.hits += 1
                return "SWATTED"
            self.dodges += 1
            self.speed = min(4.0, self.speed + 0.3)  # every dodge makes the next swing faster
            return "DODGED"
        return None


# ---------------------------------------------------------------------------- gestures
GESTURE_KEYS = {
    ord("1"): "palm", ord("2"): "fist", ord("3"): "left", ord("4"): "right",
    ord("5"): "rush", ord("6"): "drop", ord("0"): "camera",
}


def gesture_state(mode: str, rush_ticks: int) -> GestureState | None:
    if mode == "camera":
        return None
    if mode == "palm":
        return GestureState(True, 1.0, 0.0, 0.0, 0.15, "open")
    if mode in ("fist", "rush"):
        size = 0.15 + 0.07 * (8 - rush_ticks) if (mode == "rush" and rush_ticks > 0) else 0.15
        return GestureState(True, 0.1, 0.0, 0.0, size, "fist")
    if mode == "left":
        return GestureState(True, 0.1, -0.9, 0.0, 0.15, "fist")
    if mode == "right":
        return GestureState(True, 0.1, 0.9, 0.0, 0.15, "fist")
    if mode == "drop":
        return GestureState(False)
    return None


CRAZYFLIE_MASS = 0.05  # kg, from Crazyflie.proto
JUMP_STEPS = 3         # escape impulse is spread over this many control steps

SCRIPTS = {"1": [  # (seconds after the brain takes over, action)
    (0.0, "camera"), (5.0, "palm"), (8.0, "fist"), (11.0, "right"), (15.0, "fist"),
    (18.0, "swat"), (22.0, "swat"), (26.0, "swat"), (30.0, "drop"), (35.0, "quit"),
], "cruise": [(0.0, "camera"), (1.0, "cruise"), (30.0, "quit")]}


# ---------------------------------------------------------------------------- main
def main() -> None:
    robot = Supervisor()
    ts = int(robot.getBasicTimeStep())
    dt = ts / 1000.0
    args = parse_args(sys.argv[1:])
    cfg = load_config(args.get("config", HERE / "webots_flybrain.yaml"))
    if "brain" in args:
        cfg["brain"]["source"] = args["brain"]
    ctl = cfg.get("control", {})
    SCRIPT = SCRIPTS.get(os.environ.get("FLYBRAIN_SCRIPT", ""), [])
    scripted = bool(SCRIPT)

    # devices (same names as Bitcraze's sample controllers)
    motors = [robot.getDevice(f"m{i}_motor") for i in range(1, 5)]
    for m, s in zip(motors, (-1, 1, -1, 1)):
        m.setPosition(float("inf"))
        m.setVelocity(0.0)
    imu, gps, gyro, cam = (robot.getDevice(n) for n in ("inertial_unit", "gps", "gyro", "camera"))
    for dev in (imu, gps, gyro, cam):
        dev.enable(ts)
    kb = Keyboard()
    kb.enable(ts)
    display = robot.getDevice("brain_display")

    # the FlyDrones pipeline, unchanged
    brain = Brain(load_connectome(cfg["brain"]["source"]), cfg)
    retina = Retina.from_config(cfg)
    encoder = InputEncoder(brain.connectome, cfg)
    decoder = MotorDecoder(cfg)
    safety = SafetyGovernor(cfg)
    illusion = GestureIllusion()
    pid = pid_velocity_fixed_height_controller()
    hud = BrainDisplay(display, brain) if display else None
    swatter = Swatter(robot)
    print(f"[flybrain] {brain.connectome.summary()}")
    viz = None
    if os.environ.get("FLYBRAIN_VIZ", "1") != "0":  # live 3D brain in the browser (FLYBRAIN_VIZ=0 to disable)
        sys.path.insert(0, str(HERE.parent / "brainviz"))
        from brainviz import BrainViz, build_layout
        con = brain.connectome
        roles = np.array(["hidden"] * con.n, dtype=object)
        for gname in brain.input_specs:
            roles[con.group(gname)] = "input"
        for gname in brain.output_specs:
            roles[con.group(gname)] = "output"
        viz = BrainViz(build_layout(con.types, con.sides, roles, con.weights, name="MiniFly (FlyDrones)")).start()
    print(f"[flybrain] camera {cam.getWidth()}x{cam.getHeight()}, step {ts} ms, brain dt {brain.net.p.dt} ms")
    print(__doc__.split("Keys")[1].split("controllerArgs")[0])

    v_max, vz_max, yr_max = ctl.get("v_max", 0.5), ctl.get("vz_max", 0.3), ctl.get("yaw_rate_max", 1.6)
    min_h, max_h = cfg["safety"]["min_alt_m"], cfg["safety"]["max_alt_m"]
    warmup_s = decoder.settle_s + 0.1
    phase, phase_t = "warmup", 0.0
    h_target, mode, rush_ticks = 0.0, "camera", 0
    cruise_on = False
    poke_ticks = 0
    past = None
    status = ""
    script_i, t_brain = 0, None
    tick = 0
    cmd = FlightCommand.hover()
    rates: dict = {}
    crashed = False
    was_escaping = False
    jump_steps, jump_dv = 0, np.zeros(3)
    start_pos = robot.getSelf().getField("translation").getSFVec3f()

    while robot.step(ts) != -1:
        t = robot.getTime()
        roll, pitch, yaw = imu.getRollPitchYaw()
        x, y, z = gps.getValues()
        if past is None:
            past = (x, y)
        vxg, vyg = (x - past[0]) / dt, (y - past[1]) / dt
        past = (x, y)
        vx = vxg * math.cos(yaw) + vyg * math.sin(yaw)
        vy = -vxg * math.sin(yaw) + vyg * math.cos(yaw)
        yaw_rate = gyro.getValues()[2]  # rad/s, + = counter-clockwise
        pos = np.array([x, y, z])

        # ---------------- input: keyboard or script
        actions = []
        k = kb.getKey()
        while k > 0:
            actions.append(k)
            k = kb.getKey()
        if scripted and t_brain is not None:
            while script_i < len(SCRIPT) and t - t_brain >= SCRIPT[script_i][0]:
                actions.append(SCRIPT[script_i][1])
                script_i += 1
        for a in actions:
            a = {v: k for k, v in GESTURE_KEYS.items()}.get(a, a) if isinstance(a, str) else a
            if a == "quit":
                print(f"[flybrain] script done: dodges {swatter.dodges}, swatted {swatter.hits}", flush=True)
                robot.simulationQuit(0)
                robot.step(ts)
                return
            elif a in GESTURE_KEYS:
                new = GESTURE_KEYS[a]
                if new == "camera":
                    illusion = GestureIllusion()
                elif new == "drop" and illusion._last_present_t is None:
                    illusion._last_present_t = t  # dropping a hand needs a hand that was there
                if new == "rush":
                    rush_ticks = 8
                mode = new
                print(f"[flybrain] t={t:5.1f}s gesture: {mode}")
            elif a in (ord("S"), "swat"):
                swatter.swing(pos + np.array([0, 0, 0.01]), yaw)
                print(f"[flybrain] t={t:5.1f}s swatter swing at {swatter.speed:.1f} m/s")
            elif a in (ord("C"), "cruise"):
                cruise_on = not cruise_on
                decoder.cruise = ctl.get("cruise", 0.5) if cruise_on else 0.0
                print(f"[flybrain] cruise {'on' if cruise_on else 'off'}")
            elif a == ord("L"):
                if phase == "brain":
                    phase, phase_t = "landing", t
                elif phase == "landed":
                    phase, phase_t, crashed = "takeoff", t, False
                    safety = SafetyGovernor(cfg)
            elif a == ord("P"):
                poke_ticks = 5

        # ---------------- eyes -> brain -> decoder -> safety (FlyDrones loop)
        frame = np.frombuffer(cam.getImage(), np.uint8).reshape(cam.getHeight(), cam.getWidth(), 4)[:, :, :3]
        vision = retina.encode(frame)
        g = gesture_state(mode, rush_ticks)
        if g is not None:
            vision = illusion.apply(vision, g, t)
        rush_ticks = max(0, rush_ticks - 1)
        if mode == "rush" and rush_ticks == 0:
            mode = "fist"
        yaw_rate_dps = -math.degrees(yaw_rate)  # FlyDrones: + = clockwise (right)
        inputs = encoder.encode(vision, yaw_rate_dps)
        if poke_ticks > 0:
            for gname in ("DNp01_L", "DNp01_R"):
                brain.net.inject(brain.connectome.group(gname), 30.0)
            poke_ticks -= 1
        rates = brain.tick(inputs, ms=float(ts))
        raw = decoder.update(rates, dt)
        tel = Telemetry(t=t, alt_m=z, yaw_deg=math.degrees(yaw), yaw_rate_dps=yaw_rate_dps,
                        x_m=x, y_m=y, flying=phase == "brain")
        cmd = safety.filter(raw, tel, dt) if phase == "brain" else FlightCommand.hover(phase)

        # ---------------- command -> setpoints -> Bitcraze PID
        forward = sideways = yaw_cmd = 0.0
        if phase in ("takeoff", "brain", "landing") and (abs(roll) > 1.2 or abs(pitch) > 1.2):
            # flipped: respawn at the start (a flipped Crazyflie's physics is unstable in Webots)
            print(f"[flybrain] t={t:5.1f}s CRASHED (roll {math.degrees(roll):.0f}, pitch {math.degrees(pitch):.0f}) -> respawn")
            me = robot.getSelf()
            me.getField("translation").setSFVec3f(start_pos)
            me.getField("rotation").setSFRotation([0, 0, 1, 0])
            me.resetPhysics()
            crashed, phase, phase_t, h_target, jump_steps, past = True, "takeoff", t + 1.0, 0.0, 0, None
            pid = pid_velocity_fixed_height_controller()
        if phase == "warmup":
            if t >= warmup_s:
                phase, phase_t = "takeoff", t
        elif phase == "takeoff":
            h_target = float(np.clip((t - phase_t) / ctl.get("takeoff_s", 3.0), 0, 1)) * ctl.get("takeoff_height_m", 1.0)
            if t - phase_t > ctl.get("takeoff_s", 3.0) + 0.5:
                phase, t_brain = "brain", t
                print(f"[flybrain] t={t:5.1f}s brain has the controls (resting DNg02 "
                      f"L {decoder.baseline.get('DNg02_L', 0):.0f} Hz, R {decoder.baseline.get('DNg02_R', 0):.0f} Hz)")
        elif phase == "brain":
            if cmd.escape:  # giant-fiber escape: jump up and back (stand-in for a take-off jump)
                if not was_escaping:  # rising edge of the giant fiber: instant jump, like SimDrone.jump()
                    room = max(0.0, max_h - z)
                    up = min(1.0, room / ctl.get("escape_jump_m", 0.45))  # near the ceiling: jump back only
                    h_target = min(max_h, z + ctl.get("escape_jump_m", 0.45))
                    back, vz = ctl.get("escape_jump_back_mps", 0.8), ctl.get("escape_jump_up_mps", 1.2)
                    jump_dv = np.array([-math.cos(yaw) * back, -math.sin(yaw) * back, up * vz])
                    jump_steps = JUMP_STEPS
                forward = -ctl.get("escape_back", 0.8) * v_max
            else:
                h_target += cmd.throttle * vz_max * dt
                forward = cmd.forward * v_max
            h_target = float(np.clip(h_target, min_h, max_h))
            sideways = -cmd.lateral * v_max
            yaw_cmd = -cmd.yaw * yr_max  # FlyDrones + = right; Webots + = counter-clockwise
            if safety.land_requested:
                phase, phase_t = "landing", t
        was_escaping = cmd.escape
        if phase == "landing":
            h_target = max(0.0, h_target - 0.4 * dt)
            if z < 0.05:
                phase = "landed"

        if phase in ("warmup", "landed"):
            for m in motors:
                m.setVelocity(0.0)
            pid = pid_velocity_fixed_height_controller()
        else:
            m1, m2, m3, m4 = pid.pid(dt, forward, sideways, yaw_cmd, h_target, roll, pitch, yaw_rate, z, vx, vy)
            for m, s, p in zip(motors, (-1, 1, -1, 1), (m1, m2, m3, m4)):
                m.setVelocity(s * float(p))

        if jump_steps > 0:  # spread the jump impulse over a few steps; the whole body (rotors too) accelerates
            robot.getSelf().addForce((CRAZYFLIE_MASS * jump_dv / (JUMP_STEPS * dt)).tolist(), False)
            jump_steps -= 1

        # ---------------- swatter, HUD, log
        ev = swatter.step(dt, pos)
        if ev:
            print(f"[flybrain] t={t:5.1f}s {ev}! dodges {swatter.dodges}, swatted {swatter.hits}")
        status = (f"{phase}{' CRASHED' if crashed else ''} | {mode}{' +cruise' if cruise_on else ''}"
                  f" | {illusion.mode if g is not None else 'camera only'}{' | ESCAPE' if cmd.escape else ''}")
        tick += 1
        if viz:
            viz.push(brain.last_counts, t, rates, {"throttle": cmd.throttle, "yaw": cmd.yaw, "forward": cmd.forward,
                                                   "lateral": cmd.lateral}, status=status)
        if hud:
            hud.push(brain.last_counts)
            if tick % 2 == 0:
                hud.draw(rates, cmd, f"alt {z:.2f} m  dodged {swatter.dodges} swatted {swatter.hits}  {status}")
        if tick % max(1, int(0.5 / dt)) == 0 and (scripted or phase == "brain"):
            print(f"[flybrain] t={t:5.1f} alt={z:4.2f} h*={h_target:4.2f} yaw={math.degrees(yaw):6.1f} "
                  f"DNg02 L/R={rates.get('DNg02_L', 0):5.1f}/{rates.get('DNg02_R', 0):5.1f} "
                  f"DNp03 L/R={rates.get('DNp03_L', 0):4.0f}/{rates.get('DNp03_R', 0):4.0f} "
                  f"GF={max(rates.get('DNp01_L', 0), rates.get('DNp01_R', 0)):4.0f} "
                  f"cmd thr={cmd.throttle:+.2f} yaw={cmd.yaw:+.2f} fwd={cmd.forward:+.2f} [{status}] "
                  f"rtf={brain.realtime_factor:.1f}")


if __name__ == "__main__":
    main()
