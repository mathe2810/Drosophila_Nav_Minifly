"""FlyBrain Nav: the MiniFly-Nav connectome flies a Crazyflie through a cave without touching it.

    5 cameras (left/front/right/down/up) -> NavRetina (derotated angular optic flow, looming)
    gyro -> halteres
        -> MiniFly-Nav LIF network (544 neurons, FlyDrones' simulator)
        -> DNg02 L/R (lift, yaw)  DNfwd (forward)  DNslip (sideways)  DNp03 (saccade)  DNp01 (giant fiber)
        -> NavDecoder -> FlyDrones SafetyGovernor -> Bitcraze velocity/height PID -> motors

There is no map, no path planner and no range sensor in the loop: the drone keeps
flying forward because DNfwd is tonically active, and everything else is optic-flow
reflexes. The Crazyflie's range sensors are only used to *measure* clearance.

Keys (click the 3D view first):  L land / take off   R respawn at the start
Environment: FLYNAV_TEST=<seconds> flies that long headless, prints a summary and quits.
controllerArgs: --config other.yaml
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import yaml
from controller import Display, Keyboard, Supervisor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    import flydrones  # noqa: F401
except ImportError:
    sys.path.insert(0, str(HERE.parents[1] / "FlyDrones" / "src"))

from flydrones.motor import FlightCommand  # noqa: E402
from flydrones.safety import SafetyGovernor, Telemetry  # noqa: E402

from minifly_nav import POPULATIONS  # noqa: E402
from nav_brain import NavBrain, NavDecoder  # noqa: E402
from nav_senses import EYES, NavRetina  # noqa: E402
from pid_controller import pid_velocity_fixed_height_controller  # noqa: E402

CRAZYFLIE_MASS = 0.05


class BrainHUD:
    """Scrolling raster of every neuron, grouped by cell type, + motor bars."""

    W, H, LABEL_W = 420, 300, 70

    def __init__(self, d: Display, brain: NavBrain):
        self.d = d
        c = brain.connectome
        types = c.types.astype(str)
        role_of = {n: r for n, _k, _s, r, _note in POPULATIONS}
        self.row = np.zeros(c.n, np.int64)
        self.labels = []
        y = 0
        for name, *_ in POPULATIONS:
            idx = np.flatnonzero(types == name)
            rows = int(np.clip(round(idx.size / 6), 3, 14))
            self.row[idx] = y + (np.arange(idx.size) * rows) // idx.size
            self.labels.append((name, y, rows, role_of[name]))
            y += rows + 1
        self.n_rows = y
        pal = {"input": (240, 201, 76), "hidden": (200, 205, 215), "output": (136, 255, 57)}
        self.color = np.zeros((self.n_rows, 3), np.uint8)
        for name, y0, rows, role in self.labels:
            self.color[y0:y0 + rows] = (141, 77, 255) if name == "DNp01" else pal[role]
        self.raster = np.zeros((self.n_rows, self.W - self.LABEL_W, 3), np.uint8)
        d.setFont("Lucida Console", 8, True)

    def push(self, counts):
        col = np.zeros(self.n_rows, bool)
        col[self.row[counts > 0]] = True
        self.raster[:, :-1] = self.raster[:, 1:]
        self.raster[:, -1] = 0
        self.raster[col, -1] = self.color[col]

    def draw(self, r: dict, cmd: FlightCommand, lines: list[str]):
        img = np.zeros((self.H, self.W, 4), np.uint8)
        img[..., :3] = (20, 12, 8)
        img[..., 3] = 230
        img[: self.n_rows, self.LABEL_W:, :3] = self.raster
        bars = ["DNg02", "DNfwd", "DNslip", "DNp03", "DNp01"]
        y0 = self.n_rows + 4
        for i, b in enumerate(bars):
            for j, s in enumerate("LR"):
                w = int(np.clip(r[f"{b}_{s}"] / 100, 0, 1) * 80)
                x = 120 + j * 150
                img[y0 + i * 11 + 2: y0 + i * 11 + 9, x: x + w, :3] = (136, 255, 57)
        ir = self.d.imageNew(img.tobytes(), Display.BGRA, self.W, self.H)
        self.d.imagePaste(ir, 0, 0, False)
        self.d.imageDelete(ir)
        for name, y, rows, role in self.labels:
            self.d.setColor({"input": 0x4CC9F0, "hidden": 0xC8CDD7, "output": 0x39FF88}[role])
            self.d.drawText(name, 2, y + max(0, rows // 2 - 4))
        self.d.setColor(0xE8EEF5)
        for i, b in enumerate(bars):
            self.d.drawText(f"{b:6s} L{r[b + '_L']:4.0f}", 2 + 52, y0 + i * 11)
            self.d.drawText(f"R{r[b + '_R']:4.0f}", 205 + 52, y0 + i * 11)
        for i, line in enumerate(lines):
            self.d.drawText(line[:70], 2, self.H - 11 * (len(lines) - i))


def main() -> None:
    robot = Supervisor()
    ts = int(robot.getBasicTimeStep())
    dt = ts / 1000.0
    cfg_path = HERE / "nav_config.yaml"
    if "--config" in sys.argv:
        cfg_path = Path(sys.argv[sys.argv.index("--config") + 1])
    cfg = yaml.safe_load(cfg_path.read_text())
    ctl = cfg["control"]
    test_s = float(os.environ.get("FLYNAV_TEST", "0") or 0)

    motors = [robot.getDevice(f"m{i}_motor") for i in range(1, 5)]
    for m in motors:
        m.setPosition(float("inf"))
        m.setVelocity(0.0)
    imu, gps, gyro = (robot.getDevice(n) for n in ("inertial_unit", "gps", "gyro"))
    for dev in (imu, gps, gyro):
        dev.enable(ts)
    cams = {n: robot.getDevice(n) for n in EYES}
    for cdev in cams.values():
        cdev.enable(ts)
    ranges = [robot.getDevice(f"range_{n}") for n in ("front", "left", "back", "right")]
    for rdev in ranges:
        rdev.enable(ts)
    kb = Keyboard()
    kb.enable(ts)
    me = robot.getSelf()
    try:
        me.enableContactPointsTracking(ts, True)
    except AttributeError:
        pass

    brain = NavBrain(cfg["brain"]["lif"])
    decoder = NavDecoder(cfg)
    retina = NavRetina(cams, cfg)
    safety = SafetyGovernor(cfg)
    pid = pid_velocity_fixed_height_controller()
    # FLYBRAIN_HUD=0 skips drawing on the Display: in `--no-rendering` batch runs the queued drawings slow
    # Webots down over time. It has no effect on control (verified: identical trajectories).
    disp = robot.getDevice("brain_display") if os.environ.get("FLYBRAIN_HUD", "1") != "0" else None
    hud = BrainHUD(disp, brain) if disp else None
    c = brain.connectome
    print(f"[flynav] {c.name}: {c.n} neurons, {c.weights.nnz} connections; step {ts} ms", flush=True)
    viz = None
    if os.environ.get("FLYBRAIN_VIZ", "1") != "0":  # live 3D brain in the browser (FLYBRAIN_VIZ=0 to disable)
        sys.path.insert(0, str(HERE.parent / "brainviz"))
        from brainviz import BrainViz, build_layout
        role_of = {n: r for n, _k, _s, r, _note in POPULATIONS}
        viz = BrainViz(build_layout(c.types, c.sides, [role_of[t] for t in c.types.astype(str)], c.weights,
                                    notes={n: note for n, _k, _s, _r, note in POPULATIONS}, name="MiniFly-Nav")).start()

    start_pos = me.getField("translation").getSFVec3f()
    start_rot = me.getField("rotation").getSFRotation()
    v_max, vz_max, yr_max = ctl["v_max"], ctl["vz_max"], ctl["yaw_rate_max"]
    min_h, max_h = cfg["safety"]["min_alt_m"], cfg["safety"]["max_alt_m"]
    phase, phase_t, h_target = "warmup", 0.0, 0.0
    past = None
    tick = 0
    collisions, touching, flips = 0, False, 0
    dist_flown, min_clear = 0.0, 9.0
    ang_prev, laps_rad = None, 0.0
    brain_t0 = None
    cmd = FlightCommand.hover()
    rates = {}
    sp = [0.0, 0.0, 0.0]  # filtered forward / sideways / yaw-rate setpoints

    def respawn(t):
        nonlocal phase, phase_t, h_target, past, pid
        me.getField("translation").setSFVec3f(start_pos)
        me.getField("rotation").setSFRotation(start_rot)
        me.resetPhysics()
        phase, phase_t, h_target, past = "takeoff", t + 1.0, 0.0, None
        pid = pid_velocity_fixed_height_controller()
        sp[:] = [0.0, 0.0, 0.0]

    while robot.step(ts) != -1:
        t = robot.getTime()
        roll, pitch, yaw = imu.getRollPitchYaw()
        x, y, z = gps.getValues()
        if past is None:
            past = (x, y)
        vxg, vyg = (x - past[0]) / dt, (y - past[1]) / dt
        if phase == "brain":
            dist_flown += math.hypot(x - past[0], y - past[1])
        past = (x, y)
        vx = vxg * math.cos(yaw) + vyg * math.sin(yaw)
        vy = -vxg * math.sin(yaw) + vyg * math.cos(yaw)
        yaw_rate = gyro.getValues()[2]
        yaw_dps_cw = -math.degrees(yaw_rate)

        k = kb.getKey()
        while k > 0:
            if k == ord("L"):
                if phase == "brain":
                    phase, phase_t = "landing", t
                elif phase == "landed":
                    phase, phase_t = "takeoff", t
                    safety = SafetyGovernor(cfg)
            elif k == ord("R"):
                respawn(t)
            k = kb.getKey()

        # ---------------- eyes -> brain -> read-out -> safety
        inputs = retina.encode(dt, tuple(gyro.getValues()), yaw_dps_cw)
        rates = brain.tick(inputs, ms=float(ts))
        out = decoder.update(rates, dt)
        raw = FlightCommand(out["throttle"], out["yaw"], out["forward"], out["lateral"], escape=decoder.escape)
        tel = Telemetry(t=t, alt_m=z, yaw_rate_dps=yaw_dps_cw, x_m=x, y_m=y, flying=phase == "brain")
        cmd = safety.filter(raw, tel, dt) if phase == "brain" else FlightCommand.hover(phase)

        fwd = side = yaw_cmd = 0.0
        if phase in ("takeoff", "brain", "landing") and (abs(roll) > 1.2 or abs(pitch) > 1.2):
            flips += 1
            print(f"[flynav] t={t:6.1f} FLIPPED -> respawn", flush=True)
            respawn(t)
        if phase == "warmup":
            if t >= decoder.settle_s + 0.1:
                phase, phase_t = "takeoff", t
        elif phase == "takeoff":
            h_target = float(np.clip((t - phase_t) / ctl["takeoff_s"], 0, 1)) * ctl["takeoff_height_m"]
            if t - phase_t > ctl["takeoff_s"] + 0.5:
                phase = "brain"
                brain_t0 = brain_t0 or t
                print(f"[flynav] t={t:6.1f} brain has the controls", flush=True)
        elif phase == "brain":
            h_target = float(np.clip(h_target + cmd.throttle * vz_max * dt, min_h, max_h))
            target = (cmd.forward * v_max, -cmd.lateral * v_max, -cmd.yaw * yr_max)
            # low-pass the setpoints: the Bitcraze PID differentiates the velocity error,
            # so any step in the setpoint becomes a pitch/roll kick
            k_sp = min(1.0, dt / ctl.get("setpoint_tau_s", 0.2))
            sp = [s_ + k_sp * (tg - s_) for s_, tg in zip(sp, target)]
            fwd, side, yaw_cmd = sp
            if os.environ.get("FLYNAV_PIDTEST"):  # brain-free check of the flight controller
                ph = (t - brain_t0) % 8
                fwd, side, yaw_cmd = (0.3 if ph < 4 else -0.3), 0.0, (0.8 if 2 < ph < 3 else 0.0)
        elif phase == "landing":
            h_target = max(0.0, h_target - 0.4 * dt)
            if z < 0.05:
                phase = "landed"

        if os.environ.get("FLYNAV_DEBUG") and phase == "brain" and brain_t0 and t - brain_t0 < 4:
            print(f"[dbg] t={t:.3f} fwd={fwd:+.2f} side={side:+.2f} yaw={yaw_cmd:+.2f} h*={h_target:.2f} z={z:.2f} "
                  f"roll={roll:+.2f} pitch={pitch:+.2f} vx={vx:+.2f} vy={vy:+.2f} raw={out}", flush=True)
        if phase in ("warmup", "landed"):
            for m in motors:
                m.setVelocity(0.0)
        else:
            mp = pid.pid(dt, fwd, side, yaw_cmd, h_target, roll, pitch, yaw_rate, z, vx, vy)
            for m, s, p in zip(motors, (-1, 1, -1, 1), mp):
                m.setVelocity(s * float(p))

        # ---------------- scoring: collisions, clearance, laps
        if phase == "brain":
            try:
                cps = me.getContactPoints(True)
            except Exception:
                cps = []
            now_touch = len(cps) > 0
            if now_touch and not touching:
                collisions += 1
                print(f"[flynav] t={t:6.1f} COLLISION #{collisions} at ({x:.2f},{y:.2f},{z:.2f})", flush=True)
            touching = now_touch
            rv = [rd.getValue() / 1000.0 for rd in ranges]
            min_clear = min(min_clear, min(rv))
            ang = math.atan2(y, x)
            if ang_prev is not None:
                laps_rad += (ang - ang_prev + math.pi) % (2 * math.pi) - math.pi
            ang_prev = ang
        laps = laps_rad / (2 * math.pi)

        tick += 1
        status = f"{phase}{' ESCAPE' if decoder.escape else ''}"
        if viz:
            viz.push(brain.last_counts, t, rates, {"throttle": cmd.throttle, "yaw": cmd.yaw, "forward": cmd.forward,
                                                   "lateral": cmd.lateral}, status=f"{status} · tours {laps:.2f} · contacts {collisions}")
        if hud:
            hud.push(brain.last_counts)
            if tick % 2 == 0:
                hud.draw(rates, cmd, [
                    f"thr {cmd.throttle:+.2f} yaw {cmd.yaw:+.2f} fwd {cmd.forward:+.2f} lat {cmd.lateral:+.2f}",
                    f"{status} alt {z:.2f} laps {laps:.2f} hits {collisions} dist {dist_flown:.1f} m"])
        if tick % max(1, int(1.0 / dt)) == 0 and phase == "brain":
            L = retina.last
            print(f"[flynav] t={t:6.1f} pos=({x:5.2f},{y:5.2f},{z:4.2f}) v={math.hypot(vx, vy):.2f} "
                  f"flow L/R={L['lat_L']:+.2f}/{L['lat_R']:+.2f} ven/dor={L['ven']:+.2f}/{L['dor']:+.2f} "
                  f"1/ttc L/R={L['ttc_inv_L']:+.2f}/{L['ttc_inv_R']:+.2f} | "
                  f"DNg02 {rates['DNg02_L']:3.0f}/{rates['DNg02_R']:3.0f} fwd {rates['DNfwd_L']:3.0f}/{rates['DNfwd_R']:3.0f} "
                  f"slip {rates['DNslip_L']:3.0f}/{rates['DNslip_R']:3.0f} p03 {rates['DNp03_L']:3.0f}/{rates['DNp03_R']:3.0f} "
                  f"GF {max(rates['DNp01_L'], rates['DNp01_R']):3.0f} | cmd f{cmd.forward:+.2f} l{cmd.lateral:+.2f} "
                  f"y{cmd.yaw:+.2f} t{cmd.throttle:+.2f} {status} laps {laps:.2f} hits {collisions}", flush=True)
        if test_s and brain_t0 and t - brain_t0 >= test_s:
            print(f"[flynav] SUMMARY flight {t - brain_t0:.0f} s | distance {dist_flown:.1f} m | laps {laps:.2f} | "
                  f"collisions {collisions} | flips {flips} | min clearance {min_clear:.2f} m", flush=True)
            robot.simulationQuit(0)
            robot.step(ts)
            return


if __name__ == "__main__":
    main()
