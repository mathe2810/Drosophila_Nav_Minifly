"""Reference (non-brain) controllers for the cave experiments.

controllerArgs: --mode nobrain | wallfollow

  nobrain     constant forward speed 0.36 m/s at 1.0 m, no reflexes (lower bound). 0.36 m/s is the
              brain's maximum cruise: forward command 0.6 (safety cap) x v_max 0.6 m/s.
  wallfollow  Bitcraze's WallFollowing state machine (controllers/crazyflie_py_wallfollowing,
              imported unchanged) with the same arguments as their sample controller:
              reference distance 0.5 m, max forward 0.3 m/s, direction LEFT using range_right.
              It only sees the 4 horizontal 2-m range sensors.

Takeoff sequence, scoring (contacts, flips -> respawn, laps, min clearance from the 4 range
sensors, distance) and the log format are copied from controllers/flybrain_nav/flybrain_nav.py so
that experiments/run_caves.py parses every controller the same way.
Environment: FLYNAV_TEST=<seconds> of controlled flight, then SUMMARY and quit.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

from controller import Supervisor

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "controllers" / "flybrain_nav"))
sys.path.insert(0, str(ROOT / "controllers" / "crazyflie_py_wallfollowing"))
from pid_controller import pid_velocity_fixed_height_controller  # noqa: E402
from wall_following import WallFollowing  # noqa: E402

SETTLE_S = 1.6          # same as flybrain_nav: decoder.settle_s (1.5) + 0.1
TAKEOFF_S, TAKEOFF_H = 3.0, 1.0
NOBRAIN_SPEED = 0.36


def main() -> None:
    robot = Supervisor()
    ts = int(robot.getBasicTimeStep())
    dt = ts / 1000.0
    mode = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "nobrain"
    test_s = float(os.environ.get("FLYNAV_TEST", "0") or 0)
    motors = [robot.getDevice(f"m{i}_motor") for i in range(1, 5)]
    for m in motors:
        m.setPosition(float("inf"))
        m.setVelocity(0.0)
    imu, gps, gyro = (robot.getDevice(n) for n in ("inertial_unit", "gps", "gyro"))
    for d in (imu, gps, gyro):
        d.enable(ts)
    ranges = {n: robot.getDevice(f"range_{n}") for n in ("front", "left", "back", "right")}
    for d in ranges.values():
        d.enable(ts)
    me = robot.getSelf()
    try:
        me.enableContactPointsTracking(ts, True)
    except AttributeError:
        pass
    wf = WallFollowing(angle_value_buffer=0.01, reference_distance_from_wall=0.5, max_forward_speed=0.3,
                       init_state=WallFollowing.StateWallFollowing.FORWARD)
    print(f"[flynav] baseline controller mode={mode}; step {ts} ms", flush=True)

    start_pos = me.getField("translation").getSFVec3f()
    start_rot = me.getField("rotation").getSFRotation()
    pid = pid_velocity_fixed_height_controller()
    phase, phase_t, h_target, past = "warmup", 0.0, 0.0, None
    tick, collisions, touching, flips = 0, 0, False, 0
    dist_flown, min_clear, ang_prev, laps_rad, brain_t0 = 0.0, 9.0, None, 0.0, None

    def respawn(t):
        nonlocal phase, phase_t, h_target, past, pid
        me.getField("translation").setSFVec3f(start_pos)
        me.getField("rotation").setSFRotation(start_rot)
        me.resetPhysics()
        phase, phase_t, h_target, past = "takeoff", t + 1.0, 0.0, None
        pid = pid_velocity_fixed_height_controller()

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
        rv = {n: d.getValue() / 1000.0 for n, d in ranges.items()}

        fwd = side = yaw_cmd = 0.0
        if phase in ("takeoff", "brain") and (abs(roll) > 1.2 or abs(pitch) > 1.2):
            flips += 1
            print(f"[flynav] t={t:6.1f} FLIPPED -> respawn", flush=True)
            respawn(t)
        if phase == "warmup":
            if t >= SETTLE_S:
                phase, phase_t = "takeoff", t
        elif phase == "takeoff":
            h_target = min(1.0, max(0.0, (t - phase_t) / TAKEOFF_S)) * TAKEOFF_H
            if t - phase_t > TAKEOFF_S + 0.5:
                phase = "brain"
                brain_t0 = brain_t0 or t
                print(f"[flynav] t={t:6.1f} controller has the controls ({mode})", flush=True)
        elif phase == "brain":
            h_target = TAKEOFF_H
            if mode == "nobrain":
                fwd = NOBRAIN_SPEED
            else:
                fwd, side, yaw_cmd, _state = wf.wall_follower(rv["front"], rv["right"], yaw,
                                                               WallFollowing.WallFollowingDirection.LEFT, t)

        if phase == "warmup":
            for m in motors:
                m.setVelocity(0.0)
        else:
            mp = pid.pid(dt, fwd, side, yaw_cmd, h_target, roll, pitch, yaw_rate, z, vx, vy)
            for m, s, p in zip(motors, (-1, 1, -1, 1), mp):
                m.setVelocity(s * float(p))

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
            min_clear = min(min_clear, min(rv.values()))
            ang = math.atan2(y, x)
            if ang_prev is not None:
                laps_rad += (ang - ang_prev + math.pi) % (2 * math.pi) - math.pi
            ang_prev = ang
        laps = laps_rad / (2 * math.pi)
        tick += 1
        if tick % max(1, int(1.0 / dt)) == 0 and phase == "brain":
            print(f"[flynav] t={t:6.1f} pos=({x:5.2f},{y:5.2f},{z:4.2f}) v={math.hypot(vx, vy):.2f} "
                  f"cmd f{fwd:+.2f} l{side:+.2f} y{yaw_cmd:+.2f} {mode} laps {laps:.2f} hits {collisions}", flush=True)
        if test_s and brain_t0 and t - brain_t0 >= test_s:
            print(f"[flynav] SUMMARY flight {t - brain_t0:.0f} s | distance {dist_flown:.1f} m | laps {laps:.2f} | "
                  f"collisions {collisions} | flips {flips} | min clearance {min_clear:.2f} m", flush=True)
            robot.simulationQuit(0)
            robot.step(ts)
            return


if __name__ == "__main__":
    main()
