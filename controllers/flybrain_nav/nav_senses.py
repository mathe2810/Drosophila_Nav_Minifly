"""Five cameras -> fly-eye features -> Poisson rates for MiniFly-Nav's input groups.

Eyes (all 90 deg FOV, mounted on the Crazyflie):
    eye_left  eye_front  eye_right   ~270 deg horizontal panorama (a fly sees ~330 deg)
    eye_down, eye_up                  ventral / dorsal fields

Per camera we compute Lucas-Kanade optic flow on a coarse grid of "ommatidia" and convert
pixels/frame into **angular velocity (rad/s)**. Physically meaningful units let us
choose input saturation from geometry: when flying at speed v, a wall at distance d
seen side-on streams past at v/d rad/s, and something straight ahead expands at
v/d per second = 1 / time-to-contact.

Derotation (ENGINEERING): the gyro-predicted rotational flow is subtracted, so the
eyes only report translational flow (which carries distance). Flies do part of this
with haltere and efference-copy signals; here it is done in software.
"""

from __future__ import annotations

import math

import numpy as np

from minifly_nav import DORSAL_HALF, FRONT_HALF, LATERAL, T4_PER_CELL, VENTRAL_HALF

EYES = ("eye_left", "eye_front", "eye_right", "eye_down", "eye_up")


def _gray(bgra: bytes, w: int, h: int) -> np.ndarray:
    a = np.frombuffer(bgra, np.uint8).reshape(h, w, 4)[:, :, :3].astype(np.float32)
    return (a @ np.array([0.114, 0.587, 0.299], np.float32)) / 255.0


def _blur(img: np.ndarray) -> np.ndarray:
    p = np.pad(img, 1, mode="edge")
    return (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0


class FlowCamera:
    """Lucas-Kanade flow on a rows x cols grid, output in rad/s (+x = image right, +y = image down)."""

    def __init__(self, w: int, h: int, fov: float, rows: int, cols: int):
        self.w, self.h, self.rows, self.cols = w, h, rows, cols
        self.f = (w / 2) / math.tan(fov / 2)  # focal length in pixels
        self.rh, self.cw = h // rows, w // cols
        # angle of each cell centre and d(angle)/d(pixel) there
        uc = (np.arange(cols) + 0.5) * self.cw - w / 2
        vc = (np.arange(rows) + 0.5) * self.rh - h / 2
        self.ax = np.arctan(uc / self.f)[None, :].repeat(rows, 0)   # horizontal angle, + right
        self.ay = np.arctan(vc / self.f)[:, None].repeat(cols, 1)   # vertical angle, + down
        self.kx = (self.f / (self.f**2 + uc**2))[None, :].repeat(rows, 0)
        self.ky = (self.f / (self.f**2 + vc**2))[:, None].repeat(cols, 1)
        self.prev = None

    def flow(self, img: np.ndarray, dt: float):
        img = _blur(img)
        prev = self.prev if self.prev is not None else img
        self.prev = img
        Iy, Ix = np.gradient(0.5 * (img + prev))
        It = img - prev
        R, C, rh, cw = self.rows, self.cols, self.rh, self.cw

        def cells(a):
            return a[: R * rh, : C * cw].reshape(R, rh, C, cw).transpose(0, 2, 1, 3).reshape(R, C, -1)

        ix, iy, it = cells(Ix), cells(Iy), cells(It)
        sxx, syy, sxy = (ix * ix).sum(-1) + 1e-4, (iy * iy).sum(-1) + 1e-4, (ix * iy).sum(-1)
        sxt, syt = (ix * it).sum(-1), (iy * it).sum(-1)
        det = sxx * syy - sxy**2
        vx = np.clip((-syy * sxt + sxy * syt) / det, -3, 3)
        vy = np.clip((sxy * sxt - sxx * syt) / det, -3, 3)
        energy = sxx + syy
        tex = np.clip(energy / (np.median(energy) + 1e-6), 0, 1)
        return vx * self.kx / dt * tex, vy * self.ky / dt * tex, tex


def _slope(v: np.ndarray, x: np.ndarray, w: np.ndarray) -> float:
    sw = w.sum() + 1e-6
    xm, vm = (w * x).sum() / sw, (w * v).sum() / sw
    return float((w * (x - xm) * (v - vm)).sum() / ((w * (x - xm) ** 2).sum() + 1e-6))


class NavRetina:
    def __init__(self, cams: dict, cfg: dict):
        v = cfg["vision"]
        self.cfg = v
        self.cams = cams
        shape = {"eye_front": (FRONT_HALF[0], 2 * FRONT_HALF[1]), "eye_left": LATERAL, "eye_right": LATERAL,
                 "eye_down": (VENTRAL_HALF[0], 2 * VENTRAL_HALF[1]), "eye_up": (DORSAL_HALF[0], 2 * DORSAL_HALF[1])}
        self.flow = {n: FlowCamera(c.getWidth(), c.getHeight(), c.getFov(), *shape[n]) for n, c in cams.items()}
        self.e_prev = {"L": 0.0, "R": 0.0}
        self.e_ema = {"L": 0.0, "R": 0.0}
        self.last: dict = {}

    def encode(self, dt: float, gyro: tuple[float, float, float], yaw_rate_dps_cw: float) -> dict[str, np.ndarray]:
        """gyro: body rates (p roll, q pitch, r yaw) in rad/s, Webots FLU axes (+r = counter-clockwise)."""
        v = self.cfg
        p, q, r = gyro
        F = {}
        for n, cam in self.cams.items():
            fx, fy, tex = self.flow[n].flow(_gray(cam.getImage(), cam.getWidth(), cam.getHeight()), dt)
            fc = self.flow[n]
            # subtract the image motion that the body rotation alone would cause
            # (pinhole small-angle model, derived per camera orientation)
            if n == "eye_front":
                rx, ry = r + p * fc.ay, -q - p * fc.ax
            elif n == "eye_left":
                rx, ry = r - q * fc.ay, p + q * fc.ax
            elif n == "eye_right":
                rx, ry = r + q * fc.ay, -p - q * fc.ax
            elif n == "eye_down":
                rx, ry = p - r * fc.ay, -q + r * fc.ax
            else:  # eye_up
                rx, ry = -p + r * fc.ay, -q - r * fc.ax
            F[n] = (fx - rx * tex, fy - ry * tex, tex)

        sat, floor_ = v["flow_sat_rad_s"], v["flow_floor_rad_s"]
        t4 = lambda x: v["t4_max_hz"] * np.clip((x - floor_) / sat, 0, 1)  # noqa: E731
        rep = lambda grid: np.repeat(grid.reshape(-1), T4_PER_CELL)  # noqa: E731
        hc = FRONT_HALF[1]
        fx, fy, tex = F["eye_front"]
        rates = {
            # front-to-back = away from the midline: leftward on the left half, rightward on the right half
            "T4a_front_L": rep(t4(-fx[:, :hc])), "T4a_front_R": rep(t4(fx[:, hc:])),
            "T4a_lat_L": rep(t4(-F["eye_left"][0])), "T4a_lat_R": rep(t4(F["eye_right"][0])),
            # ventral: image top = forward, floor streams down the image; dorsal: ceiling streams up
            "T4a_ven_L": rep(t4(F["eye_down"][1][:, :VENTRAL_HALF[1]])), "T4a_ven_R": rep(t4(F["eye_down"][1][:, VENTRAL_HALF[1]:])),
            "T4a_dor_L": rep(t4(-F["eye_up"][1][:, :DORSAL_HALF[1]])), "T4a_dor_R": rep(t4(-F["eye_up"][1][:, DORSAL_HALF[1]:])),
        }
        # looming: expansion rate (1/s = 1/time-to-contact) in each half of the front eye
        fc = self.flow["eye_front"]
        for s, sl in (("L", slice(0, hc)), ("R", slice(hc, 2 * hc))):
            e = 0.5 * (_slope(fx[:, sl], fc.ax[:, sl], tex[:, sl]) + _slope(fy[:, sl], fc.ay[:, sl], tex[:, sl]))
            self.e_ema[s] = 0.5 * self.e_ema[s] + 0.5 * e
            e = self.e_ema[s]
            de = max(0.0, (e - self.e_prev[s]) / dt)
            self.e_prev[s] = 0.8 * self.e_prev[s] + 0.2 * e
            rates[f"LPLC2_{s}"] = np.full(24, v["lplc2_max_hz"] * np.clip((e - v["loom_floor_per_s"]) / v["loom_sat_per_s"], 0, 1))
            rates[f"LC4_{s}"] = np.full(12, v["lc4_max_hz"] * np.clip(de / v["loom_speed_sat"], 0, 1))
            self.last[f"ttc_inv_{s}"] = e
        hal = v["haltere_max_hz"] * np.clip(yaw_rate_dps_cw / v["yaw_sat_dps"], 0, 1)
        han = v["haltere_max_hz"] * np.clip(-yaw_rate_dps_cw / v["yaw_sat_dps"], 0, 1)
        rates["haltere_R"], rates["haltere_L"] = np.full(16, hal), np.full(16, han)
        self.last.update({
            "lat_L": float(-F["eye_left"][0].mean()), "lat_R": float(F["eye_right"][0].mean()),
            "ven": float(F["eye_down"][1].mean()), "dor": float(-F["eye_up"][1].mean()),
        })
        return rates
