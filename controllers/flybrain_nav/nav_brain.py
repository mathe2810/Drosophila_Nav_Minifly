"""NavBrain = MiniFly-Nav connectome + FlyDrones' LIF simulator (Shiu et al. 2024 parameters)
+ a transparent linear read-out of the descending neurons."""

from __future__ import annotations

import numpy as np

from flydrones.brain.lif import LIFNetwork, LIFParams

from minifly_nav import BIAS, build_minifly_nav

OUTPUTS = ["DNg02_L", "DNg02_R", "DNp03_L", "DNp03_R", "DNp01_L", "DNp01_R",
           "DNfwd_L", "DNfwd_R", "DNslip_L", "DNslip_R"]


class NavBrain:
    def __init__(self, lif: dict | None = None, seed: int = 0):
        self.connectome = build_minifly_nav()
        self.net = LIFNetwork(self.connectome.weights, LIFParams.from_dict(lif), seed=seed)
        for name, mv in BIAS.items():
            for s in "LR":
                self.net.set_bias(self.connectome.groups[f"{name}_{s}"], mv)
        self.last_counts = np.zeros(self.connectome.n, np.int32)

    def group(self, name: str) -> np.ndarray:
        return self.connectome.groups[name]

    def tick(self, inputs: dict[str, np.ndarray | float], ms: float) -> dict[str, float]:
        idx, rate = [], []
        for name, r in inputs.items():
            g = self.group(name)
            idx.append(g)
            rate.append(np.broadcast_to(np.asarray(r, np.float32), g.shape))
        if idx:
            self.net.set_input(np.concatenate(idx), np.concatenate(rate))
        else:
            self.net.set_input(np.zeros(0, np.int64), 0.0)
        counts, _ = self.net.run(ms)
        self.last_counts = counts
        return {k: float(counts[g].mean() * 1000.0 / ms) for k, g in self.connectome.groups.items()}


class NavDecoder:
    """axis = gain * sum(w * (rate - ref)). ref is the resting rate measured while settling
    (lift, yaw, sideslip), except forward, whose ref is a fixed number: the tonic DNfwd
    activity IS the cruise drive, silencing DNfwd means 'back off'."""

    def __init__(self, cfg: dict):
        d = cfg["decoder"]
        self.cfg = d
        self.settle_s = d.get("settle_s", 1.5)
        self.smoothing = d.get("smoothing", 0.3)
        self.base: dict[str, float] = {}
        self._sum: dict[str, float] = {}
        self._n = 0
        self._t = 0.0
        self.state = {"throttle": 0.0, "yaw": 0.0, "forward": 0.0, "lateral": 0.0}
        self._gf = 0.0
        self._escape_until = -1.0
        self.escape = False

    @property
    def settled(self) -> bool:
        return self._t >= self.settle_s

    def update(self, r_now: dict[str, float], dt: float) -> dict[str, float]:
        self._t += dt
        # spike counts per 32 ms tick are noisy (10 neurons x 30 Hz = ~10 spikes): estimate rates
        # with an exponential window, like FlyDrones' 50 ms counting window
        a_r = min(1.0, dt / self.cfg.get("rate_tau_s", 0.12))
        if not hasattr(self, "_r"):
            self._r = dict(r_now)
        for k in OUTPUTS:
            self._r[k] += a_r * (r_now[k] - self._r[k])
        r = self._r
        if not self.settled:
            for k in OUTPUTS:
                self._sum[k] = self._sum.get(k, 0.0) + r[k]
            self._n += 1
            return dict(self.state)
        if not self.base:
            self.base = {k: v / max(self._n, 1) for k, v in self._sum.items()}
        b, d = self.base, self.cfg
        mean = lambda a, c: 0.5 * (r[a] + r[c])  # noqa: E731
        raw = {
            "throttle": d["throttle_gain"] * (mean("DNg02_L", "DNg02_R") - mean_b(b, "DNg02_L", "DNg02_R")),
            "yaw": d["yaw_gain"] * ((r["DNg02_R"] - b["DNg02_R"]) - (r["DNg02_L"] - b["DNg02_L"]))
                   + d["saccade_gain"] * (r["DNp03_L"] - r["DNp03_R"]),
            "forward": d["forward_gain"] * (mean("DNfwd_L", "DNfwd_R") - d["forward_ref_hz"]),
            "lateral": d["lateral_gain"] * ((r["DNslip_R"] - b["DNslip_R"]) - (r["DNslip_L"] - b["DNslip_L"])),
        }
        a = min(1.0, dt / self.cfg.get("command_tau_s", 0.3))
        for k, v in raw.items():
            self.state[k] = (1 - a) * self.state[k] + a * max(-1.0, min(1.0, v))
        out = dict(self.state)
        # giant fiber: something is about to hit us -> back off (instead of MiniFly's jump)
        self._gf = max(r_now["DNp01_L"], r_now["DNp01_R"]) * 0.4 + 0.6 * self._gf
        if self._gf > d["escape_threshold_hz"] and self._t > self._escape_until:
            self._escape_until = self._t + d["escape_s"]
        self.escape = self._t <= self._escape_until
        if self.escape:
            out["forward"] = -d["escape_back"]
        return out


def mean_b(b: dict, a: str, c: str) -> float:
    return 0.5 * (b[a] + b[c])
