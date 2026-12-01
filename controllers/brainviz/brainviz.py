"""BrainViz: live 3D view of a spiking fly connectome in your web browser.

The Webots controller calls ``viz.push(...)`` once per control tick; a tiny HTTP
server (stdlib only, background thread) serves the page and streams every spike
to the browser with Server-Sent Events. Open the printed URL (default
http://localhost:8765) while the simulation runs.

Neurons are placed in a cartoon fly-brain anatomy (seen from the front, x = fly's
left->right, y = up, z = forward): optic lobes with lamina / medulla / lobula /
lobula plate, the central brain (PVLP, LAL, posterior slope), the gnathal
ganglion where descending-neuron cell bodies sit, and the ventral nerve cord
(VNC) where their axons go. Positions are illustrative: they put each cell type
in the neuropil where the real one lives, not at measured coordinates.
"""

from __future__ import annotations

import json
import os
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WEB = HERE / "web"
VENDOR = HERE.parents[1] / "FlyDrones" / "docs" / "vendor"

# --------------------------------------------------------------------------- anatomy
# name: (label, centre for the LEFT side (x<0) or midline, radii, colour, description)
REGIONS = {
    "lamina":       ("Lamina", (-2.45, 0.05, 0.0), (0.12, 0.75, 0.45), "#4cc9f0", "first optic neuropil: photoreceptor R1-R6 terminals"),
    "medulla":      ("Medulla", (-2.05, 0.05, 0.0), (0.28, 0.85, 0.55), "#4cc9f0", "second optic neuropil: T4 dendrites, retinotopic columns"),
    "lobula":       ("Lobula", (-1.55, -0.25, 0.15), (0.22, 0.5, 0.35), "#7aa6ff", "visual projection neurons: LPLC2, LC4 (looming)"),
    "lobula_plate": ("Lobula plate", (-1.55, 0.35, -0.25), (0.2, 0.45, 0.3), "#7aa6ff", "wide-field motion: HS, VS, LPi, LPTC_tr (T4 axon terminals)"),
    "pvlp":         ("PVLP", (-0.8, -0.2, 0.2), (0.32, 0.28, 0.25), "#b18cff", "ventrolateral protocerebrum: looming integration"),
    "ps":           ("Posterior slope", (-0.55, 0.25, -0.35), (0.3, 0.25, 0.2), "#b18cff", "optic-flow integration near the neck (engineered speed / altitude cells)"),
    "lal":          ("LAL", (-0.35, -0.05, 0.3), (0.2, 0.2, 0.18), "#b18cff", "lateral accessory lobe: steering"),
    "gng":          ("GNG / DN somata", (0.0, -0.75, 0.05), (0.55, 0.22, 0.3), "#39ff88", "gnathal ganglion: descending-neuron cell bodies"),
    "vnc":          ("VNC (thorax)", (0.0, -2.35, -0.45), (0.5, 0.85, 0.35), "#ff8fb8", "ventral nerve cord: wing motor circuits, haltere afferents"),
}
CENTRAL = {"name": "central brain", "center": (0, 0, 0), "radii": (1.15, 0.85, 0.6)}

# cell type -> (region, offset from region centre (left side), spread radii)
TYPE_PLACE = {
    "R1-R6": ("lamina", (0, 0, 0), (0.05, 0.6, 0.35)),
    # MiniFly T4 subtypes
    "T4a": ("medulla", (0.05, 0.35, 0.15), (0.12, 0.25, 0.2)),
    "T4b": ("medulla", (0.05, -0.35, 0.15), (0.12, 0.25, 0.2)),
    "T4c": ("medulla", (-0.05, 0.35, -0.2), (0.12, 0.25, 0.2)),
    "T4d": ("medulla", (-0.05, -0.35, -0.2), (0.12, 0.25, 0.2)),
    # MiniFly-Nav T4a by part of the visual field (retinotopy: front, side, below, above)
    "T4a_front": ("medulla", (0.1, 0.0, 0.35), (0.1, 0.3, 0.12)),
    "T4a_lat": ("medulla", (-0.12, 0.0, -0.05), (0.08, 0.35, 0.3)),
    "T4a_ven": ("medulla", (0.05, -0.6, 0.0), (0.12, 0.12, 0.3)),
    "T4a_dor": ("medulla", (0.05, 0.6, 0.0), (0.12, 0.12, 0.3)),
    "LPLC2": ("lobula", (0, 0.1, 0), (0.15, 0.3, 0.25)),
    "LC4": ("lobula", (0.05, -0.3, 0.05), (0.12, 0.15, 0.15)),
    "HS": ("lobula_plate", (0, 0.2, 0), (0.08, 0.2, 0.2)),
    "VS": ("lobula_plate", (0, -0.15, 0), (0.08, 0.2, 0.2)),
    "LPi_h": ("lobula_plate", (0.08, 0.25, 0.1), (0.06, 0.12, 0.12)),
    "LPi_v": ("lobula_plate", (0.08, -0.25, 0.1), (0.06, 0.12, 0.12)),
    "LPTC_tr": ("lobula_plate", (0, 0, 0), (0.1, 0.3, 0.2)),
    "PVLP": ("pvlp", (0, 0, 0), (0.25, 0.2, 0.18)),
    "PVLP_inh": ("pvlp", (0.2, -0.12, 0.05), (0.08, 0.08, 0.08)),
    "LAL_inh": ("lal", (0, 0, 0), (0.14, 0.14, 0.12)),
    "SPD_inh": ("ps", (0.12, 0.08, 0), (0.1, 0.08, 0.1)),
    "VNT": ("ps", (-0.12, -0.08, 0), (0.1, 0.08, 0.1)),
    "DRS_inh": ("ps", (-0.12, 0.12, 0), (0.1, 0.08, 0.1)),
    "DNg02": ("gng", (-0.25, 0.0, 0.0), (0.1, 0.08, 0.12)),
    "DNp03": ("gng", (-0.42, 0.05, 0.1), (0.03, 0.03, 0.03)),
    "DNp01": ("gng", (-0.12, 0.08, 0.15), (0.0, 0.0, 0.0)),
    "DNfwd": ("gng", (-0.3, -0.12, -0.12), (0.07, 0.05, 0.07)),
    "DNslip": ("gng", (-0.45, -0.1, -0.05), (0.05, 0.05, 0.05)),
    "haltere": ("vnc", (-0.25, 0.3, 0.0), (0.08, 0.25, 0.12)),
}
DN_TYPES = ("DNg02", "DNp03", "DNp01", "DNfwd", "DNslip")
ROLE_CODE = {"hidden": 0, "input": 1, "output": 2}


def build_layout(types, sides, roles, weights, notes: dict | None = None, name: str = "connectome", seed: int = 5) -> dict:
    """types/sides/roles: per-neuron arrays (role: input|hidden|output). weights: scipy sparse (post, pre)."""
    rng = np.random.default_rng(seed)
    types = np.asarray(types).astype(str)
    sides = np.asarray(sides).astype(str)
    n = types.size
    pos = np.zeros((n, 3), np.float32)
    region_idx = np.zeros(n, np.int32)
    names = list(REGIONS)
    for t in np.unique(types):
        reg, off, spread = TYPE_PLACE.get(t, ("pvlp", (0, 0, 0), (0.2, 0.2, 0.2)))
        c = np.array(REGIONS[reg][1]) + np.array(off)
        for s in ("L", "R", ""):
            idx = np.flatnonzero((types == t) & (sides == s))
            if not idx.size:
                continue
            # points in an ellipsoid; for retinotopic T4 / R1-R6, keep neuron order as an ordered sheet
            u = rng.normal(size=(idx.size, 3))
            u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
            u *= rng.random((idx.size, 1)) ** (1 / 3)
            p = c + u * np.array(spread)
            if t.startswith("T4") or t == "R1-R6":
                k = np.arange(idx.size)
                cols = max(1, int(round(np.sqrt(idx.size * spread[2] / max(spread[1], 1e-3)))))
                rows = int(np.ceil(idx.size / cols))
                p[:, 1] = c[1] + spread[1] * (1 - 2 * (k // cols + 0.5) / rows)
                p[:, 2] = c[2] + spread[2] * (2 * (k % cols + 0.5) / cols - 1)
            if s == "R":
                p[:, 0] = -p[:, 0]
            elif s == "" and reg in ("gng", "vnc"):
                pass
            pos[idx] = p
            region_idx[idx] = names.index(reg)
    W = weights.tocoo()
    role_code = np.array([ROLE_CODE.get(str(r), 0) for r in roles], np.int8)
    regions = []
    for i, (key, (label, ctr, radii, col, desc)) in enumerate(REGIONS.items()):
        members = sorted(set(types[region_idx == i]))
        if not members:
            continue
        midline = key in ("gng", "vnc")
        for s in ([""] if midline else ["L", "R"]):
            cx = ctr[0] if s != "R" else -ctr[0]
            regions.append({"key": key, "side": s, "label": label + (f" {s}" if s else ""), "center": [cx, ctr[1], ctr[2]],
                            "radii": list(radii), "color": col, "desc": desc, "types": members, "region": i})
    uniq = sorted(set(types))
    return {
        "name": name, "n": int(n),
        "pos": np.round(pos, 4).reshape(-1).tolist(),
        "type": [uniq.index(t) for t in types], "types": uniq,
        "side": [0 if s == "L" else 1 if s == "R" else 2 for s in sides],
        "role": role_code.tolist(), "region": region_idx.tolist(), "region_names": names,
        "pre": W.col.astype(int).tolist(), "post": W.row.astype(int).tolist(),
        "w": np.round(W.data, 1).tolist(),
        "regions": regions, "central": CENTRAL,
        "notes": notes or {},
        "dn_types": [t for t in DN_TYPES if t in uniq],
    }


# --------------------------------------------------------------------------- server
class BrainViz:
    """Start with BrainViz(layout).start(); call push() every tick."""

    def __init__(self, layout: dict, port: int | None = None):
        self.layout_json = json.dumps(layout, separators=(",", ":")).encode()
        self.port = int(port or os.environ.get("FLYBRAIN_VIZ_PORT", 8765))
        self.clients: list[queue.Queue] = []
        self.lock = threading.Lock()
        self.server = None
        self._pending_spikes: list[np.ndarray] = []

    def start(self) -> "BrainViz":
        viz = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def _send(self, body: bytes, ctype: str):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/layout.json":
                    return self._send(viz.layout_json, "application/json")
                if path == "/events":
                    return self._events()
                if path in ("/", "/index.html"):
                    path = "/index.html"
                base, rel = (VENDOR, path[len("/vendor/"):]) if path.startswith("/vendor/") else (WEB, path.lstrip("/"))
                f = (base / rel).resolve()
                if not str(f).startswith(str(base.resolve())) or not f.is_file():
                    self.send_error(404)
                    return
                ctype = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}.get(f.suffix, "application/octet-stream")
                self._send(f.read_bytes(), ctype + "; charset=utf-8")

            def _events(self):
                q: queue.Queue = queue.Queue(maxsize=90)
                with viz.lock:
                    viz.clients.append(q)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while True:
                        try:
                            msg = q.get(timeout=2.0)
                        except queue.Empty:
                            msg = b": ping\n\n"
                        self.wfile.write(msg)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with viz.lock:
                        if q in viz.clients:
                            viz.clients.remove(q)

        for p in range(self.port, self.port + 10):
            try:
                self.server = ThreadingHTTPServer(("127.0.0.1", p), Handler)
                self.port = p
                break
            except OSError:
                continue
        if self.server is None:
            print("[brainviz] no free port, visualisation disabled", flush=True)
            return self
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        print(f"[brainviz] live 3D brain: open http://localhost:{self.port}  in your browser", flush=True)
        return self

    def push(self, counts: np.ndarray, t: float, rates: dict | None = None, cmd: dict | None = None,
             status: str = "", extra: dict | None = None, every: int = 1) -> None:
        """counts: spikes per neuron during the last tick. Sends one frame per ``every`` calls."""
        if self.server is None or not self.clients:
            self._pending_spikes.clear()
            return
        self._pending_spikes.append(np.flatnonzero(counts))
        if len(self._pending_spikes) < every:
            return
        spk = np.unique(np.concatenate(self._pending_spikes)) if self._pending_spikes else np.zeros(0, int)
        self._pending_spikes.clear()
        frame = {"t": round(float(t), 3), "spk": spk.astype(int).tolist(),
                 "rates": {k: round(float(v), 1) for k, v in (rates or {}).items() if k.startswith("DN")},
                 "cmd": {k: round(float(v), 3) for k, v in (cmd or {}).items()}, "status": status, **(extra or {})}
        msg = b"data: " + json.dumps(frame, separators=(",", ":")).encode() + b"\n\n"
        with self.lock:
            for q in self.clients:
                try:
                    q.put_nowait(msg)
                except queue.Full:  # slow browser: drop frames rather than slow the simulation
                    pass
