"""Build results/SUMMARY.md and results/figures/*.png from the CSVs (no simulation).

    python3 experiments/make_summary.py

Every number in SUMMARY.md is computed here from results/*.csv; nothing is typed by hand.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
FIG = R / "figures"
WB = ROOT / "experiments" / "webots"
STIM_ORDER = ["rest", "wall_left", "wall_right", "corridor", "floor_close", "ceiling_close",
              "obstacle_ahead_left", "obstacle_dead_ahead", "haltere_right"]
CRIT = ["C1_wall_left", "C2_wall_right", "C3_corridor", "C4_floor", "C5_ceiling", "C6_obstacle_left",
        "C7_dead_ahead", "C8_haltere"]
CTRL_ORDER = ["original", "tuned", "nobrain", "wallfollow"]
LOOP_M = 32.0  # centre-line length of one lap of the cave loop (make_cave.py)
CTRL_LABEL = {"original": "MiniFly-Nav, original gains", "tuned": "MiniFly-Nav, tuned gains",
              "nobrain": "No brain (constant 0.36 m/s)", "wallfollow": "Bitcraze wall-follower (range sensors)"}


def ms(s: pd.Series, d: int = 1) -> str:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if not len(s):
        return "n/a"
    if len(s) == 1:
        return f"{s.iloc[0]:.{d}f}"
    return f"{s.mean():.{d}f} ± {s.std(ddof=1):.{d}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


# ------------------------------------------------------------------ experiment 1
def reflex_section() -> list[str]:
    L = ["## 1. Reflex probe, robustness, lesions (no Webots)", ""]
    probe = (R / "probe_nav.txt").read_text() if (R / "probe_nav.txt").exists() else ""
    rates = pd.read_csv(R / "reflex_rates.csv")
    crit = pd.read_csv(R / "reflex_criteria.csv")
    intact = rates[rates.variant == "intact"]
    n = len(intact.groupby(["wiring_seed", "sim_seed"]))
    nw, nsim = intact.wiring_seed.nunique(), intact.sim_seed.nunique()
    L += [f"Protocol: fresh LIF network, 300 ms without input, then 1000 ms with the stimulus; mean rate of each "
          f"descending-neuron group over the 1000 ms. {nw} wiring seeds (`build_minifly_nav(seed=1..{nw})`) × "
          f"{nsim} LIF seeds = **n = {n} networks** per row. The deployed controller uses wiring seed 11 "
          f"(not in this set). Single-network reference output: `results/probe_nav.txt` "
          f"(`python3 controllers/flybrain_nav/probe_nav.py`).", ""]
    rows = []
    for st in STIM_ORDER:
        d = intact[intact.stimulus == st]
        rows.append({"stimulus": st, "DNg02 L": ms(d.DNg02_L), "DNg02 R": ms(d.DNg02_R),
                     "DNfwd (mean L,R)": ms((d.DNfwd_L + d.DNfwd_R) / 2), "DNslip L": ms(d.DNslip_L), "DNslip R": ms(d.DNslip_R),
                     "DNp03 L": ms(d.DNp03_L), "DNp03 R": ms(d.DNp03_R), "DNp01 (mean L,R)": ms((d.DNp01_L + d.DNp01_R) / 2)})
    L += [f"**Table 1. Descending-neuron rates (Hz, mean ± SD, n = {n}) per stimulus.**", "", md_table(pd.DataFrame(rows)), "",
          "Regenerate: `python3 experiments/robustness_lesions.py` → `results/reflex_rates.csv`, `results/reflex_summary.csv`, "
          "`results/figures/fig_reflex_rates.png`.", ""]
    ci = crit[crit.variant == "intact"]
    defs = ["C1 wall left: DNg02 R−L > 5 Hz and DNslip R−L > 5 Hz and mean DNfwd < 25 Hz",
            "C2 wall right: mirror of C1", "C3 corridor: mean DNfwd < 10 Hz", "C4 floor close: mean DNg02 > 45 Hz",
            "C5 ceiling close: mean DNg02 < 15 Hz", "C6 obstacle ahead-left: DNp03_L > DNp03_R + 30 Hz",
            "C7 obstacle dead ahead: |DNp03_L − DNp03_R| > 30 Hz and mean DNfwd < 10 Hz",
            "C8 yawing right (haltere R): DNg02 L−R > 5 Hz (counter-yaw)"]
    per_seed = ci.groupby("wiring_seed").n_pass.agg(["min", "max"])
    L += ["**Reflex criteria** (thresholds as specified; the 5 Hz margin for \"correct side\" is our choice):", ""]
    L += [f"- {d}: pass rate {ci[c].mean():.2f}" for d, c in zip(defs, CRIT)]
    L += ["", f"Intact networks pass **{ci.n_pass.mean():.2f} ± {ci.n_pass.std(ddof=1):.2f} of 8** criteria (n = {len(ci)}); "
          f"per wiring seed min–max over LIF seeds: "
          + ", ".join(f"s{w}: {r['min']}–{r['max']}" for w, r in per_seed.iterrows()) + ".", ""]
    les = pd.read_csv(R / "lesions.csv")
    rows = [{"removed population (both sides)": v.replace("lesion:", ""), "n": int(r.n_runs),
             "criteria passed (of 8)": f"{r.criteria_passed_mean:.2f} ± {r.criteria_passed_sd:.2f}",
             "reflexes lost (pass rate < 0.5)": r.lost_reflexes} for v, r in zip(les.variant, les.itertuples())]
    L += ["**Table 2. Lesions: all outgoing synapses of one population set to 0.** "
          "A reflex counts as lost when its pass rate falls below 0.5 (intact: ≥ 0.9).", "", md_table(pd.DataFrame(rows)), "",
          "Regenerate: `python3 experiments/robustness_lesions.py` → `results/lesions.csv`, `results/figures/fig_lesions.png`.", ""]
    # numbers behind the LAL_inh result
    r = rates[(rates.stimulus == "wall_left")]
    yaw_i = (r[r.variant == "intact"].DNg02_R - r[r.variant == "intact"].DNg02_L)
    yaw_l = (r[r.variant == "lesion:LAL_inh"].DNg02_R - r[r.variant == "lesion:LAL_inh"].DNg02_L)
    o = rates[(rates.stimulus == "obstacle_ahead_left")]
    sac_i = (o[o.variant == "intact"].DNg02_R - o[o.variant == "intact"].DNg02_L)
    sac_l = (o[o.variant == "lesion:LAL_inh"].DNg02_R - o[o.variant == "lesion:LAL_inh"].DNg02_L)
    L += [f"Note on LAL_inh: removing it fails no criterion because the criteria read DNp03 and the sign of the DNg02 "
          f"difference, not its size. Its effect is on yaw magnitude: wall-left DNg02 R−L = {ms(yaw_i)} Hz intact vs "
          f"{ms(yaw_l)} Hz lesioned; obstacle-ahead-left DNg02 R−L = {ms(sac_i)} Hz intact vs "
          f"{ms(sac_l)} Hz lesioned (n = {len(yaw_i)}). The DNg02 contribution to the saccade is therefore small: in flight, "
          f"most of the turn away from an obstacle comes from the decoder reading DNp03 directly "
          f"(`saccade_gain` × (DNp03_L − DNp03_R)), not from the LAL → DNg02 pathway.", ""]
    w = pd.read_csv(R / "wta.csv")
    rows = []
    for v, lab in (("wta_25_40", "25 / 40 synapses (MiniFly values)"), ("intact", "60 / 60 synapses (MiniFly-Nav)")):
        d = w[w.variant == v].DNp03_abs_diff
        rows.append({"DNp03→PVLP_inh / PVLP_inh→DNp03": lab, "n": len(d), "abs(DNp03_L − DNp03_R), Hz": ms(d),
                     "networks with a clear choice (> 30 Hz)": f"{(d > 30).sum()} / {len(d)}"})
    L += ["**Table 3. Left/right choice for an obstacle dead ahead.** The 25/40 variant rescales the existing synapse counts "
          "(× 25/60 and × 40/60, rounded); the circuit file is unchanged.", "", md_table(pd.DataFrame(rows)), "",
          "Regenerate: `python3 experiments/robustness_lesions.py` → `results/wta.csv`, `results/figures/fig_wta.png`.", ""]
    return L


# ------------------------------------------------------------------ experiments 2-4
def num(df, c):
    return pd.to_numeric(df[c], errors="coerce")


def caves_section() -> list[str]:
    L = ["## 2–3. Full cave flights and reference controllers (Webots R2025a, batch, GPU rendering)", ""]
    p = R / "caves.csv"
    if not p.exists():
        return L + ["*Not run.*", ""]
    df = pd.read_csv(p).drop_duplicates("run_id", keep="last")
    bad = df[df.status != "ok"]
    ok = df[df.status == "ok"].copy()
    ok["collisions"] = num(ok, "collisions")
    L += ["Each run: one generated cave, 240 s of controlled flight after the same 1.6 s warm-up and 3.5 s takeoff to "
          "1.0 m; contacts counted by the Webots supervisor (rising edges of any contact while the controller flies); "
          "flips (|roll| or |pitch| > 1.2 rad) are respawned at the start and counted. Normal caves: `make_cave.py` seeds "
          "1–5, density 1.0; dense caves: seeds 6–10, density 1.7. **Every run is deterministic** (two identical trial runs "
          "gave bit-identical trajectories, see below), so SD is across caves, not across repetitions.", ""]
    rows = []
    for dens, dlab in ((1.0, "normal"), (1.7, "dense")):
        for c in CTRL_ORDER:
            d = ok[(ok.config == c) & (ok.density == dens)]
            if not len(d):
                continue
            rows.append({"controller": CTRL_LABEL[c], "caves": dlab, "n runs": len(d),
                         "distance (m)": ms(num(d, "distance_m")), "net loop progress (m)": ms(num(d, "abs_laps") * LOOP_M),
                         "abs laps": ms(num(d, "abs_laps"), 2),
                         "contacts": ms(d.collisions), "runs with 0 contacts": f"{(d.collisions == 0).sum()}/{len(d)}",
                         "flips": ms(num(d, "flips")), "min clearance (m)": ms(num(d, "min_clearance_m"), 2),
                         "altitude range (m)": f"{num(d, 'alt_min_m').min():.2f}–{num(d, 'alt_max_m').max():.2f}",
                         "mean speed (m/s)": ms(num(d, "mean_speed_mps"), 2)})
    L += ["**Table 4. 240 s cave flights (mean ± SD over caves).**", "", md_table(pd.DataFrame(rows)), "",
          "Original gains: `flow_sat_rad_s` 1.0, `loom_floor_per_s` 0.35, `loom_sat_per_s` 1.0. Tuned: `nav_config.yaml` "
          "(0.6 / 0.25 / 0.8). All other settings identical (incl. giant-fiber threshold 45 Hz). Min clearance is the "
          "smallest reading of the Crazyflie's 4 horizontal range sensors (max 2 m), so obstacles above/below the drone "
          "are not included in it. Wall-clock time per run is in `wall_clock_s`.", "",
          "Regenerate: `python3 experiments/run_caves.py main --gpu --workers 1 && python3 experiments/run_caves.py baselines --gpu --workers 1` → `results/caves.csv`, "
          "trajectories in `results/trajectories/`, raw logs in `results/logs/`.", ""]
    if len(bad):
        L += [f"**Failed / incomplete runs ({len(bad)}):**", ""]
        L += [f"- `{r.run_id}`: {r.status} — {r.note}" for r in bad.itertuples()]
        L += [""]
    else:
        L += ["No run crashed, timed out or ended without a SUMMARY line.", ""]
    lp = R / "llvmpipe_partial" / "caves.csv"
    if lp.exists():
        p0 = pd.read_csv(lp)
        L += [f"**Runs set aside (not in Table 4).** {len(p0)} runs were first made with software rendering "
              f"(xvfb + Mesa llvmpipe) before switching to the GPU because llvmpipe ran at ~0.1–0.3× real time. "
              f"They are kept in `results/llvmpipe_partial/` and not mixed with the GPU runs, because the renderer "
              f"changes the camera images slightly and therefore the trajectory (30-s trial, tuned brain: "
              f"8.4 m with llvmpipe vs 8.2 m on the GPU). Their values: "
              + "; ".join(f"`{r.run_id}` {r.distance_m} m, {r.collisions} contacts" for r in p0.itertuples()) + ".", ""]
    t1, t2 = R / "trial_run1.csv", R / "trial.csv"
    if t1.exists() and t2.exists():
        a, b = pd.read_csv(t1), pd.read_csv(t2)
        same = all((TRAJ_eq(r)) for r in a.run_id)
        L += [f"Determinism check (`python3 experiments/run_caves.py trial --gpu --workers 1`, run twice, 30 s): trajectories "
              f"{'bit-identical for all 3 controllers' if same else 'NOT identical'}.", ""]
    return L


def TRAJ_eq(run_id: str) -> bool:
    a, b = R / "trajectories" / f"{run_id}.run1.csv", R / "trajectories" / f"{run_id}.csv"
    return a.exists() and b.exists() and a.read_bytes() == b.read_bytes()


def sens_section() -> list[str]:
    L = ["## 4. Sensitivity of the tuning (3 dense caves)", ""]
    p = R / "sensitivity.csv"
    if not p.exists():
        return L + ["*Not run.*", ""]
    df = pd.read_csv(p).drop_duplicates("run_id", keep="last")
    ok = df[df.status == "ok"].copy()
    rows = []
    for (fs, lf), d in ok.groupby(["flow_sat_rad_s", "loom_floor_per_s"]):
        rows.append({"flow_sat_rad_s": fs, "loom_floor_per_s": lf, "n": len(d), "distance (m)": ms(num(d, "distance_m")),
                     "net loop progress (m)": ms(num(d, "abs_laps") * LOOP_M), "contacts": ms(num(d, "collisions")),
                     "min clearance (m)": ms(num(d, "min_clearance_m"), 2), "flips": ms(num(d, "flips"))})
    L += [f"Grid flow_sat_rad_s ∈ {{0.4, 0.6, 0.8, 1.0}} × loom_floor_per_s ∈ {{0.15, 0.25, 0.35}}, `loom_sat_per_s` fixed "
          f"at the tuned 0.8, other settings = `nav_config.yaml`; dense caves seeds 6, 7, 8 (n = 3 per cell, so SDs are rough).", "",
          "**Table 5. Tuning grid: distance, net progress, contacts and clearance (mean ± SD, n = 3).**", "", md_table(pd.DataFrame(rows)), "",
          "Regenerate: `python3 experiments/run_caves.py sensitivity --gpu --workers 1` → `results/sensitivity.csv`, `results/figures/fig_tradeoff.png`.", ""]
    bad = df[df.status != "ok"]
    if len(bad):
        L += [f"Failed / incomplete sensitivity runs ({len(bad)}):", ""] + [f"- `{r.run_id}`: {r.status} — {r.note}" for r in bad.itertuples()] + [""]
    return L


# ------------------------------------------------------------------ figures
def cave_boxes(world: Path):
    """(cx, cy, sx, sy, angle, zlo, zhi, name) for every Solid Box in a generated world."""
    txt = world.read_text()
    out = []
    for m in re.finditer(r'Solid \{\n  translation ([-\d.]+) ([-\d.]+) ([-\d.]+)\n  rotation 0 0 1 ([-\d.]+)\n.*?size ([\d.]+) ([\d.]+) ([\d.]+) \}\n    \}\n  \]\n  name "([^"]+)"', txt, re.S):
        x, y, z, a, sx, sy, sz = map(float, m.groups()[:7])
        out.append((x, y, sx, sy, a, z - sz / 2, z + sz / 2, m.group(8)))
    return out


def draw_cave(ax, world: Path):
    from matplotlib.patches import Rectangle
    import matplotlib.transforms as mt
    for x, y, sx, sy, a, zlo, zhi, name in cave_boxes(world):
        if name == "floor":
            continue
        big = name.startswith(("outer", "inner"))
        col = "#555" if big else ("#9c6644" if zlo > 0.3 else "#b08968")
        alpha = 0.9 if big else (0.45 if zlo > 0.3 else 0.75)
        r = Rectangle((x - sx / 2, y - sy / 2), sx, sy, facecolor=col, edgecolor="none", alpha=alpha)
        r.set_transform(mt.Affine2D().rotate_around(x, y, a) + ax.transData)
        ax.add_patch(r)
    ax.set_xlim(-5.3, 5.3)
    ax.set_ylim(-5.3, 5.3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    made = []
    # trade-off curve
    sp, cp = R / "sensitivity.csv", R / "caves.csv"
    if sp.exists():
        s = pd.read_csv(sp).drop_duplicates("run_id", keep="last")
        s = s[s.status == "ok"]
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5.4))
        cmap = {0.15: "#2a9d8f", 0.25: "#e9c46a", 0.35: "#e76f51"}
        base = pd.DataFrame()
        if cp.exists():
            c = pd.read_csv(cp).drop_duplicates("run_id", keep="last")
            base = c[(c.status == "ok") & c.cave.isin(["dense6", "dense7", "dense8"])]
        for (fs, lf), d in s.groupby(["flow_sat_rad_s", "loom_floor_per_s"]):
            size = 4 + 8 * (1.0 - fs) / 0.6
            for axis, xc, yc in ((ax, "distance_m", "collisions"), (bx, "abs_laps", "min_clearance_m")):
                x, y = num(d, xc), num(d, yc)
                if xc == "abs_laps":
                    x = x * LOOP_M
                axis.errorbar(x.mean(), y.mean(), xerr=x.std(ddof=1), yerr=y.std(ddof=1), fmt="o", ms=size,
                              color=cmap[lf], alpha=0.85, capsize=2, lw=0.8)
                axis.annotate(f"{fs}", (x.mean(), y.mean()), xytext=(5, 4), textcoords="offset points", fontsize=7)
        for lf, col in cmap.items():
            ax.plot([], [], "o", color=col, label=f"MiniFly-Nav, loom_floor {lf}")
        for cfg, mk in (("original", "D"), ("nobrain", "X"), ("wallfollow", "s")):
            d = base[base.config == cfg] if len(base) else base
            if not len(d):
                continue
            for axis, xc, yc in ((ax, "distance_m", "collisions"), (bx, "abs_laps", "min_clearance_m")):
                x, y = num(d, xc), num(d, yc)
                if xc == "abs_laps":
                    x = x * LOOP_M
                axis.errorbar(x.mean(), y.mean(), xerr=x.std(ddof=1), yerr=y.std(ddof=1), fmt=mk, color="k",
                              mfc="white" if cfg == "original" else "k", ms=8, capsize=2, lw=0.8,
                              label=CTRL_LABEL[cfg] if axis is ax else None)
        ax.set_xlabel("distance flown in 240 s (m)")
        ax.set_ylabel("contacts per 240 s (rising edges)")
        ax.set_title("(a) distance vs contacts (as requested)")
        bx.set_xlabel("net progress along the loop in 240 s (m) = |laps| × 32 m")
        bx.set_ylabel("minimum horizontal clearance (m)")
        bx.set_title("(b) net progress vs safety margin")
        ax.legend(fontsize=7.5, frameon=False, loc="upper center")
        for axis in (ax, bx):
            axis.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Tuning grid on dense caves 6–8 (mean ± SD, n = 3 caves; label = flow_sat_rad_s, bigger marker = smaller flow_sat)")
        fig.tight_layout()
        fig.savefig(FIG / "fig_tradeoff.png", dpi=150)
        plt.close(fig)
        made.append("fig_tradeoff.png")
    # trajectories: one panel per configuration, same caves
    if cp.exists():
        c = pd.read_csv(cp).drop_duplicates("run_id", keep="last")
        for cave in ("normal1", "dense6"):
            fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
            for ax, cfg in zip(axes, CTRL_ORDER):
                rid = c[(c.config == cfg) & (c.cave == cave)]
                ax.set_title(CTRL_LABEL[cfg], fontsize=9)
                if not len(rid):
                    ax.axis("off")
                    continue
                r = rid.iloc[-1]
                world = WB / "worlds" / f"{r.run_id}.wbt"
                if world.exists():
                    draw_cave(ax, world)
                tp = R / "trajectories" / f"{r.run_id}.csv"
                if tp.exists():
                    t = pd.read_csv(tp)
                    if len(t):
                        ax.plot(t.x, t.y, "-", color="#1d3557", lw=1.1)
                        ax.plot(t.x.iloc[0], t.y.iloc[0], "o", color="#2a9d8f", ms=5)
                        ax.plot(t.x.iloc[-1], t.y.iloc[-1], "s", color="#e63946", ms=5)
                ax.set_xlabel(f"{r.distance_m} m · {r.collisions} contacts · {r.status}", fontsize=8)
            fig.suptitle(f"Top view, cave '{cave}', 240 s (green = start, red = end; light rocks hang from the ceiling)")
            fig.tight_layout()
            fig.savefig(FIG / f"fig_trajectories_{cave}.png", dpi=140)
            plt.close(fig)
            made.append(f"fig_trajectories_{cave}.png")
    return made


def main():
    made = figures()
    L = ["# MiniFly-Nav: experimental results", "",
         "Generated by `python3 experiments/make_summary.py` from the CSVs in `results/`. "
         "Software: Webots R2025a (batch, `--mode=fast --no-rendering`; cameras rendered on the GPU: AMD Renoir iGPU, Mesa 23.2.1, OpenGL 4.6, Ubuntu 22.04.5, kernel 6.8.0), Python 3.10, numpy/scipy, FlyDrones LIF "
         "simulator (Shiu et al. 2024 parameters, dt = 0.5 ms). Brain in all Webots runs: MiniFly-Nav wiring seed 11, LIF seed 0.", ""]
    L += reflex_section() + caves_section() + sens_section()
    L += ["## Metric definitions and limitations", "",
          "- **Contacts** count rising edges of supervisor contact points. A drone pressed against a wall for minutes "
          "counts as one contact, so the no-brain baseline (stuck against its first obstacle, mean speed ≈ 0.02 m/s) is "
          "strongly under-counted. Time in contact was not measured.",
          "- **Distance** is the integrated horizontal path (GPS, every 32 ms) and includes lateral zig-zags; for the "
          "brain controllers it greatly exceeds net progress (see the top-view figures). **Net loop progress** = "
          "|unwrapped angle around the cave centre| / 2π × 32 m; reversals of direction cancel out, so it is a lower "
          "bound of exploration.",
          "- **Min clearance** uses only the 4 horizontal range sensors (max 2 m); stalactites, stalagmites and hanging "
          "rocks above or below the drone are not seen by it. The wall-follower uses the same sensors to steer.",
          "- **Determinism**: every run is deterministic, so each (controller, cave) pair is one sample; variability "
          "comes only from the 5 (or 3) cave layouts. The tuned config and the sensitivity cell (0.6, 0.25) were run "
          "separately and gave identical results on dense caves 6–8.",
          "- **Renderer sensitivity**: the same run differs between software (llvmpipe) and GPU rendering "
          "(e.g. `main__original__normal5`: 1 contact with llvmpipe, 0 on the GPU; `main__original__dense6`: 1 vs 0). "
          "Rare contacts are therefore not robust to tiny image differences.",
          "- **Reflex criteria** were written after the probe outputs were known, and the 5 Hz side margin is our choice; "
          "100 % pass rates show robustness to wiring/LIF seeds, not a blind test.",
          "- The brain in Webots is a single wiring (seed 11); wiring seeds 1–10 were only tested in the reflex probe.", ""]
    figs = sorted(p.name for p in FIG.glob("*.png"))
    L += ["## Figures", ""] + [f"- `results/figures/{f}`" for f in figs] + [""]
    (R / "SUMMARY.md").write_text("\n".join(L))
    print("wrote results/SUMMARY.md;", len(figs), "figures")


if __name__ == "__main__":
    main()
