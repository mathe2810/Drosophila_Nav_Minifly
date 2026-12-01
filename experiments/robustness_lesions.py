"""Experiment 1: reflex probe robustness, lesions and the left/right choice (no Webots).

    python3 experiments/robustness_lesions.py            # everything (~minutes, uses all cores)
    python3 experiments/robustness_lesions.py --quick    # 2 wiring x 1 sim seed, for a smoke test

Protocol (identical to controllers/flybrain_nav/probe_nav.py):
  fresh LIF network -> 300 ms without input -> 1000 ms with the stimulus -> mean rate of each
  descending-neuron group over those 1000 ms.
Seeds:
  wiring seeds 1..10   -> build_minifly_nav(seed=w)        (the deployed controller uses seed 11)
  simulation seeds 0..2 -> LIF Poisson RNG seed = 1000*s + stimulus_index
                           (fresh network per stimulus, so results do not depend on run order)
Variants:
  intact; lesion:<pop> (all outgoing synapses of <pop>, both sides, set to 0);
  wta_25_40: DNp03->PVLP_inh rescaled 60->25 and PVLP_inh->DNp03 rescaled 60->40
             (MiniFly's values). The circuit file is NOT edited: the existing synapse counts are
             multiplied by 25/60 and 40/60 and rounded (min 1), which keeps the same random
             connection pattern and jitter.
Outputs (results/): reflex_rates.csv, reflex_criteria.csv, reflex_summary.csv,
  reflex_criteria_by_seed.csv, lesions.csv, wta.csv, figures/fig_reflex_rates.png,
  figures/fig_lesions.png, figures/fig_wta.png
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "controllers" / "flybrain_nav"))
try:
    import flydrones  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "FlyDrones" / "src"))

from flydrones.brain.lif import LIFNetwork, LIFParams  # noqa: E402
from minifly_nav import BIAS, build_minifly_nav  # noqa: E402
from probe_nav import STIMULI  # noqa: E402

RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
OUT_GROUPS = ["DNg02_L", "DNg02_R", "DNfwd_L", "DNfwd_R", "DNslip_L", "DNslip_R",
              "DNp03_L", "DNp03_R", "DNp01_L", "DNp01_R"]
STIM_NAMES = list(STIMULI)                     # 9 stimuli, same order as probe_nav.py
STIM_SHORT = ["rest", "wall_left", "wall_right", "corridor", "floor_close", "ceiling_close",
              "obstacle_ahead_left", "obstacle_dead_ahead", "haltere_right"]
LESION_POPS = ["LPTC_tr", "SPD_inh", "VNT", "DRS_inh", "PVLP", "PVLP_inh", "LAL_inh", "haltere"]
WIRING_SEEDS = list(range(1, 11))
SIM_SEEDS = [0, 1, 2]
MARGIN = 5.0  # Hz: "the correct side" means a difference > 5 Hz (our choice, see SUMMARY.md)
LIF = LIFParams.from_dict(yaml.safe_load((ROOT / "controllers/flybrain_nav/nav_config.yaml").read_text())["brain"]["lif"])

CRITERIA = {
    "C1_wall_left": "wall left -> yaw right (DNg02 R-L > 5), slip right (DNslip R-L > 5), mean DNfwd < 25 Hz",
    "C2_wall_right": "wall right -> yaw left, slip left (both > 5 Hz), mean DNfwd < 25 Hz",
    "C3_corridor": "corridor -> mean DNfwd < 10 Hz",
    "C4_floor": "floor close -> mean DNg02 > 45 Hz",
    "C5_ceiling": "ceiling close -> mean DNg02 < 15 Hz",
    "C6_obstacle_left": "obstacle ahead-left -> DNp03_L > DNp03_R + 30 Hz",
    "C7_dead_ahead": "obstacle dead ahead -> |DNp03 L-R| > 30 Hz and mean DNfwd < 10 Hz",
    "C8_haltere": "haltere right (yawing right) -> counter-yaw: DNg02 L-R > 5 Hz",
}


def weights_for(con, variant: str):
    W = con.weights.tocsc(copy=True)
    g = con.groups
    if variant.startswith("lesion:"):
        pop = variant.split(":", 1)[1]
        cols = np.concatenate([g[f"{pop}_L"], g[f"{pop}_R"]])
        W = W.tolil()
        W[:, cols] = 0
        W = W.tocsc()
        W.eliminate_zeros()
    elif variant == "wta_25_40":
        W = W.tocoo()
        r, c, v = W.row, W.col, W.data.copy()
        for s, o in (("L", "R"), ("R", "L")):
            m1 = np.isin(c, g[f"DNp03_{s}"]) & np.isin(r, g[f"PVLP_inh_{o}"])
            m2 = np.isin(c, g[f"PVLP_inh_{o}"]) & np.isin(r, g[f"DNp03_{o}"])
            v[m1] = np.sign(v[m1]) * np.maximum(1, np.round(np.abs(v[m1]) * 25 / 60))
            v[m2] = np.sign(v[m2]) * np.maximum(1, np.round(np.abs(v[m2]) * 40 / 60))
        from scipy import sparse
        W = sparse.csc_matrix((v, (r, c)), shape=W.shape)
    return W


def probe(job):
    variant, wseed, sseed = job
    con = build_minifly_nav(seed=wseed)
    W = weights_for(con, variant)
    rows = []
    for k, name in enumerate(STIM_NAMES):
        net = LIFNetwork(W, LIF, seed=1000 * sseed + k)
        for pop, mv in BIAS.items():
            for s in "LR":
                net.set_bias(con.groups[f"{pop}_{s}"], mv)
        net.run(300)
        stim = STIMULI[name]
        if stim:
            idx = np.concatenate([con.groups[gname] for gname in stim])
            rate = np.concatenate([np.full(con.groups[gname].size, hz, np.float32) for gname, hz in stim.items()])
            net.set_input(idx, rate)
        counts, _ = net.run(1000)
        rows.append({"variant": variant, "wiring_seed": wseed, "sim_seed": sseed, "stimulus": STIM_SHORT[k],
                     **{gname: float(counts[con.groups[gname]].mean()) for gname in OUT_GROUPS}})
    return rows


def criteria(df_one: pd.DataFrame) -> dict:
    r = {row.stimulus: row for row in df_one.itertuples()}
    fwd = lambda x: 0.5 * (x.DNfwd_L + x.DNfwd_R)  # noqa: E731
    g02 = lambda x: 0.5 * (x.DNg02_L + x.DNg02_R)  # noqa: E731
    wl, wr = r["wall_left"], r["wall_right"]
    dead = r["obstacle_dead_ahead"]
    return {
        "C1_wall_left": (wl.DNg02_R - wl.DNg02_L > MARGIN) and (wl.DNslip_R - wl.DNslip_L > MARGIN) and fwd(wl) < 25,
        "C2_wall_right": (wr.DNg02_L - wr.DNg02_R > MARGIN) and (wr.DNslip_L - wr.DNslip_R > MARGIN) and fwd(wr) < 25,
        "C3_corridor": fwd(r["corridor"]) < 10,
        "C4_floor": g02(r["floor_close"]) > 45,
        "C5_ceiling": g02(r["ceiling_close"]) < 15,
        "C6_obstacle_left": r["obstacle_ahead_left"].DNp03_L > r["obstacle_ahead_left"].DNp03_R + 30,
        "C7_dead_ahead": abs(dead.DNp03_L - dead.DNp03_R) > 30 and fwd(dead) < 10,
        "C8_haltere": r["haltere_right"].DNg02_L - r["haltere_right"].DNg02_R > MARGIN,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    wseeds, sseeds = (WIRING_SEEDS[:2], SIM_SEEDS[:1]) if a.quick else (WIRING_SEEDS, SIM_SEEDS)
    variants = ["intact"] + [f"lesion:{p}" for p in LESION_POPS] + ["wta_25_40"]
    jobs = [(v, w, s) for v in variants for w in wseeds for s in sseeds]
    with Pool(a.workers) as pool:
        rates = pd.DataFrame([row for rows in pool.map(probe, jobs) for row in rows])
    tag = "_quick" if a.quick else ""
    RESULTS.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rates.to_csv(RESULTS / f"reflex_rates{tag}.csv", index=False)

    crit = []
    for (v, w, s), d in rates.groupby(["variant", "wiring_seed", "sim_seed"]):
        c = criteria(d)
        crit.append({"variant": v, "wiring_seed": w, "sim_seed": s, **c, "n_pass": int(sum(c.values()))})
    crit = pd.DataFrame(crit)
    crit.to_csv(RESULTS / f"reflex_criteria{tag}.csv", index=False)

    intact = rates[rates.variant == "intact"]
    summ = intact.groupby("stimulus", sort=False)[OUT_GROUPS].agg(["mean", "std"]).round(1)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reindex(STIM_SHORT)
    summ.to_csv(RESULTS / f"reflex_summary{tag}.csv")
    ci = crit[crit.variant == "intact"]
    ci.groupby("wiring_seed")["n_pass"].agg(["mean", "min", "max"]).to_csv(RESULTS / f"reflex_criteria_by_seed{tag}.csv")

    base = ci[list(CRITERIA)].mean()
    les = []
    for v in variants[:-1]:
        cv = crit[crit.variant == v]
        rate_c = cv[list(CRITERIA)].mean()
        lost = [k for k in CRITERIA if base[k] >= 0.9 and rate_c[k] < 0.5]
        les.append({"variant": v, "n_runs": len(cv), "criteria_passed_mean": cv.n_pass.mean(), "criteria_passed_sd": cv.n_pass.std(),
                    **{k: rate_c[k] for k in CRITERIA}, "lost_reflexes": "; ".join(lost) if lost else "none"})
    pd.DataFrame(les).to_csv(RESULTS / f"lesions{tag}.csv", index=False)

    dead = rates[rates.stimulus == "obstacle_dead_ahead"].copy()
    dead = dead[dead.variant.isin(["intact", "wta_25_40"])]
    dead["DNp03_abs_diff"] = (dead.DNp03_L - dead.DNp03_R).abs()
    dead[["variant", "wiring_seed", "sim_seed", "DNp03_L", "DNp03_R", "DNp03_abs_diff"]].to_csv(RESULTS / f"wta{tag}.csv", index=False)

    figures(rates, crit, pd.DataFrame(les), dead, tag)
    print(f"{len(jobs)} probe runs ({len(jobs) * len(STIM_NAMES)} network simulations) done -> results/")
    print("intact criteria passed:", ci.n_pass.mean().round(2), "+-", ci.n_pass.std().round(2), f"(n={len(ci)})")


def figures(rates, crit, les, dead, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    intact = rates[rates.variant == "intact"]
    # --- output rates per stimulus
    pairs = [("DNg02", "#2a9d8f"), ("DNfwd", "#e9c46a"), ("DNslip", "#8d6cd9"), ("DNp03", "#e76f51")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), sharey=True)
    x = np.arange(len(STIM_SHORT))
    for ax, (p, colr) in zip(axes, pairs):
        for j, (s, alpha) in enumerate((("L", 0.55), ("R", 1.0))):
            m = intact.groupby("stimulus")[f"{p}_{s}"].mean().reindex(STIM_SHORT)
            sd = intact.groupby("stimulus")[f"{p}_{s}"].std().reindex(STIM_SHORT)
            ax.barh(x + (j - 0.5) * 0.38, m, 0.38, xerr=sd, color=colr, alpha=alpha, label=f"{p}_{s}", error_kw={"lw": 0.8})
        ax.set_title(p)
        ax.set_xlabel("rate (Hz)")
        ax.legend(fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(x, STIM_SHORT)
    axes[0].invert_yaxis()
    fig.suptitle(f"MiniFly-Nav output rates per stimulus (mean ± sd, {intact.wiring_seed.nunique()} wiring × {intact.sim_seed.nunique()} LIF seeds)")
    fig.tight_layout()
    fig.savefig(FIG / f"fig_reflex_rates{tag}.png", dpi=150)
    plt.close(fig)
    # --- lesions: criteria passed + per-criterion heatmap
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.6]})
    names = [v.replace("lesion:", "−") for v in les.variant]
    a1.barh(names, les.criteria_passed_mean, xerr=les.criteria_passed_sd, color=["#2a9d8f"] + ["#e76f51"] * (len(les) - 1))
    a1.set_xlim(0, 8)
    a1.set_xlabel("criteria passed (of 8)")
    a1.invert_yaxis()
    a1.spines[["top", "right"]].set_visible(False)
    H = les[list(CRITERIA)].to_numpy(float)
    im = a2.imshow(H, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    a2.set_yticks(range(len(names)), names)
    a2.set_xticks(range(len(CRITERIA)), [k.split("_", 1)[1] for k in CRITERIA], rotation=35, ha="right")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            a2.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if H[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=a2, label="pass rate")
    fig.suptitle("Lesions: outgoing synapses of each population set to zero (both sides)")
    fig.tight_layout()
    fig.savefig(FIG / f"fig_lesions{tag}.png", dpi=150)
    plt.close(fig)
    # --- WTA
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, v in enumerate(["wta_25_40", "intact"]):
        d = dead[dead.variant == v]
        ax.scatter(np.full(len(d), i) + np.random.default_rng(0).uniform(-0.12, 0.12, len(d)), d.DNp03_abs_diff, s=18, alpha=0.8)
        ax.errorbar(i + 0.25, d.DNp03_abs_diff.mean(), d.DNp03_abs_diff.std(), fmt="o", color="k", capsize=4)
    ax.axhline(30, ls="--", c="grey", lw=0.8)
    ax.set_xticks([0, 1], ["25/40 synapses\n(MiniFly)", "60/60 synapses\n(MiniFly-Nav)"])
    ax.set_ylabel("|DNp03_L − DNp03_R| (Hz), obstacle dead ahead")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / f"fig_wta{tag}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
