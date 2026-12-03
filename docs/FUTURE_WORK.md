# Future work

Ideas that are **not implemented**. Each one says what it would test and what it would cost on the machine used for [results/SUMMARY.md](../results/SUMMARY.md): one 240-s cave flight takes about 61 s of wall-clock time in batch Webots with GPU rendering.

## 1. Reinforcement learning on the connectome

MiniFly-Nav's weights were chosen by hand with the "synaptic budget" rule ([MINIFLY_NAV.md](MINIFLY_NAV.md) §3). The question is whether reward alone finds similar weights. It might confirm the hand-wired design, or it might find a better circuit that no longer looks like a fly.

The flight can be written as a Markov decision process (MDP):

| | definition |
|---|---|
| state | what the network receives: optic flow, looming and haltere input rates (and, internally, its own membrane state) |
| action | flight command: throttle, yaw, forward, lateral |
| transition | Webots physics + LIF network, one 32 ms control step |
| reward | + metres of progress around the loop, − penalty per contact, − larger penalty per flip, small penalty for jerky commands |
| episode | 60 s of flight, γ = 0.99 |

The LIF network is not differentiable (spikes, thresholds), so backpropagation does not apply. Two families of methods do work.

### 1a. Policy search on projection gains (recommended first)

- **Parameters.** One multiplicative gain per projection, for example `LPTC_tr → DNg02 × 1.3` or `LPLC2 → DNp03 × 0.8`. Optionally add the tonic biases (DNg02, DNfwd) and the input gains (`flow_sat_rad_s`, `loom_floor_per_s`). That gives a few dozen parameters, not the 53 990 individual synapses.
- **Constraints so the result is still a connectome.**
  - Only existing connections can change; no new connections are added.
  - Signs are fixed: an excitatory population stays excitatory (Dale's law).
  - Gains are bounded, for example to [0.25, 4].
- **Method.** Cross-entropy method (CEM) or an evolution strategy. Both need only numpy and are reproducible with fixed seeds.
- **Training and test.** Train on new cave seeds and test on the 10 caves of Table 4, so the comparison with the hand-wired brain and the baselines is held out.
- **Circuit file.** The learned gains live in a separate file applied when the network is loaded; `minifly_nav.py` is not edited.
- **Cost.** About 16 candidates × 25 generations × 3 caves of 60-s episodes is roughly 1 200 episodes, or about 2 h with 3 Webots instances in parallel if episodes are reset inside one Webots process.
- **Analysis.**
  - Compare the learned gains with the hand-chosen ones: which pathways does reward strengthen or silence?
  - Re-run `experiments/robustness_lesions.py` on the learned network: does it still pass the 8 reflex criteria, or does it fly better by abandoning some of them?
  - Report learning curves and held-out flights the same way as Table 4.

A lighter variant keeps the connectome fixed and learns only the read-out, a linear map from the 10 descending-neuron rates to the 4 commands, which replaces `NavDecoder`. The same budget can train a policy on the raw range sensors with no connectome. Comparing the two asks whether the connectome makes the control problem easier to learn.

### 1b. Reward-modulated plasticity (three-factor rules)

- **Mechanism.** Each synapse keeps an eligibility trace of recent pre/post spike coincidences. A global reward signal, like dopamine in the fly mushroom body, turns the trace into a weight change.
- **Why it is RL.** With stochastic spiking neurons this is a policy-gradient (REINFORCE) estimator: the spiking noise is the exploration. References: Seung 2003 ("hedonistic synapses"), Izhikevich 2007, Frémaux & Gerstner 2016.
- **Appeal.** It is biologically meaningful: "the fly learns while flying", in the style of DOOMFLY.
- **Cost and risk.**
  - The FlyDrones LIF simulator would need per-synapse traces.
  - Learning is slow and sensitive to the learning rate and trace time constants.
  - Convergence within a few hours of Webots time is uncertain.
  - Do this after 1a, which gives a target to compare against.

## 2. Stronger evaluation of the current brain

- **More than one wiring in Webots.** Only wiring seed 11 has flown; seeds 1–10 were only probed. Flying all 10 seeds in the 10 caves (100 runs, about 1 h 40 on the GPU) would give a variance across brains, not only across caves.
- **Better metrics.**
  - Time in contact, not only contact onsets: the no-brain baseline is under-counted.
  - 3D clearance from the supervisor (distance to the nearest rock in any direction), instead of the 4 horizontal range sensors.
  - Exploration coverage (area visited), so that zig-zag distance is not mistaken for progress.
- **Blind reflex criteria.** Write the criteria before running new wiring variants, so the pass rates are a real test.
- **Renderer robustness.** Add small camera noise or lighting changes and measure how often the rare contacts flip, since llvmpipe vs GPU rendering already changed some of them.

## 3. Circuit and behaviour

- **Rear eye.** Backing off after a giant-fiber trigger is currently blind.
- **Flight / no-flight state.** The tonic DNfwd drive means the drone never stops. A hover or landing state would need a second internal state, like the real fly's flight switch.
- **Real cell types.** Replace the engineered populations (LPTC_tr, SPD_inh, VNT, DRS_inh, DNfwd, DNslip) with MaleCNS cell types found in the connectome. For example, search for neurons downstream of lobula-plate T4a that reach descending neurons.
- **Other worlds.** Textured versions of the Bitcraze apartment, narrower tunnels, moving obstacles.
