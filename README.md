# Multi-Agent RL + MPC for Multi-Drone Navigation

A hierarchical control architecture for a two-drone team operating in a cluttered
environment that move autonomously. The high-level policy is trained with **Multi-Agent Proximal Policy
Optimisation (MAPPO)** under the **Centralised Training, Decentralised Execution**
paradigm; a per-drone **Model Predictive Control (MPC)** safety filter projects
the policy's velocity reference onto a feasible set that respects obstacle
clearance, inter-drone separation and velocity bounds.

This repository accompanies my AIMS Rwanda MSc thesis
_"A Study on Distributed Intelligent Control and Coordination of Multi-Drone
Autonomous Systems"_ (June 2026) by Joseph Adu Gyamfi Forson, supervised by
Dr. rer. nat. habil. Abebe Geletu W. Selassie (German Research Chair, AIMS Rwanda)
and Dr. Roger Fidèle Ranomenjanahary (AIMS Rwanda).

---

## What you'll see

A pair of Crazyflie-class quadrotors fly in leader–follower formation from a
fixed start to a randomly sampled goal in a corridor with 3–4 (or 5, in the demos)
cylindrical obstacles per episode. Every drone has
its own onboard sensing like LiDAR scan and acts on it without any central server at runtime.

The trained policy reaches its goal in **99.8 %** of in-distribution episodes
(3–4 obstacles) and **99.6 %** of out-of-distribution episodes (5 obstacles)
across 1000-episode evaluations. With the MPC safety filter active, drone–drone
collisions are eliminated (0.0 %) and drone–obstacle contacts are nearly halved
(31.3 % → 17.3 %) at a small efficiency cost.

## Visual demo

The PyBullet demo renders the drones, cylindrical obstacles, and goal markers
used during evaluation. These screenshots come from the `mappo_mpc` demo.

![Two drones navigating a four-obstacle PyBullet scene](mappo_mpc/screenshots/drones_obs.png)

_Two-drone navigation scene with four cylindrical obstacles._

![Close-up of the two-drone formation](mappo_mpc/screenshots/drone_image.png)

_Close-up of the Crazyflie-class drones during simulation._

---

## Repository layout

```
.
├── mappo_mpc/           # In-distribution demo: 3-4 obstacles per episode
└── mappo_mpc_5obs/      # Out-of-distribution demo: 5 obstacles per episode
```

Both directories share the same trained policy (`models_v2/actor_final.pt`),
the same MAPPO + MPC architecture, and the same demo wrapper. They differ only
in the number of obstacles each episode spawns.

Inside each directory:

```
sim_gui.py             # Interactive PyBullet demo (the main thing to run)
evaluate.py            # Headless evaluation over N episodes
train_mappo.py         # MAPPO training script (CTDE)
drone_mpc.py           # Per-drone MPC safety filter (CasADi + IPOPT)
env_pybullet.py        # DroneSwarmEnv wrapping gym-pybullet-drones
plot_trajectories.py   # Render trajectory maps for individual episodes
models_v2/             # Trained policy checkpoint + training CSV
```

---

## Installation

Tested with Python 3.10. From a fresh virtual environment:

```bash
git clone https://github.com/josephforson285/Multi_agent_RL_for_drones.git
cd Multi_agent_RL_for_drones
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

If the `gym-pybullet-drones` install fails from PyPI, install it from source:

```bash
pip install git+https://github.com/utiasDSL/gym-pybullet-drones.git
```

---

## Quickstart — run the demos

Both demos open a PyBullet window. The chase camera tracks the drones; use the
mouse to zoom (wheel) and rotate (right-click drag). If the zoom and panning doesn't work, hold ctrl while
dragging or zooming.

### Demo 1 (3–4 obstacles)

```bash
cd mappo_mpc
python sim_gui.py
```

The default behaviour:

- Loads `models_v2/actor_final.pt`
- 3 or 4 obstacles per episode
- Trained MAPPO policy navigates the long approach
- MPC safety filter is **on**
- Episode auto-randomises to a new goal between flights

### Demo2 (5 obstacles)

```bash
cd mappo_mpc_5obs
python sim_gui.py
```

Same architecture, same trained policy — but every episode spawns **5
obstacles**, one above the training distribution's maximum. This visually
demonstrates the policy's generalisation to denser configurations than it
ever encountered during training.

### Demo cmd options

Both `sim_gui.py` scripts accept the same flags:

| Flag                                | Effect                                                                       |
| ----------------------------------- | ---------------------------------------------------------------------------- |
| `--no-mpc`                          | Disable the MPC safety filter (raw MARL policy; more dramatic, more crashes) |
| `--no-retry`                        | Show failed episodes too (do not auto-retry)                                 |
| `--show-lidar`                      | Draw the 36 LiDAR rays per drone every frame                                 |
| `--random-policy`                   | Bypass the checkpoint and run with random actions                            |
| `--model PATH`                      | Load a different checkpoint                                                  |
| `--n-obs N` _(mappo_mpc_5obs only)_ | Override obstacle count (default 5)                                          |

Example side-by-side comparison of with vs without the safety filter:

```bash
# Terminal 1 — safe version
cd mappo_mpc && python sim_gui.py

# Terminal 2 — same trained policy, no MPC
cd mappo_mpc && python sim_gui.py --no-mpc
```

---

## Reproduce the thesis' evaluation

The headline numbers in the thesis come from 1000-episode evaluations. To
reproduce a smaller batch:

```bash
# 3-4 obstacles
cd mappo_mpc
python evaluate.py --episodes 100               # MARL only
python evaluate.py --episodes 100 --use-mpc     # MARL + MPC

# 5 obstacles
cd ../mappo_mpc_5obs
python evaluate.py --episodes 100 --n-obs 5 --use-mpc
```

Results are written to `results/eval_per_episode.csv`.

---

## Re-train the policy

The trained policy is checked in (`models_v2/actor_final.pt`). To train from
scratch (≈10 hours on a CPU; faster on a GPU):

```bash
cd mappo_mpc
python train_mappo.py --total-steps 10000000 --save-dir models_v2
```

---

## Citing this work

If you use this code, please cite the underlying thesis:

```
@mastersthesis{forson2026multidrone,
  author = {Joseph Adu Gyamfi Forson},
  title  = {A Study on Distributed Intelligent Control and Coordination of
            Multi-Drone Autonomous Systems},
  school = {African Institute for Mathematical Sciences (AIMS) Rwanda},
  year   = {2026}
}
```

---

## Key papers the architecture is built on

| Paper                                                                                                                                                    | Role in this work                                         |
| -------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| Yu, C. et al. _The Surprising Effectiveness of PPO in Cooperative MARL_. NeurIPS 2021.                                                                   | MAPPO and the CTDE recipe with a centralised critic       |
| Schulman, J. et al. _Proximal Policy Optimization Algorithms_. arXiv:1707.06347, 2017.                                                                   | The PPO clipped surrogate objective on which MAPPO builds |
| Lowe, R. et al. _Multi-Agent Actor-Critic for Mixed Cooperative–Competitive Environments_. NeurIPS 2017.                                                 | MADDPG — the CTDE precursor we contrast against           |
| Oliehoek, F. A. and Amato, C. _A Concise Introduction to Decentralized POMDPs_. Springer, 2016.                                                          | Dec-POMDP framework used to formalise the problem         |
| Panerati, J. et al. _Learning to Fly — a Gym Environment with PyBullet Physics for Reinforcement Learning of Multi-Agent Quadcopter Control_. IROS 2021. | `gym-pybullet-drones` simulator                           |
| Hwangbo, J. et al. _Control of a Quadrotor with Reinforcement Learning_. RA-L 2017.                                                                      | RL-for-quadrotor antecedent                               |

---

## Acknowledgements

This work was carried out at the African Institute for Mathematical Sciences
(AIMS) Rwanda under the German Research Chair programme. Particular thanks go
to my supervisor Dr. Abebe Geletu W. Selassie and my co-supervisor
Dr. Roger Fidèle Ranomenjanahary for their guidance and feedback throughout
the project.
