#!/usr/bin/env python3
"""
Evaluation script for the trained MAPPO policy.

Runs N episodes with random leader goals and reports:
  success_rate       — fraction of episodes reaching at_goal
  mean_ep_return     — average episode reward
  mean_ep_length     — average steps per episode
  mean_form_err      — mean formation-error (m) over non-obstacle segments
  collision_rate     — fraction of episodes with any drone-drone contact
  obs_hit_rate       — fraction of episodes with any drone-obstacle contact
  oob_rate           — fraction of episodes exiting the arena

Usage:
  python evaluate.py --model results/models_v12/actor_2500.pt --episodes 1000

"""

import argparse
import csv
import os
import numpy as np
import torch

from env_pybullet import (
    DroneSwarmEnv, NUM_DRONES, OBS_DIM,
    DESIRED_OFFSETS, D_MIN, D_OBS,
)
from train_mappo import Actor, RunningNorm, V_MAX
from drone_mpc import DroneMPC


def load_policy(path: str):
    ckpt  = torch.load(path, map_location='cpu', weights_only=False)
    actor = Actor(obs_dim=OBS_DIM)
    actor.load_state_dict(ckpt['actor'])
    actor.eval()
    norm_local = RunningNorm(OBS_DIM)
    norm_local.__dict__.update(ckpt['norm_local'])
    return actor, norm_local


def act(actor, obs_norm: np.ndarray, deterministic: bool) -> np.ndarray:
    """Run policy on normalised obs (2, 55). Returns actions (2, 3)."""
    obs_t = torch.tensor(obs_norm, dtype=torch.float32)
    with torch.no_grad():
        if deterministic:
            # Use distribution mean → V_MAX * tanh(mean_head(x))
            h    = actor.net(obs_t)
            mean = actor.mean_head(h)
            a    = V_MAX * torch.tanh(mean)
        else:
            a, _, _ = actor.get_action(obs_t)
    return a.numpy()


def formation_error(poses: list) -> float:
    """Mean pairwise |actual_rel - desired_rel across ordered drone pairs."""
    n   = len(poses)
    tot = 0.0
    cnt = 0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            desired = (DESIRED_OFFSETS.get(i, np.zeros(3))
                       - DESIRED_OFFSETS.get(j, np.zeros(3)))
            actual  = poses[i] - poses[j]
            tot    += float(np.linalg.norm(actual - desired))
            cnt    += 1
    return tot / max(cnt, 1)


def obstacle_proximity(poses: list, obstacles: list) -> float:
    """Min xy-distance from any drone to any obstacle — for filtering form-err.

    Returns +inf when there are no obstacles in the episode.
    """
    if not obstacles:
        return float('inf')
    return min(
        float(np.linalg.norm(poses[i][:2] - obs_pos[:2]))
        for i in range(len(poses)) for obs_pos in obstacles
    )


def run_episode(env, actor, norm_local, deterministic: bool,
                form_clear_thresh: float, mpc_fleet=None):
    """One episode. Returns a metrics dict. If mpc_fleet given, projects MARL action."""
    obs = env.reset()

    ep_ret     = 0.0
    steps      = 0
    form_sum   = 0.0
    form_cnt   = 0
    had_drone_collision  = False
    had_obstacle_contact = False

    while True:
        obs_n = norm_local.normalise(obs)
        a     = act(actor, obs_n, deterministic)

        # MPC safety projection — replace each v_ref with feasible v_cmd
        if mpc_fleet is not None:
            poses_now = [obs[i, 0:3].copy() for i in range(NUM_DRONES)]
            a_safe = np.zeros_like(a)
            for i, mpc in enumerate(mpc_fleet):
                others = [poses_now[j] for j in range(NUM_DRONES) if j != i]
                a_safe[i] = mpc.solve(
                    p0        = poses_now[i],
                    v_ref     = a[i],
                    other_pos = others,
                    obs_pos   = env._obstacles,    # v2: per-episode list
                )
            a = a_safe

        obs, reward, done, info = env.step(a)
        ep_ret += reward
        steps  += 1

        poses = [obs[i, 0:3] for i in range(NUM_DRONES)]

        # Formation error
        if obstacle_proximity(poses, env._obstacles) > form_clear_thresh:
            form_sum += formation_error(poses)
            form_cnt += 1

        # Collisions detect
        do_contact, dd_contact = env.get_contacts()
        if do_contact:
            had_obstacle_contact = True
        if dd_contact:
            had_drone_collision = True

        if done:
            break

    return {
        'ep_return':     ep_ret,
        'ep_length':     steps,
        'success':       int(info.get('success', False)),
        'oob':           int(info.get('out_of_bounds', False)),
        'form_err':      (form_sum / form_cnt) if form_cnt else float('nan'),
        'drone_collision':  int(had_drone_collision),
        'obstacle_contact': int(had_obstacle_contact),
    }


def summarise(rows):
    def m(key): return float(np.mean([r[key] for r in rows]))
    def mnn(key):
        vals = [r[key] for r in rows if not np.isnan(r[key])]
        return float(np.mean(vals)) if vals else float('nan')

    return {
        'episodes':         len(rows),
        'success_rate':     m('success'),
        'mean_ep_return':   m('ep_return'),
        'mean_ep_length':   m('ep_length'),
        'mean_form_err':    mnn('form_err'),
        'collision_rate':   m('drone_collision'),
        'obs_hit_rate':     m('obstacle_contact'),
        'oob_rate':         m('oob'),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model',      default='models_v2/actor_final.pt')
    ap.add_argument('--episodes',   type=int, default=100)
    ap.add_argument('--stochastic', action='store_true',
                    help='Sample actions instead of using mean (default: deterministic).')
    ap.add_argument('--gui',        action='store_true')
    ap.add_argument('--save-csv',   default='results/eval_per_episode.csv')
    ap.add_argument('--seed',       type=int, default=0)
    ap.add_argument('--use-mpc',    action='store_true',
                    help='Project MARL output through MPC safety filter.')
    ap.add_argument('--n-obs',      type=int, default=None,
                    help='Pin every episode to this fixed obstacle count, '
                         'bypassing the random [N_OBS_MIN, N_OBS_MAX] draw. '
                         'Used to test generalisation to unseen densities.')
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Loading policy: {args.model}")
    actor, norm_local = load_policy(args.model)

    mode = 'stochastic' if args.stochastic else 'deterministic'
    print(f"Running {args.episodes} episodes ({mode})")

    mpc_fleet = None
    if args.use_mpc:
        mpc_fleet = [DroneMPC(drone_id=i) for i in range(NUM_DRONES)]
        print(f"MPC safety filter ENABLED  (dt=1/30, v_max={V_MAX})")

    if args.n_obs is not None:
        print(f"Obstacle count PINNED to {args.n_obs} per episode "
              f"(generalisation evaluation)")

    env  = DroneSwarmEnv(gui=args.gui, n_obs_override=args.n_obs)
    rows = []
    for ep in range(args.episodes):
        r = run_episode(env, actor, norm_local,
                        deterministic=not args.stochastic,
                        form_clear_thresh=D_OBS + 0.5,
                        mpc_fleet=mpc_fleet)
        rows.append(r)
        print(f"  ep {ep+1:3d}/{args.episodes}  "
              f"ret={r['ep_return']:7.2f}  len={r['ep_length']:3d}  "
              f"succ={r['success']}  form_err={r['form_err']:.3f}  "
              f"dcol={r['drone_collision']}  ohit={r['obstacle_contact']}")
    env.close()

    # Per-episode CSV
    os.makedirs(os.path.dirname(args.save_csv) or '.', exist_ok=True)
    with open(args.save_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\nPer-episode data → {args.save_csv}")

    # Summary
    summary = summarise(rows)
    print("\n── Summary " + "─" * 50)
    for k, v in summary.items():
        print(f"  {k:18s} {v:.4f}" if isinstance(v, float) else f"  {k:18s} {v}")


if __name__ == '__main__':
    main()
