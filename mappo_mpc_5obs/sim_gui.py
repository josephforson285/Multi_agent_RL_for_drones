#!/usr/bin/env python3
"""
Interactive GUI simulation for DroneSwarmEnv.

Visual markers:
  Yellow spheres  — goal positions  
  Green cylinders   — static obstacles

Usage:
  python sim_gui.py                          #or
  python sim_gui.py --model path/to/ckpt.pt
  python sim_gui.py --random-policy
"""

import argparse
import os
import time
import numpy as np
import pybullet as p
import torch

from env_pybullet import (DroneSwarmEnv, NUM_DRONES, OBS_DIM,
                          DESIRED_OFFSETS, GOAL_RANGE)
from train_mappo import Actor, V_MAX
from drone_mpc import DroneMPC


# UI helpers 

class DebugUI:
    """
    Gui debugger, might be turned of after implemenetation or i might delete,
    made for my own sake.
    """

    def __init__(self, client, goals, gx, gy, speed, paused):
        self.client = client

        # Buttons (rangeMin > rangeMax → PyBullet renders as a button)
        self.pause_id   = p.addUserDebugParameter("|| Pause / Resume",  1, 0, 1, physicsClientId=client)
        self.rand_id    = p.addUserDebugParameter(">> Randomise Goals", 1, 0, 1, physicsClientId=client)
        self.goal_x_id  = p.addUserDebugParameter("Leader Goal  X", -1.0, 8.0, gx,    physicsClientId=client)
        self.goal_y_id  = p.addUserDebugParameter("Leader Goal  Y", -3.0, 3.0, gy,    physicsClientId=client)
        self.speed_id   = p.addUserDebugParameter("Sim Speed",       0.1, 3.0, speed, physicsClientId=client)

        self.pause_last = p.readUserDebugParameter(self.pause_id, physicsClientId=client)
        self.rand_last  = p.readUserDebugParameter(self.rand_id,  physicsClientId=client)

        # Goal spheres
        self.goal_bodies = []
        self._spawn_goal_spheres(goals)

        # Formation lines disabled ? its meant to be
        self.form_lines = [None] * (NUM_DRONES - 1)

    def _spawn_goal_spheres(self, goals):
        """Create (or recreate after resetSimulation) the yellow goal markers."""
        self.goal_bodies = []
        for i, gpos in enumerate(goals):
            r   = 0.14 if i == 0 else 0.09
            col = p.createCollisionShape(p.GEOM_SPHERE, radius=0.01,
                                         physicsClientId=self.client)
            vis = p.createVisualShape(p.GEOM_SPHERE, radius=r,
                                      rgbaColor=[1.0, 0.85, 0.0, 0.9],
                                      physicsClientId=self.client)
            bid = p.createMultiBody(baseMass=0,
                                    baseCollisionShapeIndex=col,
                                    baseVisualShapeIndex=vis,
                                    basePosition=list(gpos),
                                    physicsClientId=self.client)
            self.goal_bodies.append(bid)

    # Readers 

    def button_pressed(self, param_id, last_attr):
        try:
            val = p.readUserDebugParameter(param_id, physicsClientId=self.client)
        except Exception:
            return False
        last = getattr(self, last_attr)
        pressed = val > last
        setattr(self, last_attr, val)
        return pressed

    def read(self, param_id, default=1.0):
        try:
            return p.readUserDebugParameter(param_id, physicsClientId=self.client)
        except Exception:
            return default

    # Updaters 

    def update_goals(self, goals, respawn=False):
        """Move goal spheres. Pass respawn=True after env.reset() wipes the scene."""
        if respawn:
            self._spawn_goal_spheres(goals)
            return
        for bid, gpos in zip(self.goal_bodies, goals):
            try:
                p.resetBasePositionAndOrientation(bid, list(gpos), [0, 0, 0, 1],
                                                  physicsClientId=self.client)
            except Exception:
                pass

    def update_lines(self, goals):
        pass   # debug lines disabled on Intel GPU


# Main 

def _draw_lidar_overlay(env, n_rays=36, lidar_range=3.0, life_time=0.1):
    """Draw N LiDAR rays from each drone for the current frame.
 
    """
    client = env._env.getPyBulletClient()
    angles = np.linspace(0.0, 2 * np.pi, n_rays, endpoint=False)
    for i in range(NUM_DRONES):
        s   = env._env._getDroneStateVector(i)
        pos = s[0:3]
        for ang in angles:
            direction = np.array([np.cos(ang), np.sin(ang), 0.0])
            far_end   = pos + lidar_range * direction
            res       = p.rayTest(pos.tolist(), far_end.tolist(),
                                  physicsClientId=client)
            hit_frac  = res[0][2]
            actual_end = pos + hit_frac * lidar_range * direction
            colour = ([1.0, 0.2, 0.2] if hit_frac < 1.0
                      else [0.2, 1.0, 0.2])
            p.addUserDebugLine(pos.tolist(), actual_end.tolist(),
                               lineColorRGB=colour, lineWidth=1,
                               lifeTime=life_time, physicsClientId=client)


def run(actor_path, use_random, use_mpc=False, show_lidar=False, no_retry=False,
        n_obs=5):
    # Actor
    actor     = None
    norm_local = None
    if not use_random and actor_path and os.path.exists(actor_path):
        from train_mappo import RunningNorm
        actor = Actor(obs_dim=OBS_DIM)
        ckpt  = torch.load(actor_path, map_location='cpu', weights_only=False)
        actor.load_state_dict(ckpt['actor'])
        actor.eval()
        norm_local = RunningNorm(OBS_DIM)
        norm_local.__dict__.update(ckpt['norm_local'])
        print(f"Loaded actor + obs normaliser from {actor_path}")
    else:
        print("Using random policy")

    #  Mutable goals 
    from env_pybullet import GOAL_POS as _BASE
    goals = [list(g) for g in _BASE]          # list of [x, y, z]

    def sync_follower_goals():
        for i in range(1, NUM_DRONES):
            off = DESIRED_OFFSETS.get(i, np.zeros(3))
            goals[i] = [goals[0][0]+off[0], goals[0][1]+off[1], goals[0][2]+off[2]]

    #  MPC fleet (one controller per drone)
    mpc_fleet = None
    if use_mpc:
        mpc_fleet = [DroneMPC(drone_id=i) for i in range(NUM_DRONES)]
        print("MPC safety filter ENABLED ")

    # Env + initial reset 
    env = DroneSwarmEnv(gui=True, n_obs_override=n_obs)
    print(f"Obstacles per episode: {n_obs}  (generalisation demo)")
    obs = env.reset(leader_goal=np.array(goals[0]))

    # Clean demo view: hide PyBullet's right-side debug panel
    try:
        _client_id = env._env.getPyBulletClient()
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0,
                                    physicsClientId=_client_id)
        p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0,
                                    physicsClientId=_client_id)
        p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0,
                                    physicsClientId=_client_id)
        p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0,
                                    physicsClientId=_client_id)
    except Exception:
        pass

    def _print_episode_start(obs, goals, env):
        leader_p = obs[0, 0:3]
        dist     = float(np.linalg.norm(leader_p - np.array(goals[0])))
        n_obs    = len(getattr(env, '_obstacles', []) or [])
        print(f"  EPISODE start={leader_p.round(2).tolist()}  "
              f"goal={list(np.round(goals[0], 2))}  "
              f"obstacles={n_obs}  dist={dist:.2f}m")

    _print_episode_start(obs, goals, env)

    # Sim state 
    gx, gy = float(goals[0][0]), float(goals[0][1])
    speed  = 1.0
    paused = False
    ep_step = ep_ret = 0

    # initial UI 
    ui = DebugUI(env._env.getPyBulletClient(), goals, gx, gy, speed, paused)

    #Camera settings 

    _CAM_DIST_INIT  = 2.5
    _CAM_YAW_INIT   = 40.0
    _CAM_PITCH_INIT = -30.0
    def _follow_camera(obs):
        try:
            client = env._env.getPyBulletClient()
            centroid = obs[:, 0:3].mean(axis=0).tolist()
            cam = p.getDebugVisualizerCamera(physicsClientId=client)
            yaw   = float(cam[8])
            pitch = float(cam[9])
            dist  = float(cam[10])
            p.resetDebugVisualizerCamera(
                cameraDistance=dist,
                cameraYaw=yaw,
                cameraPitch=pitch,
                cameraTargetPosition=centroid,
                physicsClientId=client,
            )
        except Exception:
            pass

    try:
        p.resetDebugVisualizerCamera(
            cameraDistance=_CAM_DIST_INIT,
            cameraYaw=_CAM_YAW_INIT,
            cameraPitch=_CAM_PITCH_INIT,
            cameraTargetPosition=obs[:, 0:3].mean(axis=0).tolist(),
            physicsClientId=env._env.getPyBulletClient(),
        )
    except Exception:
        pass

    _follow_camera(obs)

    # On-screen "ARRIVED" banner 
    def _arrived_banner(obs):
        try:
            cx, cy, cz = obs[:, 0:3].mean(axis=0).tolist()
            p.addUserDebugText(
                "ARRIVED",
                textPosition=[cx, cy, cz + 0.7],
                textColorRGB=[0.1, 1.0, 0.1],
                textSize=2.2,
                lifeTime=2.0,
                physicsClientId=env._env.getPyBulletClient(),
            )
        except Exception:
            pass

    # step counter and distance-to-goal HUD
    hud_state = {'id': -1}
    def _update_hud(obs, ep_step, leader_goal):
        try:
            cx, cy, _ = obs[:, 0:3].mean(axis=0).tolist()
            dist = float(np.linalg.norm(obs[0, 0:3] - np.array(leader_goal)))
            text = f"step {ep_step:>4d}   dist {dist:4.2f} m"
            kwargs = dict(
                textPosition=[cx, cy, 2.3],
                textColorRGB=[1.0, 1.0, 1.0],
                textSize=1.4,
                physicsClientId=env._env.getPyBulletClient(),
            )
            if hud_state['id'] != -1:
                kwargs['replaceItemUniqueId'] = hud_state['id']
            hud_state['id'] = p.addUserDebugText(text, **kwargs)
        except Exception:
            pass

    print("\nSim running.  PyBullet debug panel controls are active.")
    print("  Pause / Resume  — click button")
    print("  Randomise Goals — click button")
    print("  Goal X / Y      — drag sliders\n")

    while True:
        t0     = time.time()
        client = env._env.getPyBulletClient()

        # Controls
        if ui.button_pressed(ui.pause_id, 'pause_last'):
            paused = not paused
            print("  [PAUSED]" if paused else "  [RUNNING]")

        if ui.button_pressed(ui.rand_id, 'rand_last'):
            gx = float(np.random.uniform(*GOAL_RANGE['x']))
            gy = float(np.random.uniform(*GOAL_RANGE['y']))
            goals[0] = [gx, gy, 1.0]
            sync_follower_goals()
            obs = env.reset(leader_goal=np.array([gx, gy, 1.0]))
            goals[:] = [list(g) for g in env._goals]
            ui = DebugUI(client, goals, gx, gy, speed, paused)
            ep_step = ep_ret = 0
            print(f"  Randomised → leader goal [{gx:.2f}, {gy:.2f}, 1.0]")
            _print_episode_start(obs, goals, env)
            _follow_camera(obs)
            continue

        gx    = ui.read(ui.goal_x_id)
        gy    = ui.read(ui.goal_y_id)
        speed = ui.read(ui.speed_id)

        goals[0] = [gx, gy, 1.0]
        sync_follower_goals()
        env._goals = np.array(goals)

        # Update visuals
        ui.update_goals(goals)
        ui.update_lines(goals)

        # Step
        if not paused:
            if actor is not None:
                with torch.no_grad():
                    # Normalise obs the same way training did
                    # Action same as evaluate.py  a = v_max * tanh(mean_head(net(obs)))
                    obs_in  = norm_local.normalise(obs) if norm_local else obs
                    obs_t   = torch.tensor(obs_in, dtype=torch.float32)
                    h       = actor.net(obs_t)
                    mean    = actor.mean_head(h)
                    actions = (V_MAX * torch.tanh(mean)).numpy()
            else:
                actions = np.random.uniform(-0.4, 0.4,
                                            (NUM_DRONES, 3)).astype(np.float32)

            # MPC feature added to also guide to the goal
            HANDOFF_DIST = 1.5
            HANDOFF_K    = 1.0
            for i in range(NUM_DRONES):
                drone_pos = obs[i, 0:3]
                goal_pos  = np.array(goals[i])
                delta     = goal_pos - drone_pos
                if float(np.linalg.norm(delta)) < HANDOFF_DIST:
                    v_dock = HANDOFF_K * delta
                    speed_  = float(np.linalg.norm(v_dock))
                    if speed_ > V_MAX:
                        v_dock = v_dock * (V_MAX / speed_)
                    actions[i] = v_dock.astype(np.float32)

            # MPC safety projection (if enabled)
            if mpc_fleet is not None:
                poses_now = [obs[i, 0:3].copy() for i in range(NUM_DRONES)]
                a_safe = np.zeros_like(actions)
                for i, mpc in enumerate(mpc_fleet):
                    others = [poses_now[j] for j in range(NUM_DRONES) if j != i]
                    a_safe[i] = mpc.solve(
                        p0        = poses_now[i],
                        v_ref     = actions[i],
                        other_pos = others,
                        obs_pos   = env._obstacles,    
                    )
                actions = a_safe

            obs, reward, done, info = env.step(actions)
            ep_ret  += reward
            ep_step += 1

            
            _follow_camera(obs)

            _update_hud(obs, ep_step, goals[0])

            # LiDAR overlay  
            if show_lidar:
                _draw_lidar_overlay(env)

            if done:
                outcome = ('SUCCESS' if info.get('success') else
                           'OOB'     if info.get('out_of_bounds') else
                           'TIMEOUT')
                print(f"  Episode {outcome}  steps={ep_step}  return={ep_ret:.2f}")

                if info.get('success'):
                    _arrived_banner(obs)
                    time.sleep(2.0)
                # Auto-pick a new random goal for every reset (success or fail)
                if not no_retry:
                    gx = float(np.random.uniform(*GOAL_RANGE['x']))
                    gy = float(np.random.uniform(*GOAL_RANGE['y']))
                    goals[0] = [gx, gy, 1.0]
                    sync_follower_goals()
                    obs = env.reset(leader_goal=np.array(goals[0]))
                    if not info.get('success'):
                        print(f"  [retry — new goal {gx:.2f}, {gy:.2f}]")
                else:
                    obs = env.reset(leader_goal=np.array(goals[0]))
                goals[:] = [list(g) for g in env._goals]
 

                ui = DebugUI(client, goals, gx, gy, speed, paused)
                ep_step = ep_ret = 0
                _print_episode_start(obs, goals, env)
                _follow_camera(obs)
                continue

        # Pacing 
        elapsed = time.time() - t0
        wait    = (1.0 / 30.0) / max(float(speed), 0.1) - elapsed
        if wait > 0:
            time.sleep(wait)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model',         default='models_v2/actor_final.pt')
    ap.add_argument('--random-policy', action='store_true')
    ap.add_argument('--no-mpc',        action='store_true',
                    help='Disable the MPC safety filter (on by default).')
    ap.add_argument('--show-lidar',    action='store_true',
                    help='Draw the 36 LiDAR rays per drone in the GUI.')
    ap.add_argument('--no-retry',      action='store_true',
                    help='Disable auto-retry on failed episodes (show failures too).')
    ap.add_argument('--n-obs',         type=int, default=5,
                    help='Obstacles per episode (default 5 — outside the '
                         '3-4 training range to demo generalisation).')
    args = ap.parse_args()
    run(args.model, args.random_policy,
        use_mpc=(not args.no_mpc), show_lidar=args.show_lidar,
        n_obs=args.n_obs,
        no_retry=args.no_retry)


if __name__ == '__main__':
    main()
