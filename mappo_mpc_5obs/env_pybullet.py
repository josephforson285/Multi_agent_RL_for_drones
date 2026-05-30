#!/usr/bin/env python3
"""
PyBullet-based DroneSwarmEnv 2-drone leader-follower with
domain-randomised obstacle layouts and LiDAR-based perception.

  - Obstacles sampled per episode drawn uniformly random,
  - Perception is a 36-ray horizontal LiDAR

Observation per drone (51-dim):
  [ 0: 3]  position
  [ 3: 6]  velocity
  [ 6: 9]  euler angles
  [ 9:12]  goal offset (relative: goal_i - pos_i)
  [12:15]  relative position of the other drone
  [15:51]  36 normalised LiDAR ray distances in [0, 1]
"""

import numpy as np
from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics
import pybullet as p

# Team & observation
NUM_DRONES   = 2
N_RAYS       = 36
LIDAR_RANGE  = 3.0     
OBS_DIM      = 15 + N_RAYS

# Obstacles 
N_OBS_MIN    = 3          
N_OBS_MAX    = 4          
                           
OBS_RADIUS   = 0.20

# Safety thresholds 
D_MIN        = 0.30      # inter-drone collision threshold
D_OBS        = 0.25      # drone-obstacle 2D collision threshold
V_MAX        = 0.25
DT           = 1.0 / 30.0
MAX_STEPS    = 900

# Workspace 
ARENA = dict(x=(-1.0, 6.0), y=(-3.0, 3.0), z=(0.1, 2.5))

# Obstacle spawn region
OBS_SPAWN = dict(x=(0.8, 4.0), y=(-1.0, 1.0), z=(1.0, 1.0))

# Reasonable clearance
OBS_CLEAR_FROM_DRONE = 0.7   
OBS_CLEAR_FROM_GOAL  = 1.0   
OBS_CLEAR_FROM_OBS   = 0.80  
                             
                            

# Goals
GOAL_RANGE  = dict(x=(4.2, 5.0), y=(-1.5, 1.5))
GOAL_RADIUS = 0.20   # radius for the yellow sphere

DESIRED_OFFSETS = {
    1: np.array([-0.5, 0.0, 0.0]),
}

START_POS = np.array([
    [ 0.0,  0.0, 1.0],   # leader
    [-0.5,  0.0, 1.0],   # follower = 0.5 m directly behind
])

GOAL_POS = np.array([
    [4.5,  0.0, 1.0],
    [4.0,  0.0, 1.0],
])

# Reward weights 
W_GOAL     = 0.0
W_PROGRESS = 25.0                            
                          
W_FORM     = 0.2          

W_COLL     = 5.0
W_OBS      = 1.0          

D_OBS_BUFFER = 0.4         
                        
FORM_DECAY = 0.5


def _sample_obstacles(leader_goal: np.ndarray, follower_goal: np.ndarray,
                      max_tries_per_obs: int = 200,
                      n_override: int = None) -> list:
    """
    Returns resonable passable obstacle samples for every spawn,
    Responsible for placements
    """
    n = (int(n_override) if n_override is not None
         else int(np.random.randint(N_OBS_MIN, N_OBS_MAX + 1)))
    starts = [START_POS[i] for i in range(NUM_DRONES)]
    goals  = [leader_goal, follower_goal]

    placed = []
    for k in range(n):
        for _try in range(max_tries_per_obs):
            x = float(np.random.uniform(*OBS_SPAWN['x']))
            y = float(np.random.uniform(*OBS_SPAWN['y']))
            z = float(np.random.uniform(*OBS_SPAWN['z']))
            cand = np.array([x, y, z], dtype=np.float32)

            # Reject if too close to any drone start 
            if any(np.linalg.norm(cand[:2] - s[:2]) < OBS_CLEAR_FROM_DRONE
                   for s in starts):
                continue
            # Reject if too close to any goal
            if any(np.linalg.norm(cand[:2] - g[:2]) < OBS_CLEAR_FROM_GOAL
                   for g in goals):
                continue
            # Reject if too close to a previously placed obstacle
            if any(np.linalg.norm(cand[:2] - p[:2]) < OBS_CLEAR_FROM_OBS
                   for p in placed):
                continue
            placed.append(cand)
            break
        else:
           # Warn that the obstacles are not passable based on the number of obstacles
           # in the corridor
            print(f"  [warn] _sample_obstacles: could not place obstacle "
                  f"{k+1}/{n} after {max_tries_per_obs} tries "
                  f"(goals={leader_goal[:2]}); episode will have {len(placed)} obstacles")
    return placed


class DroneSwarmEnv:
    """2-drone PyBullet env with random obstacle layouts and LiDAR sensing."""


    def __init__(self, gui: bool = True, n_obs_override: int = None):
        self.gui         = gui
        self._n_obs_override = n_obs_override
        self._step_n     = 0
        self._env        = None
        self._obs_ids    = []          
        self._obstacles  = []          
        self._drone_ids  = []          
        self._arrived    = [False] * NUM_DRONES   # one-shot first-arrival flag per drone
        self._goals      = GOAL_POS.copy()
        self._prev_obs   = None
        self._build_env(initial=True)

    #  PyBullet bookkeeping 

    def _build_env(self, initial: bool = False):
        """Create or reset the underlying VelocityAviary."""
        if self._env is not None:
            self._remove_obstacles()
            self._env.reset()
            self._add_obstacles()
            self._cache_drone_ids()
            return
        self._env = VelocityAviary(
            drone_model    = DroneModel.CF2X,
            num_drones     = NUM_DRONES,
            initial_xyzs   = START_POS,
            physics        = Physics.PYB,
            pyb_freq       = 240,
            ctrl_freq      = 30,
            gui            = self.gui,
            record         = False,
            obstacles      = False,
            user_debug_gui = False,
        )
        self._cache_drone_ids()
        self._add_obstacles()

    def _cache_drone_ids(self):
        self._drone_ids = list(self._env.DRONE_IDS)

    def get_contacts(self, surface_tol: float = 0.02):
        """Return (drone_obstacle_contact, drone_drone_contact) booleans.
        """

        client = self._env.getPyBulletClient()
        do_contact = False
        for drone_id in self._drone_ids:
            for obs_id in self._obs_ids:
                close = p.getClosestPoints(bodyA=drone_id, bodyB=obs_id,
                                           distance=surface_tol,
                                           physicsClientId=client)
                if close:
                    do_contact = True
                    break
            if do_contact:
                break
        dd_contact = False
        for i in range(len(self._drone_ids)):
            for j in range(i + 1, len(self._drone_ids)):
                close = p.getClosestPoints(bodyA=self._drone_ids[i],
                                           bodyB=self._drone_ids[j],
                                           distance=surface_tol,
                                           physicsClientId=client)
                if close:
                    dd_contact = True
                    break
            if dd_contact:
                break
        return do_contact, dd_contact

    def _remove_obstacles(self):
        import pybullet as p
        client = self._env.getPyBulletClient()
        for body_id in self._obs_ids:
            p.removeBody(body_id, physicsClientId=client)
        self._obs_ids = []

    def _add_obstacles(self):
        """Spawn the obstacles in self._obstacles into PyBullet."""
        client = self._env.getPyBulletClient()
        cyl_height = 2.0
        for obs in self._obstacles:
            col = p.createCollisionShape(
                p.GEOM_CYLINDER, radius=OBS_RADIUS,
                height=cyl_height, physicsClientId=client)
            vis = p.createVisualShape(
                p.GEOM_CYLINDER, radius=OBS_RADIUS,
                length=cyl_height,
                rgbaColor=[0.20, 0.85, 0.20, 1.0],   # green like the screenshot
                physicsClientId=client)
            body_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=[float(obs[0]), float(obs[1]), float(obs[2])],
                physicsClientId=client)
            self._obs_ids.append(body_id)

    # Sensing 

    def _lidar_scan(self, drone_pos: np.ndarray) -> np.ndarray:
        """36 horizontal ray distances 
        """
      
        client = self._env.getPyBulletClient()
        angles = np.linspace(0.0, 2 * np.pi, N_RAYS, endpoint=False)
        # rays cast horizontally
        ends = drone_pos[None, :] + LIDAR_RANGE * np.stack(
            [np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1
        )
        starts = np.tile(drone_pos, (N_RAYS, 1))
        results = p.rayTestBatch(
            starts.tolist(), ends.tolist(), physicsClientId=client
        )
        drone_id_set = set(self._drone_ids)
        # Dont treat drones as fixed obstacles, filter them out.
        dists = np.array([
            (r[2] if r[0] not in drone_id_set else 1.0) * LIDAR_RANGE
            for r in results
        ], dtype=np.float32)
        return dists / LIDAR_RANGE   # normalised to [0, 1]

    def _get_obs(self) -> np.ndarray:
        obs   = np.zeros((NUM_DRONES, OBS_DIM), dtype=np.float32)
        poses = []
        for i in range(NUM_DRONES):
            s     = self._env._getDroneStateVector(i)
            pos   = s[0:3].astype(np.float32)
            vel   = s[10:13].astype(np.float32)
            euler = s[7:10].astype(np.float32)
            poses.append(pos)
            obs[i, 0:3]  = pos
            obs[i, 3:6]  = vel
            obs[i, 6:9]  = euler
            obs[i, 9:12] = self._goals[i] - pos

        for i in range(NUM_DRONES):
            # neighbour relative position 
            rel_idx = 12
            for j in range(NUM_DRONES):
                if j != i:
                    obs[i, rel_idx:rel_idx+3] = poses[j] - poses[i]
                    rel_idx += 3
            # LiDAR scan from drone i
            obs[i, 15:15 + N_RAYS] = self._lidar_scan(poses[i])

        return obs

    # Reward 

    def _compute_reward(self, obs: np.ndarray) -> float:
        reward = 0.0
        n      = NUM_DRONES
        poses  = [obs[i, 0:3] for i in range(n)]

        # Goal reward
        goal_err = sum(float(np.linalg.norm(poses[i] - self._goals[i])) for i in range(n))
        reward -= W_GOAL * goal_err / n

        # Relaxable formation penalty; fade near any obstacle
        if self._obstacles:
            min_obs_dist = min(
                float(np.linalg.norm(poses[i][:2] - obs_pos[:2]))
                for i in range(n) for obs_pos in self._obstacles
            )
        else:
            min_obs_dist = float('inf')
        form_weight = min(1.0, max(0.0, (min_obs_dist - D_OBS) / FORM_DECAY))

        form_err = 0.0
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                desired_rel = (DESIRED_OFFSETS.get(i, np.zeros(3))
                               - DESIRED_OFFSETS.get(j, np.zeros(3)))
                actual_rel  = poses[i] - poses[j]
                form_err   += float(np.linalg.norm(actual_rel - desired_rel))
        reward -= W_FORM * form_weight * form_err / (n * (n - 1))

        # Drone-drone collision Penalty
        for i in range(n):
            for j in range(i+1, n):
                if float(np.linalg.norm(poses[i] - poses[j])) < D_MIN:
                    reward -= W_COLL

        # Drone-obstacle penalty gradually graded  based on the buffer and proximity
        denom = max(D_OBS_BUFFER - D_OBS, 1e-6)
        for i in range(n):
            for obs_pos in self._obstacles:
                d = float(np.linalg.norm(poses[i][:2] - obs_pos[:2]))
                if d < D_OBS_BUFFER:
                    t = max(0.0, (D_OBS_BUFFER - d) / denom)   # 0 at buffer, 1 at D_OBS, >1 below
                    reward -= W_OBS * (t ** 2)

        return reward

    # Public API 

    def reset(self, leader_goal: np.ndarray = None) -> np.ndarray:
        # Sample a leader goal first 
        if leader_goal is None:
            gx = float(np.random.uniform(*GOAL_RANGE['x']))
            gy = float(np.random.uniform(*GOAL_RANGE['y']))
            leader_goal = np.array([gx, gy, 1.0])
        self._goals = np.array([
            leader_goal,
            leader_goal + DESIRED_OFFSETS[1],
        ])

        # Sample obstacle layout
        self._obstacles = _sample_obstacles(self._goals[0], self._goals[1],
                                            n_override=self._n_obs_override)
        self._build_env()

        self._step_n = 0
        self._arrived = [False] * NUM_DRONES   # reset arrival flags each episode
        obs = self._get_obs()
        self._prev_obs = obs.copy()
        return obs

    def step(self, actions: np.ndarray):
        """actions: velocity commands in m/s, clipped to V_MAX."""
        actions = np.clip(actions, -V_MAX, V_MAX).astype(np.float32)
        act4 = np.zeros((NUM_DRONES, 4), dtype=np.float32)
        for i in range(NUM_DRONES):
            v     = actions[i]
            speed = float(np.linalg.norm(v))
            if speed > 1e-6:
                act4[i, 0:3] = v / speed
                act4[i, 3]   = min(speed / V_MAX, 1.0)
        self._env.step(act4)
        self._step_n += 1
        obs    = self._get_obs()
        reward = self._compute_reward(obs)

        # Potential based progress shaping
        prev_dist = sum(float(np.linalg.norm(self._prev_obs[i, 0:3] - self._goals[i]))
                        for i in range(NUM_DRONES))
        curr_dist = sum(float(np.linalg.norm(obs[i, 0:3] - self._goals[i]))
                        for i in range(NUM_DRONES))
        reward += W_PROGRESS * (prev_dist - curr_dist)
        self._prev_obs = obs.copy()

        # ONE-SHOT per-drone arrival bonus (no hovering exploit).
        per_drone_at_goal = [
            float(np.linalg.norm(obs[i, 0:3] - self._goals[i])) < GOAL_RADIUS
            for i in range(NUM_DRONES)
        ]
        for i in range(NUM_DRONES):
            if per_drone_at_goal[i] and not self._arrived[i]:
                reward += 50.0
                self._arrived[i] = True

        at_goal = all(per_drone_at_goal)
        if at_goal:
            reward += 100.0   # both arrival bonus

        out_of_bounds = any(
            not (ARENA['x'][0] <= obs[i, 0] <= ARENA['x'][1] and
                 ARENA['y'][0] <= obs[i, 1] <= ARENA['y'][1] and
                 ARENA['z'][0] <= obs[i, 2] <= ARENA['z'][1])
            for i in range(NUM_DRONES)
        )
        if out_of_bounds:
            reward -= 10.0

        terminated = at_goal or out_of_bounds
        truncated  = (self._step_n >= MAX_STEPS) and not terminated
        done       = terminated or truncated
        return obs, reward, done, {
            'success':       at_goal,
            'out_of_bounds': out_of_bounds,
            'terminated':    terminated,
            'truncated':     truncated,
        }

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None
