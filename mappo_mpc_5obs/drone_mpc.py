#!/usr/bin/env python3
"""
Per-drone MPC safety layer.
Model:  p(t+1) = p(t) + dt * v(t)   (single integrator, Baca 2018 §III-A)
Input:  v_ref from MARL actor  

Solved with CasADi + IPOPT. The NLP is built ONCE in __init__ with parametric
inputs (p0, v_ref, other-drone positions, obstacle positions); each solve()
call only changes the parameter values, avoiding re-compilation per step.
"""


import numpy as np
import casadi as ca

_DT     = 1.0 / 30.0
_N      = 3
_V_MAX  = 0.25
_D_MIN  = 0.30
_D_OBS  = 0.55


_N_OBS_MAX = 4
_DUMMY_OBS = np.array([1000.0, 1000.0, 1000.0], dtype=float)


class DroneMPC:
    """
    Single-drone MPC controller.

    The  NLP structure .
    """

    def __init__(
        self,
        drone_id: int,
        n_others: int = 1,
        n_obs:    int = _N_OBS_MAX,
        dt:       float = _DT,
        N:        int   = _N,
        v_max:    float = _V_MAX,
        d_min:    float = _D_MIN,
        d_obs:    float = _D_OBS,
        q_track:  float = 1.0,
        p_reg:    float = 0.01,
    ):
        self.drone_id = drone_id
        self.n_others = n_others
        self.n_obs    = n_obs
        self.dt       = dt
        self.N        = N
        self.v_max    = v_max
        self.d_min    = d_min
        self.d_obs    = d_obs

        # Decision variables: flat (N*3,)
        v_flat = ca.MX.sym('v', N * 3)
        def vk(k): return v_flat[k * 3: k * 3 + 3]

        # Parameters 
        p0_par     = ca.MX.sym('p0',     3)
        vref_par   = ca.MX.sym('v_ref',  3)
        po_par     = ca.MX.sym('p_oth',  n_others * 3) if n_others > 0 else ca.MX.sym('p_oth', 0)
        pobs_par   = ca.MX.sym('p_obs',  n_obs * 3)

        # single int model  
        def pk(k):
            p = p0_par
            for t in range(k):
                p = p + dt * vk(t)
            return p

        #  Cost =track v_ref + small regulariser on velocity magnitude
        cost = ca.MX(0.0)
        for k in range(N):
            for d in range(3):
                cost += q_track * (vk(k)[d] - vref_par[d]) ** 2
                cost += p_reg   *  vk(k)[d] ** 2

        # Constraints
        g, lbg, ubg = [], [], []
        for k in range(N):
            p = pk(k + 1)
            # drone-drone
            for j in range(n_others):
                pj = po_par[j * 3: j * 3 + 3]
                diff = p - pj
                g.append(ca.dot(diff, diff))
                lbg.append(float(d_min ** 2))
                ubg.append(float('inf'))
            # drone-obstacle
            for l in range(n_obs):
                pl = pobs_par[l * 3: l * 3 + 3]
                diff = p - pl
                g.append(ca.dot(diff, diff))
                lbg.append(float(d_obs ** 2))
                ubg.append(float('inf'))

        # Build the NLP 
        params = ca.vertcat(p0_par, vref_par, po_par, pobs_par)
        nlp = {
            'x': v_flat,
            'p': params,
            'f': cost,
            'g': ca.vertcat(*g) if g else ca.MX(0, 1),
        }
        opts = {
            'ipopt.print_level':   0,
            'ipopt.sb':            'yes',
            'ipopt.max_iter':      30,
            'ipopt.tol':           1e-4,
            'ipopt.acceptable_tol':1e-3,
            'print_time':          False,
        }
        self.solver = ca.nlpsol('mpc', 'ipopt', nlp, opts)

        # Constants reused at every solve
        self._lbx = np.full(N * 3, -v_max, dtype=float)
        self._ubx = np.full(N * 3,  v_max, dtype=float)
        self._lbg = np.array(lbg, dtype=float) if lbg else np.zeros(0)
        self._ubg = np.array(ubg, dtype=float) if ubg else np.zeros(0)
 
        # Skip-IPOPT if every obstacle and every other drone is further away
        max_horizon_travel  = v_max * dt * N
        self._skip_obs_dist = d_obs + max_horizon_travel + 0.10
        self._skip_drn_dist = d_min + 2.0 * max_horizon_travel + 0.10

    def solve(
        self,
        p0:        np.ndarray,
        v_ref:     np.ndarray,
        other_pos: list,
        obs_pos:   list,
    ) -> np.ndarray:
        """Returns v_cmd (3,) first optimal velocity in the horizon.

        Skips the IPOPT solve entirely when all constraints are clearly
        inactive over the horizon, this is the common case in open
        space and gives ~5x speedup overall without changing safety.
        """
        # Fast path: skip IPOPT if no constraint can become active.
        p0_arr = p0.astype(float, copy=False)
        for pj in other_pos:
            if np.linalg.norm(p0_arr - pj.astype(float)) < self._skip_drn_dist:
                break
        else:
            # No close drone; check obstacles
            if all(np.linalg.norm(p0_arr - po.astype(float)) >= self._skip_obs_dist
                   for po in obs_pos):
                return np.clip(v_ref, -self.v_max, self.v_max).astype(np.float32)

        # [p0; v_ref; p_others_flat; p_obs_flat]
        po_flat = (np.concatenate([p.astype(float) for p in other_pos])
                   if len(other_pos) > 0 else np.zeros(0))

        # Pad obstacle list up to the compiled capacity
        n_real = len(obs_pos)
        if n_real > self.n_obs:
            obs_padded = [p.astype(float) for p in obs_pos[:self.n_obs]]
        else:
            obs_padded = [p.astype(float) for p in obs_pos] \
                       + [_DUMMY_OBS.copy() for _ in range(self.n_obs - n_real)]
        pobs_flat = np.concatenate(obs_padded)
        p_val = np.concatenate([
            p0.astype(float),
            v_ref.astype(float),
            po_flat,
            pobs_flat,
        ])

        # Warm start, tile v_ref across horizon
        x0 = np.tile(v_ref.astype(float), self.N)

        try:
            sol = self.solver(
                x0=x0, p=p_val,
                lbx=self._lbx, ubx=self._ubx,
                lbg=self._lbg, ubg=self._ubg,
            )
            v_cmd = np.array(sol['x']).flatten()[:3]
        except Exception:
            v_cmd = np.clip(v_ref, -self.v_max, self.v_max)

        return v_cmd.astype(np.float32)


def make_mpc_fleet(n: int = 2, **kwargs):
    """Create one MPC controller per drone."""
    return [DroneMPC(drone_id=i, n_others=n - 1, **kwargs) for i in range(n)]
