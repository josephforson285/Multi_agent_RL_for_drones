#!/usr/bin/env python3
"""
MAPPO training for DroneSwarmEnv (PyBullet).

Architecture based on Lowe 2017 CTDE paper:
  Actor  : MLP(OBS_DIM  64  64  3), shared weights across drones.
           Output squashed through tanh × V_MAX so actions are naturally
           bounded to [-V_MAX, V_MAX] without clipping (fixes biased log_prob).
  Critic : MLP(NUM_DRONES*OBS_DIM  128  128  1), centralised (joint observation).

Observation normalisation:
  Running mean/std normaliser applied to all actor and critic inputs,
  keeping feature scales comparable across position, euler, distances.

PPO update (Schulman 2017):
  clip_eps=0.2, gamma=0.99, gae_lambda=0.95
  rollout_len=1024, n_epochs=4, minibatch_size=256
"""


import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from env_pybullet import DroneSwarmEnv, NUM_DRONES, OBS_DIM

V_MAX = 0.25  # must match env_pybullet.V_MAX  be carefull when changing,
# I will make it flexible in the upcoming betas

# Hyper-parameters 
ROLLOUT_LEN   = 1024
N_EPOCHS      = 4
MINIBATCH     = 256
CLIP_EPS      = 0.2
GAMMA         = 0.99
GAE_LAMBDA    = 0.95
LR            = 3e-4
ENTROPY_COEF  = 0.0
VF_COEF       = 0.5
MAX_GRAD_NORM = 0.5
LOG_INTERVAL  = 10
SAVE_INTERVAL = 50


# Running obs normaliser
class RunningNorm:
    """
    Online mean/variance normaliser (Welford).
    Keeps all observations on approximately unit scale during training.
    """
    def __init__(self, dim: int, eps: float = 1e-8, clip: float = 10.0):
        self.mean  = np.zeros(dim, dtype=np.float64)
        self.var   = np.ones(dim,  dtype=np.float64)
        self.count = 0
        self.eps   = eps
        self.clip  = clip

    def update(self, x: np.ndarray):
        """x: (N, dim) or (dim,)"""
        x = x.reshape(-1, self.mean.shape[0]).astype(np.float64)
        batch_mean = x.mean(axis=0)
        batch_var  = x.var(axis=0)
        n = x.shape[0]
        total = self.count + n
        delta = batch_mean - self.mean
        self.mean  = self.mean + delta * n / total
        self.var   = (self.var * self.count + batch_var * n +
                      delta**2 * self.count * n / total) / total
        self.count = total

    def normalise(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + self.eps),
                       -self.clip, self.clip).astype(np.float32)

    def normalise_t(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.mean, dtype=torch.float32, device=x.device)
        std  = torch.tensor(np.sqrt(self.var + self.eps),
                            dtype=torch.float32, device=x.device)
        return torch.clamp((x - mean) / std, -self.clip, self.clip)


# N. Networks

class Actor(nn.Module):
    """
    Decentralised actor  

    Tanh-squashed Gaussian: sample u ~ N(mean, std), then a = v_max * tanh(u).
    The log_prob includes the Jacobian correction log|da/du| so the PPO ratio
    is computed on the actual executed action — no clipping bias.
    """
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = 3,
                 v_max: float = V_MAX):
        super().__init__()
        self.v_max = v_max
        self.net   = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.Tanh(),
            nn.Linear(64, 64),     nn.Tanh(),
        )
        self.mean_head = nn.Linear(64, act_dim)
        # Init log_std at -0.7 (std≈0.5) so early exploration is moderate instead
        # of saturating tanh. Keeps random collisions rare in the first rollouts.
        self.log_std   = nn.Parameter(torch.full((act_dim,), -0.7))

    def _base_dist(self, x):
        h      = self.net(x)
        # Floor at -0.7 (std>=0.50). Previous -1.2 floor let log_std collapse
        # to its minimum mid-training, after which exploration died and the
        # policy regressed for the rest of the run without ability to escape.
        # Keeping std>=0.5 means the policy can always probe alternatives.
        log_std = self.log_std.clamp(-0.7, 0.0)
        std    = log_std.exp().expand(h.shape[0], -1)
        return torch.distributions.Normal(self.mean_head(h), std)

    def _log_prob_squashed(self, dist, u):
        lp = dist.log_prob(u).sum(-1)
        correction = (torch.log(torch.tensor(self.v_max, device=u.device))
                      + torch.log(1 - torch.tanh(u).pow(2) + 1e-6)).sum(-1)
        return lp - correction

    def get_action(self, x):
        dist = self._base_dist(x)
        u    = dist.rsample()
        a    = self.v_max * torch.tanh(u)
        lp   = self._log_prob_squashed(dist, u)
        ent  = dist.entropy().sum(-1)
        return a, lp, ent

    def evaluate(self, x, a):
        dist = self._base_dist(x)
        # invert squash: u = atanh(a / v_max), clamped for numerical safety
        u  = torch.atanh((a / self.v_max).clamp(-1 + 1e-6, 1 - 1e-6))
        lp = self._log_prob_squashed(dist, u)
        return lp, dist.entropy().sum(-1)


class CentralisedCritic(nn.Module):
    """
    Centralised value function V(s_t=[o_1, o_2]).
    Only used during training (CTDE paradigm).
    """
    def __init__(self, global_dim: int = NUM_DRONES * OBS_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(global_dim, 128), nn.Tanh(),
            nn.Linear(128, 128),        nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


#  GAE 
def compute_gae(rewards, values, dones, next_value,
                gamma=GAMMA, lam=GAE_LAMBDA):
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(T)):
        nv    = next_value if t == T - 1 else values[t + 1]
        nd    = 1.0 - dones[t]
        delta = rewards[t] + gamma * nv * nd - values[t]
        gae   = delta + gamma * lam * nd * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


# Training loop 
def train(total_steps: int, gui: bool, device_str: str, save_dir: str):
    device = torch.device(device_str)
    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.join(save_dir, 'train.csv')

    actor   = Actor().to(device)
    critic  = CentralisedCritic().to(device)
    opt_a   = optim.Adam(actor.parameters(),  lr=LR)
    opt_c   = optim.Adam(critic.parameters(), lr=LR)

    # Running normalisers — one for local obs (actor), one for joint obs (critic)
    norm_local  = RunningNorm(OBS_DIM)
    norm_global = RunningNorm(NUM_DRONES * OBS_DIM)

    env = DroneSwarmEnv(gui=gui)
    obs = env.reset()          # (NUM_DRONES, OBS_DIM)

    global_step = 0
    update_n    = 0
    ep_rewards  = []
    ep_ret      = 0.0
    ep_successes = []   # track success rate

    buf_obs   = np.zeros((ROLLOUT_LEN, NUM_DRONES, OBS_DIM), dtype=np.float32)
    buf_acts  = np.zeros((ROLLOUT_LEN, NUM_DRONES, 3),       dtype=np.float32)
    buf_logp  = np.zeros((ROLLOUT_LEN, NUM_DRONES),          dtype=np.float32)
    buf_vals  = np.zeros((ROLLOUT_LEN,),                     dtype=np.float32)
    buf_rews  = np.zeros((ROLLOUT_LEN,),                     dtype=np.float32)
    buf_dones = np.zeros((ROLLOUT_LEN,),                     dtype=np.float32)

    print(f"total_steps={total_steps}  gui={gui}  device={device_str}")
    t_start = time.time()

    with open(log_path, 'w') as lf:
        lf.write('update,global_step,mean_ep_return,success_rate,actor_loss,critic_loss,entropy\n')

    while global_step < total_steps:

        # Linear LR decay: frac=1 at start, 0 at end. Prevents late-stage drift
        # once the policy is already succeeding.
        frac = max(0.0, 1.0 - global_step / total_steps)
        lr_now = LR * frac
        for g in opt_a.param_groups: g['lr'] = lr_now
        for g in opt_c.param_groups: g['lr'] = lr_now

        # Collect rollout 
        for t in range(ROLLOUT_LEN):
            # Update normaliser stats with raw obs
            norm_local.update(obs)
            norm_global.update(obs.reshape(1, -1))

            obs_n  = norm_local.normalise(obs)             # (NUM_DRONES, OBS_DIM)
            obs_nt = torch.tensor(obs_n, dtype=torch.float32, device=device)

            with torch.no_grad():
                acts_list, logp_list = [], []
                for i in range(NUM_DRONES):
                    a, lp, _ = actor.get_action(obs_nt[i].unsqueeze(0))
                    acts_list.append(a.squeeze(0))
                    logp_list.append(lp.squeeze(0))

                glob_n = norm_global.normalise(obs.reshape(1, -1))
                val    = critic(
                    torch.tensor(glob_n, dtype=torch.float32, device=device)
                ).item()

            acts_np = torch.stack(acts_list).cpu().numpy()   # (2, 3)
            logp_np = torch.stack(logp_list).cpu().numpy()   # (2,)

            next_obs, reward, done, info = env.step(acts_np)
            ep_ret += reward

            buf_obs[t]   = obs          # store RAW obs; normalise at update time
            buf_acts[t]  = acts_np
            buf_logp[t]  = logp_np
            buf_vals[t]  = val
            buf_rews[t]  = reward
            # GAE uses `terminated` only — timeouts must bootstrap V(s_T).
            buf_dones[t] = float(info.get('terminated', done))

            obs = next_obs
            global_step += 1

            if done:
                ep_rewards.append(ep_ret)
                ep_successes.append(1 if info.get('success') else 0)
                ep_ret = 0.0
                obs    = env.reset()

        # Bootstrap
        with torch.no_grad():
            norm_local.update(obs)
            norm_global.update(obs.reshape(1, -1))
            glob_n   = norm_global.normalise(obs.reshape(1, -1))
            next_val = critic(
                torch.tensor(glob_n, dtype=torch.float32, device=device)
            ).item()

        advantages, returns = compute_gae(buf_rews, buf_vals, buf_dones, next_val)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO update 
        # Normalise stored obs at update time
        obs_norm   = norm_local.normalise(
                         buf_obs.reshape(-1, OBS_DIM))
        glob_norm  = norm_global.normalise(
                         buf_obs.reshape(ROLLOUT_LEN, -1))

        obs_t      = torch.tensor(obs_norm,  dtype=torch.float32, device=device)
        acts_t     = torch.tensor(buf_acts.reshape(-1, 3),
                                  dtype=torch.float32, device=device)
        logp_t     = torch.tensor(buf_logp.reshape(-1),
                                  dtype=torch.float32, device=device)
        adv_rep    = np.repeat(advantages, NUM_DRONES)
        adv_t      = torch.tensor(adv_rep,  dtype=torch.float32, device=device)
        ret_t      = torch.tensor(returns,  dtype=torch.float32, device=device)
        glob_t     = torch.tensor(glob_norm, dtype=torch.float32, device=device)
        # Scale factor: keep critic loss near 1.0 regardless of episode length/reward scale.
        # Prevents c_loss spikes (1000+) that destabilise the value function.
        # Floor at 1.0 so low-variance rollouts don't blow up the loss instead.
        ret_rms    = ret_t.std().clamp(min=1.0)

        total_actor_loss = total_critic_loss = total_entropy = 0.0
        n_updates = 0
        idx_actor  = np.arange(ROLLOUT_LEN * NUM_DRONES)
        idx_critic = np.arange(ROLLOUT_LEN)

        for _ in range(N_EPOCHS):
            np.random.shuffle(idx_actor)
            np.random.shuffle(idx_critic)

            for start in range(0, ROLLOUT_LEN * NUM_DRONES, MINIBATCH):
                idx   = idx_actor[start: start + MINIBATCH]
                new_logp, ent = actor.evaluate(obs_t[idx], acts_t[idx])
                ratio = (new_logp - logp_t[idx]).exp()
                a_mb  = adv_t[idx]
                surr1 = ratio * a_mb
                surr2 = ratio.clamp(1 - CLIP_EPS, 1 + CLIP_EPS) * a_mb
                a_loss = (-torch.min(surr1, surr2).mean()
                          - ENTROPY_COEF * ent.mean())

                opt_a.zero_grad()
                a_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), MAX_GRAD_NORM)
                opt_a.step()

                total_actor_loss += a_loss.item()
                total_entropy    += ent.mean().item()
                n_updates        += 1

            for start in range(0, ROLLOUT_LEN, MINIBATCH // NUM_DRONES):
                idx    = idx_critic[start: start + MINIBATCH // NUM_DRONES]
                v_pred = critic(glob_t[idx])
                c_loss = VF_COEF * nn.functional.mse_loss(
                    v_pred / ret_rms, ret_t[idx] / ret_rms
                )

                opt_c.zero_grad()
                c_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), MAX_GRAD_NORM)
                opt_c.step()

                total_critic_loss += c_loss.item()

        update_n += 1

        if update_n % LOG_INTERVAL == 0:
            mean_ret  = np.mean(ep_rewards[-20:])   if ep_rewards   else float('nan')
            succ_rate = np.mean(ep_successes[-20:]) if ep_successes else float('nan')
            a_l  = total_actor_loss  / max(n_updates, 1)
            c_l  = total_critic_loss / max(n_updates, 1)
            ent  = total_entropy     / max(n_updates, 1)
            mins = (time.time() - t_start) / 60
            print(f"update={update_n:5d}  steps={global_step:7d}  "
                  f"ep_ret={mean_ret:8.2f}  succ={succ_rate:.2f}  "
                  f"a_loss={a_l:.4f}  c_loss={c_l:.4f}  ent={ent:.4f}  t={mins:.1f}m")
            with open(log_path, 'a') as lf:
                lf.write(f"{update_n},{global_step},{mean_ret:.4f},{succ_rate:.4f},"
                         f"{a_l:.6f},{c_l:.6f},{ent:.6f}\n")

        if update_n % SAVE_INTERVAL == 0:
            ckpt = os.path.join(save_dir, f'actor_{update_n}.pt')
            torch.save({
                'actor':       actor.state_dict(),
                'critic':      critic.state_dict(),
                'norm_local':  norm_local.__dict__,
                'norm_global': norm_global.__dict__,
                'update':      update_n,
                'steps':       global_step,
            }, ckpt)
            print(f"  saved {ckpt}")

    torch.save({
        'actor':       actor.state_dict(),
        'critic':      critic.state_dict(),
        'norm_local':  norm_local.__dict__,
        'norm_global': norm_global.__dict__,
        'update':      update_n,
        'steps':       global_step,
    }, os.path.join(save_dir, 'actor_final.pt'))
    env.close()
    print("Training complete.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--total-steps', type=int, default=3_000_000)
    parser.add_argument('--gui',         action='store_true')
    parser.add_argument('--device',      default='cpu')
    parser.add_argument('--save-dir',    default='results/models')
    args = parser.parse_args()
    train(args.total_steps, args.gui, args.device, args.save_dir)


if __name__ == '__main__':
    main()
