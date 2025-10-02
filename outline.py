# dqn_track.py
import math, random, time
from collections import deque, namedtuple
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ---------------------------
# 1) ToyTrackEnv (drop-in Gym-like)
#    Replace this with your real simulator later:
#    - obs: np.array shape (5,), distances in meters (we normalize to 0..1)
#    - action: int in [0..4] -> steering ∈ {-0.8, -0.4, 0.0, +0.4, +0.8}
#    - reward: stay centered & keep free path ahead; terminate on "crash"
# ---------------------------
class ToyTrackEnv:
    def __init__(self, max_range=30.0, crash_threshold=0.05, max_steps=500, seed=0):
        self.max_range = max_range
        self.crash_threshold = crash_threshold  # fraction of max_range
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.action_steers = np.array([-0.8, -0.4, 0.0, 0.4, 0.8], dtype=np.float32)
        self.reset()

    def _obs_from_state(self):
        # Make 5 "distances" that loosely reflect center offset & heading error
        # order: [left_far, left_near, front, right_near, right_far]
        # center_offset ~ [-1, 1], heading_error ~ [-1, 1]
        co = self.center_offset
        he = self.heading_error
        clip = lambda x: float(np.clip(x, 0.0, self.max_range))
        # Simulate that if you're offset to the right (co>0), left distances are larger, etc.
        left_near  = clip(self.max_range*(0.5 + 0.6*co) * 0.9)
        right_near = clip(self.max_range*(0.5 - 0.6*co) * 0.9)
        left_far   = clip(self.max_range*(0.5 + 0.4*co) * 1.1)
        right_far  = clip(self.max_range*(0.5 - 0.4*co) * 1.1)
        # Front decreases with heading error and offset
        front = clip(self.max_range*(0.9 - 0.35*abs(he) - 0.25*abs(co)))
        obs = np.array([left_far, left_near, front, right_near, right_far], dtype=np.float32)
        # Normalize to 0..1 for the agent
        return obs / self.max_range

    def reset(self):
        self.center_offset = self.rng.normal(0.0, 0.25)  # -1..1 (roughly)
        self.heading_error = self.rng.normal(0.0, 0.25)
        self.steps = 0
        self.done = False
        return self._obs_from_state()

    def step(self, action: int):
        assert 0 <= action < 5
        steer = float(self.action_steers[action])
        self.steps += 1

        # Toy dynamics: steering reduces heading error, heading affects center offset
        noise_h = float(self.rng.normal(0.0, 0.02))
        noise_c = float(self.rng.normal(0.0, 0.01))
        self.heading_error = 0.85*self.heading_error - 0.35*steer + noise_h
        self.center_offset += 0.15*self.heading_error + noise_c

        obs = self._obs_from_state()
        front = obs[2]  # normalized
        # Crash if front clearance tiny or you drift far off-center
        crashed = (front < self.crash_threshold) or (abs(self.center_offset) > 1.5)
        self.done = crashed or (self.steps >= self.max_steps)

        # Reward: prefer front clearance, being centered, smooth steering
        centering = 1.0 - min(1.0, abs(self.center_offset))  # 1 at center, 0 far
        heading_ok = 1.0 - min(1.0, abs(self.heading_error))
        reward = (
            0.6*front +          # see far ahead
            0.25*centering +     # stay centered
            0.10*heading_ok -    # keep heading stable
            0.05*abs(steer)      # avoid big steering
        )
        if crashed:
            reward -= 1.0

        return obs, float(reward), self.done, {"crashed": crashed, "steps": self.steps}

# ---------------------------
# 2) DQN components
# ---------------------------
Transition = namedtuple("Transition", ("state","action","reward","next_state","done"))

class ReplayBuffer:
    def __init__(self, capacity=100_000):
        self.buf = deque(maxlen=capacity)
    def push(self, *args):
        self.buf.append(Transition(*args))
    def sample(self, batch_size):
        idxs = np.random.choice(len(self.buf), batch_size, replace=False)
        return [self.buf[i] for i in idxs]
    def __len__(self):
        return len(self.buf)

class QNet(nn.Module):
    def __init__(self, state_dim=5, action_dim=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, action_dim),
        )
    def forward(self, x):
        return self.net(x)

@dataclass
class DQNConfig:
    state_dim: int = 5
    action_dim: int = 3
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 128
    train_start: int = 2_000
    replay_capacity: int = 100_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 50_000
    target_sync_tau: float = 0.01   # soft update
    update_every: int = 1
    target_update_every: int = 1
    max_episodes: int = 800
    max_steps_per_ep: int = 500
    grad_clip: float = 10.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

class DQNAgent:
    def __init__(self, cfg: DQNConfig):
        self.cfg = cfg
        self.online = QNet(cfg.state_dim, cfg.action_dim).to(cfg.device)
        self.target = QNet(cfg.state_dim, cfg.action_dim).to(cfg.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optim = optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.replay = ReplayBuffer(cfg.replay_capacity)
        self.eps = cfg.epsilon_start
        self.global_step = 0

    def act(self, state_np: np.ndarray) -> int:
        self.global_step += 1
        # Epsilon-greedy
        if random.random() < self.eps:
            return random.randrange(self.cfg.action_dim)
        with torch.no_grad():
            s = torch.tensor(state_np, dtype=torch.float32, device=self.cfg.device).unsqueeze(0)
            q = self.online(s)  # [1, A]
            return int(torch.argmax(q, dim=1).item())

    def update_eps(self):
        # Linear decay
        frac = min(1.0, self.global_step / float(self.cfg.epsilon_decay_steps))
        self.eps = self.cfg.epsilon_start + frac*(self.cfg.epsilon_end - self.cfg.epsilon_start)

    def push_transition(self, s, a, r, ns, d):
        self.replay.push(
            torch.tensor(s, dtype=torch.float32),
            torch.tensor([a], dtype=torch.int64),
            torch.tensor([r], dtype=torch.float32),
            torch.tensor(ns, dtype=torch.float32),
            torch.tensor([d], dtype=torch.float32),
        )

    def soft_update_target(self, tau=None):
        tau = self.cfg.target_sync_tau if tau is None else tau
        with torch.no_grad():
            for tp, sp in zip(self.target.parameters(), self.online.parameters()):
                tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)

    def train_step(self):
        if len(self.replay) < self.cfg.train_start:
            return None
        batch = self.replay.sample(self.cfg.batch_size)
        states = torch.stack([b.state for b in batch]).to(self.cfg.device)            # [B, S]
        actions = torch.cat([b.action for b in batch]).to(self.cfg.device)            # [B,]
        rewards = torch.cat([b.reward for b in batch]).to(self.cfg.device)            # [B,]
        next_states = torch.stack([b.next_state for b in batch]).to(self.cfg.device)  # [B, S]
        dones = torch.cat([b.done for b in batch]).to(self.cfg.device)                # [B,]

        # Q(s,a)
        q_values = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)     # [B,]

        # Double DQN target: a* from online, Q from target
        with torch.no_grad():
            a_star = torch.argmax(self.online(next_states), dim=1, keepdim=True)      # [B,1]
            q_next = self.target(next_states).gather(1, a_star).squeeze(1)            # [B,]
            target = rewards + (1.0 - dones) * self.cfg.gamma * q_next

        loss = nn.MSELoss()(q_values, target)

        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.grad_clip)
        self.optim.step()
        return float(loss.item())

# ---------------------------
# 3) Training loop
# ---------------------------
def train():
    cfg = DQNConfig()
    env = ToyTrackEnv(max_range=30.0, crash_threshold=0.05, max_steps=cfg.max_steps_per_ep, seed=42)
    agent = DQNAgent(cfg)
    best_100_avg = -1e9
    returns = deque(maxlen=100)

    for ep in range(1, cfg.max_episodes+1):
        s = env.reset()
        ep_ret, ep_len = 0.0, 0
        for t in range(cfg.max_steps_per_ep):
            a = agent.act(s)
            ns, r, done, info = env.step(a)
            agent.push_transition(s, a, r, ns, float(done))
            s = ns
            ep_ret += r
            ep_len += 1

            # Learn
            agent.update_eps()
            loss = None
            if agent.global_step % agent.cfg.update_every == 0:
                loss = agent.train_step()
            if agent.global_step % agent.cfg.target_update_every == 0:
                agent.soft_update_target()

            if done:
                break

        returns.append(ep_ret)
        avg100 = np.mean(returns) if len(returns) == returns.maxlen else np.mean(returns)
        if avg100 > best_100_avg and len(returns) == returns.maxlen:
            best_100_avg = avg100
            torch.save(agent.online.state_dict(), "dqn_track_best.pth")

        if ep % 10 == 0 or ep == 1:
            print(f"Ep {ep:4d} | len {ep_len:3d} | ret {ep_ret:+7.3f} | avg100 {avg100:+7.3f} | eps {agent.eps:5.3f}")

    # Save final model
    torch.save(agent.online.state_dict(), "dqn_track_final.pth")
    print("Training done. Saved to dqn_track_final.pth")

if __name__ == "__main__":
    train()
