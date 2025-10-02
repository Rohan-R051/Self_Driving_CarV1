import pygame
import  numpy as np
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque, namedtuple

from helperfunctions import *
from Racecar import *
from Checkpoints import *

# ----------------------------
# SETTINGS
# ----------------------------
TRAIN_MODE = False  # True = train live, False = just watch saved model
STATE_DIM = 9 # number of distance inputs 
ACTION_DIM = 3  # left, straight, right
GAMMA = 0.99 
LR = 1e-3 #learning rate
BATCH_SIZE = 256 
REPLAY_CAP = 100_000 #maximum length of the buffer queue 
TRAIN_START = 2_000
EPS_START, EPS_END, EPS_DECAY = (1.0, 0.05, 50_000) if TRAIN_MODE else (0.0, 0.0, 1) #epsilon start, epsilon end , epsilon decay training vs non training
TARGET_TAU = 0.01 # used to update target nn
UPDATE_EVERY = 1
TARGET_UPDATE_EVERY = 1
ACTION_REPEAT = 2
MAX_EPISODE_STEPS = 3000
CRASH_PENALTY = -1.05
CHECKPOINT_BONUS = 15
MODEL_PATH = "withai_dqn.pth" #where to save weights
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------
# DQN IMPLEMENTATION
# ----------------------------
class QNet(nn.Module):
    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, action_dim),
        )
    def forward(self, x):
        return self.net(x)

class ReplayBuffer:
    def __init__(self, capacity=REPLAY_CAP):
        self._buf = deque(maxlen=capacity)
        self.T = namedtuple("T", "s a r ns d")

    def push(self, s, a, r, ns, d):
        self._buf.append(self.T(s, a, r, ns, d))
    def sample(self, batch):
        idx = np.random.choice(len(self._buf), batch, replace=False)
        items = [self._buf[i] for i in idx]
        s = torch.tensor(np.stack([t.s for t in items], axis=0), dtype=torch.float32)
        a = torch.tensor([t.a for t in items], dtype=torch.int64)
        r = torch.tensor([t.r for t in items], dtype=torch.float32)
        ns = torch.tensor(np.stack([t.ns for t in items], axis=0), dtype=torch.float32)
        d = torch.tensor([t.d for t in items], dtype=torch.float32)
        return s, a, r, ns, d
    def __len__(self): return len(self._buf)

class DQNAgent:
    def __init__(self):
        self.online = QNet().to(DEVICE)
        self.target = QNet().to(DEVICE)
        self.target.load_state_dict(self.online.state_dict()) #copies the weights from the online network to the target network 
        self.opt = optim.Adam(self.online.parameters(), lr=LR)
        self.rb = ReplayBuffer()
        self.global_step = 0
        self.eps = EPS_START

    def act(self, obs_np):
        self.global_step += 1
        if random.random() < self.eps:
            return random.randrange(ACTION_DIM) #picking a random action based off probability < epsilon
        with torch.no_grad():
            q = self.online(torch.tensor(obs_np, dtype=torch.float32, device=DEVICE).unsqueeze(0))  #otherwise use nn to predict next value.      unsqueeze makes vector into a matrix
            return int(q.argmax(dim=-1).item()) # gets the index of the highest action

    def update_eps(self):
        frac = min(1.0, self.global_step / float(EPS_DECAY))
        self.eps = EPS_START + frac*(EPS_END - EPS_START) #linear interpolation to get new epsilon value

    def learn(self):
        if len(self.rb) < TRAIN_START or not(TRAIN_MODE): # dont train the network until it has 2000 steps worth of experience or if it is not in train mode
            return None
        s, a, r, ns, d = self.rb.sample(BATCH_SIZE) #picking a random batch of events form the previous 100000 steps worth of data
        s = s.to(DEVICE); a = a.to(DEVICE); r = r.to(DEVICE); ns = ns.to(DEVICE); d = d.to(DEVICE) #sending tensor data to cpu/Gpu
        qsa = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1) #gets the q value of the action taken at each step
        with torch.no_grad():
            a_star = self.online(ns).argmax(dim=1, keepdim=True) #picks the next states best action
            qnext = self.target(ns).gather(1, a_star).squeeze(1) #gets the q value of the action taken 
            tgt = r + (1.0 - d) * GAMMA * qnext #calculates the bellman target
        loss = F.smooth_l1_loss(qsa, tgt) #calculates huber loss | behaves like mse for small losses and like L1 loss for larger losses

        self.opt.zero_grad() #clears previous gradients
        loss.backward() #computes gradients of parameters with respect to loss function
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0) #clips gradients if too large
        self.opt.step() #updates parameters
        return float(loss.item()) #returns loss value

    def soft_update(self, tau=TARGET_TAU):
        with torch.no_grad():
            for tp, op in zip(self.target.parameters(), self.online.parameters()): #tp --> target parameters and op --> online parameters
                tp.data.mul_(1 - tau).add_(op.data, alpha=tau) #slowly copies online parameter values to taget values based off tau value

# ----------------------------
# ENV WRAPPER
# ----------------------------
class DrivingEnv:
    def __init__(self, width=750, headless=False):
        pygame.init()
        self.width = width
        flags = 0 if not headless else pygame.HIDDEN
        self.screen = pygame.display.set_mode((width, width), flags)
        self.clock = pygame.time.Clock()
        self.car = Car(150, 350, 0, 0, (255, 0, 0))
        self.checkpoint = Checkpoint()
        self.prev_cp = self.checkpoint.value
        self.steps_since_checkpoint = 0

    def _apply_action(self, a):
        if a == 0:
            self.car.rotating = "left"
        elif a == 2:
            self.car.rotating = "right"
        else:
            self.car.rotating = ""

    def _step_once(self):
        # Draw track
        self.screen.fill((150,150,150))
        pygame.draw.circle(self.screen, (0,0,0), (375,375), 350, 250)
        self.checkpoint.drawCurrent(self.screen)

        # Apply rotation
        if self.car.rotating == "right":
            self.car.rotate_right()
        elif self.car.rotating == "left":
            self.car.rotate_left()

        # Always drive
        self.car.driving = True
        self.car.drive()

        crashed = self.car.off_track(self.screen, self.checkpoint)
        obs = self.car.draw_lines(self.screen, self.width)

        # Draw car
        self.car.draw(self.screen)
        pygame.display.update()
        return np.array(obs, dtype=np.float32), crashed

    def reset(self):
        self.car.reset()
        self.checkpoint.reset()
        self.prev_cp = self.checkpoint.value
        obs, _ = self._step_once()
        return obs

    def step(self, a,episode,  repeat=ACTION_REPEAT):
        self.steps_since_checkpoint += 1
        done = False
        self._apply_action(a)
        obs = None
        crashed_any = False
        for _ in range(repeat):
            obs, crashed = self._step_once()
            crashed_any = crashed_any or crashed
            if crashed:
                done = True
                break
        if obs is not None:
            front = float(obs[0])
        else:
            front = 0.0
        #if obs is not None else 0.0
        if obs is not None:
            openness = float(np.mean(obs))
        else:
            openness = 0.0
        #openness = float(np.mean(obs)) if obs is not None else 0.0
        reward = 0.7 * front + 0.3 * openness
        if self.checkpoint.value != self.prev_cp:
            reward += CHECKPOINT_BONUS / max(1, self.steps_since_checkpoint)
            self.steps_since_checkpoint = 0
            self.prev_cp = self.checkpoint.value
        if crashed_any:
            reward += CRASH_PENALTY * (episode)**(1/2)
        return obs, reward, done

# ----------------------------
# MAIN LOOP
# ----------------------------
def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    env = DrivingEnv(width=750, headless=False) #headless tells you wether to show in a display the model
    agent = DQNAgent()

    # Load existing model if available
    try:
        agent.online.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        agent.target.load_state_dict(agent.online.state_dict())
        print(f"Loaded model from {MODEL_PATH}")
    except:
        print("No saved model found, starting fresh.")

    running = True
    episode = 0
    ep_ret = 0.0
    ep_len = 0
    obs = env.reset()

    total_score = 0
    max_score = 0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        a = agent.act(obs) #choose an action based off original states
        next_obs, reward, done = env.step(a, episode, repeat=ACTION_REPEAT)
        ep_ret += reward #increase episode reward
        ep_len += 1 #increase episode length by one step 

        if TRAIN_MODE:
            agent.rb.push(obs.astype(np.float32), a, float(reward), next_obs.astype(np.float32), float(done)) #push state, action, reward, next state to buffer queue
            agent.update_eps() #update epsilon
            if agent.global_step % UPDATE_EVERY == 0:
                agent.learn() #apply a learn step every step
            if agent.global_step % TARGET_UPDATE_EVERY == 0:
                agent.soft_update() #update tarfet nn every step

        obs = next_obs

        if done or ep_len >= MAX_EPISODE_STEPS:
            episode += 1 #if car crashes or too many steps move to next car
            print(f"Episode {episode:4d} | return {ep_ret:+7.3f} | length {ep_len:4d} | eps {agent.eps:5.3f}") #final epsilon
            obs = env.reset() #reset environment
            total_score += ep_ret
            ep_ret = 0.0 #reset reward
            ep_len = 0 #reset episode steps 
            if TRAIN_MODE and episode % 10 == 0 and max_score<total_score: #save model every 10 episodes 
                max_score = total_score
                total_score = 0
                torch.save(agent.online.state_dict(), MODEL_PATH)
                print(f"Model saved to {MODEL_PATH}")
            if TRAIN_MODE and episode % 10 == 0:
                total_score = 0

        env.clock.tick(90) # limits loop to 90 frames per second

    if TRAIN_MODE: #when quit saves online nn weights
        #torch.save(agent.online.state_dict(), MODEL_PATH)
        #print("Final model saved to", MODEL_PATH)
        pass

main()
