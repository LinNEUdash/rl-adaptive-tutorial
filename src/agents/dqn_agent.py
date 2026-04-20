"""Deep Q-Network agent for difficulty adaptation.

We follow the standard DQN recipe from Mnih et al. 2015:

    Loss(theta) = E[(r + gamma * max_a' Q_target(s', a') - Q(s, a; theta))^2]

with experience replay, a target network synced every `target_sync` steps,
and epsilon-greedy exploration that decays from eps_start -> eps_end.

The action space is the full (num_skills * num_tiers) grid, so the same
agent can be used stand-alone or stacked behind a bandit that fixes the
skill and lets the DQN choose the tier (see orchestrator.py).
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 20000) -> None:
        self.buf: Deque[Transition] = deque(maxlen=capacity)

    def push(self, t: Transition) -> None:
        self.buf.append(t)

    def sample(self, batch_size: int) -> List[Transition]:
        return random.sample(self.buf, batch_size)

    def __len__(self) -> int:
        return len(self.buf)


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        gamma: float = 0.95,
        lr: float = 1e-3,
        batch_size: int = 64,
        target_sync: int = 200,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 5000,
        buffer_capacity: int = 20000,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        torch.manual_seed(seed)
        random.seed(seed)
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync = target_sync
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.device = torch.device(device)

        self.q = QNetwork(state_dim, action_dim).to(self.device)
        self.q_target = QNetwork(state_dim, action_dim).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()

        self.optim = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_capacity)
        self._step_count = 0

    # --------------------------------------------------------------- behaviour
    def current_epsilon(self) -> float:
        frac = min(1.0, self._step_count / self.eps_decay_steps)
        return float(self.eps_start + frac * (self.eps_end - self.eps_start))

    def select(self, state: np.ndarray, greedy: bool = False) -> int:
        if (not greedy) and random.random() < self.current_epsilon():
            return random.randrange(self.action_dim)
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32, device=self.device)
            q = self.q(s.unsqueeze(0)).squeeze(0)
            return int(torch.argmax(q).item())

    # ------------------------------------------------------------------ learn
    def push(self, t: Transition) -> None:
        self.buffer.push(t)

    def update(self) -> float:
        self._step_count += 1
        if len(self.buffer) < self.batch_size:
            return 0.0
        batch = self.buffer.sample(self.batch_size)
        states = torch.as_tensor(np.stack([b.state for b in batch]),
                                 dtype=torch.float32, device=self.device)
        actions = torch.as_tensor([b.action for b in batch],
                                  dtype=torch.long, device=self.device)
        rewards = torch.as_tensor([b.reward for b in batch],
                                  dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(np.stack([b.next_state for b in batch]),
                                      dtype=torch.float32, device=self.device)
        dones = torch.as_tensor([b.done for b in batch],
                                dtype=torch.float32, device=self.device)

        q_pred = self.q(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = self.q_target(next_states).max(dim=1).values
            y = rewards + (1.0 - dones) * self.gamma * q_next
        loss = F.smooth_l1_loss(q_pred, y)

        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 5.0)
        self.optim.step()

        if self._step_count % self.target_sync == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    # ------------------------------------------------------------------ saving
    def state_dict(self) -> dict:
        return {"q": self.q.state_dict(), "q_target": self.q_target.state_dict()}

    def load_state_dict(self, sd: dict) -> None:
        self.q.load_state_dict(sd["q"])
        self.q_target.load_state_dict(sd["q_target"])
