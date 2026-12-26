# Author: Alg0rhythm6
# Date: 2026-10-30 14:59:04
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/rl/reinforce.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""REINFORCE (Monte Carlo policy gradient) for discrete actions."""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


class PolicyNetwork(nn.Module):
    """Outputs action logits."""

    def __init__(self, state_size, action_size, hidden_size=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size),
        )

    def forward(self, states):
        return self.net(states)


class REINFORCE:
    def __init__(self, state_size, action_size, hidden_size=64, gamma=0.99, lr=1e-3, device="cpu"):
        self.device = torch.device(device)
        self.gamma = gamma
        self.policy = PolicyNetwork(state_size, action_size, hidden_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.memory = []

    @torch.no_grad()
    def take_action(self, state, explore=True):
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        logits = self.policy(state)
        if not explore:
            return logits.argmax().item()
        return Categorical(logits=logits).sample().item()

    def store_transition(self, state, action, reward):
        self.memory.append((state, action, reward))

    def update(self):
        """Update once from the stored episode, then forget it (on-policy)."""
        states, actions, rewards = zip(*self.memory)
        self.memory = []

        returns = np.zeros(len(rewards), dtype=np.float32)
        discounted = 0.0
        for t in reversed(range(len(rewards))):
            discounted = rewards[t] + self.gamma * discounted
            returns[t] = discounted

        states = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.int64, device=self.device)
        returns = torch.as_tensor(returns, device=self.device)

        log_probs = Categorical(logits=self.policy(states)).log_prob(actions)
        loss = -(log_probs * returns).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def state_dict(self):
        return self.policy.state_dict()

    def load_state_dict(self, state):
        self.policy.load_state_dict(state)
