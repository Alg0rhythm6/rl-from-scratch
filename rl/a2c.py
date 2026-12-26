# Author: Alg0rhythm6
# Date: 2026-10-30 14:39:45
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/rl/a2c.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Advantage Actor-Critic (A2C) with n-step targets, for discrete actions."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def mlp(input_size, output_size, hidden_size):
    return nn.Sequential(
        nn.Linear(input_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, output_size)
    )


def n_step_targets(rewards, next_values, dones, gamma, n):
    """
    n-step TD targets for one trajectory in time order.

    Near the end, where fewer than n steps remain, the target uses all remaining steps.
    `dones` marks true termination only, so a truncated trajectory still bootstraps.
    """
    discounts = gamma * (1 - dones)
    targets = rewards + discounts * next_values
    for _ in range(1, min(n, len(rewards))):
        # Each pass looks one step further: r_t + gamma * (target of the next step).
        targets[:-1] = rewards[:-1] + discounts[:-1] * targets[1:]
    return targets


class A2C:
    def __init__(self, state_size, action_size, hidden_size=128, gamma=0.99, lr=1e-3, n_steps=5,
                 device="cpu"):
        self.device = torch.device(device)
        self.gamma = gamma
        self.n_steps = n_steps
        self.actor = mlp(state_size, action_size, hidden_size).to(self.device)
        self.critic = mlp(state_size, 1, hidden_size).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.memory = []

    @torch.no_grad()
    def take_action(self, state, explore=True):
        """Training must sample from the policy itself: the policy gradient assumes it."""
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        logits = self.actor(state)
        if not explore:
            return logits.argmax().item()
        return Categorical(logits=logits).sample().item()

    def store_transition(self, state, action, reward, next_state, done):
        """`done` means true termination, not a time-limit truncation."""
        self.memory.append((state, action, reward, next_state, done))

    def update(self):
        """Update once from the stored episode, then forget it (on-policy)."""
        states, actions, rewards, next_states, dones = zip(*self.memory)
        self.memory = []

        def to_tensor(x, dtype=torch.float32):
            return torch.as_tensor(np.asarray(x), dtype=dtype, device=self.device)

        states, next_states = to_tensor(states), to_tensor(next_states)
        actions = to_tensor(actions, torch.int64)
        rewards, dones = to_tensor(rewards), to_tensor(dones)

        with torch.no_grad():
            next_values = self.critic(next_states).squeeze(-1)
            targets = n_step_targets(rewards, next_values, dones, self.gamma, self.n_steps)

        values = self.critic(states).squeeze(-1)
        advantages = (targets - values).detach()

        critic_loss = F.mse_loss(values, targets)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        log_probs = Categorical(logits=self.actor(states)).log_prob(actions)
        actor_loss = -(log_probs * advantages).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        return actor_loss.item(), critic_loss.item()

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def load_state_dict(self, state):
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
